"""WetLabProbeInterface: zero-leakage wet-lab ingestion, inference, dreaming & few-shot adaptation."""

from __future__ import annotations

import csv
import inspect
import math
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from algae_probe.contracts import (
    CONTINUOUS_TARGET_NAMES,
    DISCRETE_TASKS,
    EnvironmentTargets,
    Geometry2D,
    PhysicalDesignSpec,
    ProbeOutput,
    RolloutOutput,
    TopDownObservationBatch,
    build_leak_free_phys_spec,
)
from algae_probe.data.resampling import resample_trajectory
from algae_probe.data.schema import CANONICAL_DT, MODE_NAMES, T_MIN_INFER, T_TOTAL
from algae_probe.evaluation.metrics import compute_maze_delivery_metrics
from algae_probe.losses import AlgaeProbeLoss
from algae_probe.models.algae_probe_wm import AlgaeProbeWM

_Z_90_PI = 1.6448536269514722


def _repeat_geometry_for_batch(geometry: Optional[Geometry2D], batch_size: int) -> Optional[Geometry2D]:
    """Repeat a B=1 Geometry2D along batch dimension when an FOV is chunked into B > 1 sets."""
    if geometry is None or batch_size <= 1:
        return geometry

    def _rep(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if t is None:
            return None
        if t.shape[0] == batch_size:
            return t
        if t.shape[0] == 1:
            return t.repeat(batch_size, *([1] * (t.ndim - 1)))
        raise ValueError(f"Cannot broadcast geometry tensor of batch size {t.shape[0]} to {batch_size}.")

    rep_exits = (
        {k: _rep(v) for k, v in geometry.target_exit_masks.items() if v is not None}
        if geometry.target_exit_masks is not None
        else None
    )

    return Geometry2D(
        geom_type=geometry.geom_type,
        bounds_xy=_rep(geometry.bounds_xy),
        center_axes=_rep(geometry.center_axes),
        polygon_verts=_rep(geometry.polygon_verts),
        polygon_mask=_rep(geometry.polygon_mask),
        sdf_grid=_rep(geometry.sdf_grid),
        sdf_bounds_xy=_rep(geometry.sdf_bounds_xy),
        flow_field_grid=_rep(geometry.flow_field_grid),
        taxis_field_grid=_rep(geometry.taxis_field_grid),
        target_exit_masks=rep_exits,  # type: ignore[arg-type]
        geom_type_ids=_rep(geometry.geom_type_ids),
        height_grid_um=_rep(geometry.height_grid_um),
    )


def _slice_geometry_first(geometry: Optional[Geometry2D]) -> Optional[Geometry2D]:
    """Slice a batched Geometry2D down to B=1."""
    if geometry is None:
        return None

    def _first(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        return t[:1] if t is not None and t.shape[0] > 1 else t

    exits_first = (
        {k: _first(v) for k, v in geometry.target_exit_masks.items() if v is not None}
        if geometry.target_exit_masks is not None
        else None
    )
    return Geometry2D(
        geom_type=geometry.geom_type,
        bounds_xy=_first(geometry.bounds_xy),
        center_axes=_first(geometry.center_axes),
        polygon_verts=_first(geometry.polygon_verts),
        polygon_mask=_first(geometry.polygon_mask),
        sdf_grid=_first(geometry.sdf_grid),
        sdf_bounds_xy=_first(geometry.sdf_bounds_xy),
        flow_field_grid=_first(geometry.flow_field_grid),
        taxis_field_grid=_first(geometry.taxis_field_grid),
        target_exit_masks=exits_first,  # type: ignore[arg-type]
        geom_type_ids=_first(geometry.geom_type_ids),
        height_grid_um=_first(geometry.height_grid_um),
    )


def _parse_trackmate_xml(path: Path, fps: float) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Parse TrackMate XML supporting both:
      1) <Tracks> / <particle> / <Track> with <detection t= x= y=/> (e.g. bosc_trackmate_2026)
      2) Full TrackMate XML (<Model><AllSpots><Spot .../><AllTracks><Track><Edge .../>)
    Returns list of (times_sec [L], xy_raw [L, 2]) per track.
    """
    tree = ET.parse(path)
    root = tree.getroot()
    tracks: List[Tuple[np.ndarray, np.ndarray]] = []

    # Layout 1: <particle> or <Track> containing <detection> children
    det_parents = list(root.iter("particle")) + [
        el for el in root.iter("Track") if el.find("detection") is not None
    ]
    if det_parents:
        for parent in det_parents:
            ts, xs, ys = [], [], []
            for det in parent.findall("detection"):
                if "x" in det.attrib and "y" in det.attrib and "t" in det.attrib:
                    ts.append(float(det.attrib["t"]))
                    xs.append(float(det.attrib["x"]))
                    ys.append(float(det.attrib["y"]))
            if len(ts) >= 2:
                t_arr = np.asarray(ts, dtype=np.float64)
                xy_arr = np.stack([xs, ys], axis=-1).astype(np.float64)
                # Detect integer frame indices vs seconds
                diffs = np.diff(np.sort(t_arr))
                pos_diffs = diffs[diffs > 0]
                is_int_frames = (
                    np.allclose(t_arr, np.round(t_arr))
                    and (len(pos_diffs) == 0 or float(np.median(pos_diffs)) >= 0.99)
                    and fps > 1.5
                )
                if is_int_frames:
                    t_arr = t_arr / float(fps)
                tracks.append((t_arr, xy_arr))
        if tracks:
            return tracks

    # Layout 2: Full TrackMate <Model><AllSpots><AllTracks>
    spots: Dict[str, Tuple[Optional[float], Optional[float], float, float]] = {}
    for spot in root.iter("Spot"):
        sid = spot.attrib.get("ID")
        if sid is None:
            continue
        x = float(spot.attrib.get("POSITION_X", "nan"))
        y = float(spot.attrib.get("POSITION_Y", "nan"))
        pos_t = float(spot.attrib["POSITION_T"]) if "POSITION_T" in spot.attrib else None
        frame = float(spot.attrib["FRAME"]) if "FRAME" in spot.attrib else None
        if pos_t is None and frame is None:
            continue
        if np.isfinite(x) and np.isfinite(y):
            spots[sid] = (pos_t, frame, x, y)

    if spots:
        # Detect uncalibrated TrackMate XML where POSITION_T stores frame indices (e.g. timeinterval=1.0)
        both_present = [(pt, fr) for pt, fr, _, _ in spots.values() if pt is not None and fr is not None]
        pos_t_is_frame = bool(
            both_present
            and all(abs(pt - fr) < 1e-5 for pt, fr in both_present[: min(200, len(both_present))])
            and fps > 1.5
        )
        for trk in root.iter("Track"):
            spot_ids = set()
            for edge in trk.findall("Edge"):
                s_id = edge.attrib.get("SPOT_SOURCE_ID")
                t_id = edge.attrib.get("SPOT_TARGET_ID")
                if s_id in spots:
                    spot_ids.add(s_id)
                if t_id in spots:
                    spot_ids.add(t_id)
            if len(spot_ids) >= 2:
                raw_pts = [spots[sid] for sid in spot_ids]
                pts: List[Tuple[float, float, float]] = []
                for pt, fr, x_val, y_val in raw_pts:
                    if pos_t_is_frame and fr is not None:
                        t_sec = fr / float(fps)
                    elif pt is not None:
                        t_sec = pt
                    else:
                        t_sec = float(fr) / float(fps)  # type: ignore[arg-type]
                    pts.append((t_sec, x_val, y_val))
                pts.sort(key=lambda item: item[0])
                t_arr = np.array([p[0] for p in pts], dtype=np.float64)
                xy_arr = np.array([[p[1], p[2]] for p in pts], dtype=np.float64)
                if not pos_t_is_frame and fps > 1.5:
                    diffs = np.diff(t_arr)
                    pos_diffs = diffs[diffs > 0]
                    if (
                        np.allclose(t_arr, np.round(t_arr))
                        and (len(pos_diffs) == 0 or float(np.median(pos_diffs)) >= 0.99)
                    ):
                        t_arr = t_arr / float(fps)
                tracks.append((t_arr, xy_arr))
    return tracks


def _parse_csv_tracks(path: Path, fps: float) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Parse TrackMate CSV (with or without 3-row metadata headers) or generic CSV
    (`track_id, x, y, t` or `frame`).
    """
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        rows = [r for r in reader if any(cell.strip() for cell in r)]

    if len(rows) < 2:
        return []

    header = [col.strip() for col in rows[0]]
    col_map = {name.upper(): idx for idx, name in enumerate(header)}

    def _find_col(candidates: Tuple[str, ...]) -> Optional[int]:
        for cand in candidates:
            if cand.upper() in col_map:
                return col_map[cand.upper()]
        return None

    x_col = _find_col(("POSITION_X", "X_UM", "X", "POS_X", "X_PX"))
    y_col = _find_col(("POSITION_Y", "Y_UM", "Y", "POS_Y", "Y_PX"))
    t_col = _find_col(("POSITION_T", "EDGE_TIME", "T_S", "T", "TIME", "TIME_S", "TIMESTAMP"))
    f_col = _find_col(("FRAME", "FRAME_IDX", "FRAME_INDEX"))
    id_col = _find_col(("TRACK_ID", "PARTICLE", "PARTICLE_ID", "CELL_ID", "TRAJ_ID", "ID"))

    if x_col is None or y_col is None:
        raise ValueError(f"Could not detect X/Y coordinate columns in CSV header: {header}")
    if t_col is None and f_col is None:
        raise ValueError(f"Could not detect time or frame column in CSV header: {header}")

    grouped: Dict[str, List[Tuple[float, float, float]]] = {}
    for row in rows[1:]:
        if len(row) <= max(x_col, y_col, t_col if t_col is not None else 0, f_col if f_col is not None else 0):
            continue
        try:
            x_val = float(row[x_col])
            y_val = float(row[y_col])
            if t_col is not None:
                t_val = float(row[t_col])
            else:
                t_val = float(row[f_col]) / float(fps)  # type: ignore[index]
        except ValueError:
            # Skips TrackMate metadata sub-header rows (e.g., "Label", "(um)", "None")
            continue

        if not (math.isfinite(x_val) and math.isfinite(y_val) and math.isfinite(t_val)):
            continue

        tid = row[id_col].strip() if id_col is not None else "0"
        if tid.lower() in ("", "none", "nan", "track id", "track_id"):
            continue
        grouped.setdefault(tid, []).append((t_val, x_val, y_val))

    tracks: List[Tuple[np.ndarray, np.ndarray]] = []
    for pts in grouped.values():
        if len(pts) < 2:
            continue
        pts.sort(key=lambda item: item[0])
        t_arr = np.array([p[0] for p in pts], dtype=np.float64)
        xy_arr = np.array([[p[1], p[2]] for p in pts], dtype=np.float64)
        tracks.append((t_arr, xy_arr))
    return tracks


class WetLabProbeInterface:
    """
    Production & wet-lab interface for `AlgaeProbe-WM`.

    Guarantees:
      - Zero test-time gradient updates & strict Blind-Geometry Probing during `infer()`.
      - Automatic unit conversion from standardized model predictions into physical units
        using `target_mean` and `target_std` stored inside the checkpoint.
      - TrackMate XML, TrackMate CSV, and generic CSV ingestion with PCHIP 20 Hz resampling
        and automatic FOV chunking when `N > 16`.
    """

    def __init__(
        self,
        checkpoint_path: Path | str,
        device: str = "cpu",
        cal_mode: Optional[str] = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device(device)
        ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)

        self.continuous_target_names = tuple(
            ckpt.get("continuous_target_names", CONTINUOUS_TARGET_NAMES)
        )
        self.discrete_tasks = dict(ckpt.get("discrete_tasks", DISCRETE_TASKS))

        t_mean = ckpt.get("target_mean")
        t_std = ckpt.get("target_std")
        if t_mean is None or t_std is None:
            raise KeyError("Checkpoint must contain 'target_mean' and 'target_std' tensors.")
        self.target_mean = torch.as_tensor(t_mean, dtype=torch.float32, device=self.device).view(-1)
        self.target_std = torch.as_tensor(t_std, dtype=torch.float32, device=self.device).view(-1).clamp(min=1e-6)

        raw_cfg = dict(ckpt.get("model_config", {}))
        valid_init_params = set(inspect.signature(AlgaeProbeWM.__init__).parameters.keys()) - {"self"}
        model_config = {k: v for k, v in raw_cfg.items() if k in valid_init_params}
        self.model = AlgaeProbeWM(**model_config).to(self.device)
        try:
            self.model.load_state_dict(ckpt["model_state_dict"], strict=True)
        except RuntimeError as exc:
            warnings.warn(
                f"Legacy or partial checkpoint loaded with shape-filtered strict=False from {self.checkpoint_path}: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            cur_sd = self.model.state_dict()
            filtered_sd = {
                k: v for k, v in ckpt["model_state_dict"].items() if k in cur_sd and cur_sd[k].shape == v.shape
            }
            self.model.load_state_dict(filtered_sd, strict=False)
        if hasattr(self.model.probe, "set_target_scaler"):
            self.model.probe.set_target_scaler(self.target_mean, self.target_std)
        if cal_mode is not None:
            self.set_cal_mode(cal_mode)
        elif "cal_mode" in ckpt:
            self.set_cal_mode(str(ckpt["cal_mode"]))
        self.model.eval()
        self._loss_state_dict = ckpt.get("loss_state_dict")

    @property
    def cal_mode(self) -> str:
        return self.model.probe.cal_mode

    def set_cal_mode(self, cal_mode: str) -> None:
        """Set probe post-hoc calibration mode ('none', 'val_temp_var', 'val_full_ood')."""
        self.model.probe.set_cal_mode(cal_mode)

    @classmethod
    def from_csv_or_trackmate(
        cls,
        path: Path | str,
        pixel_size_um: float = 1.0,
        fps: float = 20.0,
        geometry: Optional[Geometry2D] = None,
        max_trajs_per_set: int = 16,
        t_min_infer: int = T_MIN_INFER,
    ) -> TopDownObservationBatch:
        """
        Auto-detect TrackMate XML, TrackMate CSV, or generic CSV, apply `pixel_size_um`
        scaling and PCHIP resampling to 20 Hz, and pack/chunk into `TopDownObservationBatch`.
        """
        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(f"Input trajectory file not found: {file_path}")

        suffix = file_path.suffix.lower()
        is_xml = suffix == ".xml"
        if not is_xml:
            with open(file_path, "r", encoding="utf-8-sig", errors="ignore") as f:
                head = f.read(128).lstrip()
                if head.startswith("<"):
                    is_xml = True

        raw_tracks = _parse_trackmate_xml(file_path, fps=fps) if is_xml else _parse_csv_tracks(file_path, fps=fps)

        resampled_tracks: List[Tuple[np.ndarray, np.ndarray]] = []
        for t_raw, xy_raw in raw_tracks:
            xy_um = xy_raw * float(pixel_size_um)
            t_20, xy_20, _ = resample_trajectory(
                t_raw, xy_um, target_dt=CANONICAL_DT, raw_fps=fps, post_lowpass_sec=0.04
            )
            if len(t_20) >= t_min_infer:
                t_shift = (t_20 - t_20[0])[:T_TOTAL]
                xy_cap = xy_20[:T_TOTAL]
                resampled_tracks.append((t_shift, xy_cap))

        if not resampled_tracks:
            raise ValueError(
                f"No valid trajectories with >= {t_min_infer} resampled 20 Hz frames found in {file_path}."
            )

        # Chunk into sets of size <= max_trajs_per_set
        n_total = len(resampled_tracks)
        chunks = [
            resampled_tracks[i : i + max_trajs_per_set]
            for i in range(0, n_total, max_trajs_per_set)
        ]
        B = len(chunks)
        N_slot = max_trajs_per_set if B > 1 else len(chunks[0])
        T_slot = max(len(t_arr) for chunk in chunks for t_arr, _ in chunk)
        T_slot = min(T_slot, T_TOTAL)

        positions = torch.zeros((B, N_slot, T_slot, 2), dtype=torch.float32)
        times = torch.zeros((B, N_slot, T_slot), dtype=torch.float32)
        mask = torch.zeros((B, N_slot, T_slot), dtype=torch.bool)
        traj_mask = torch.zeros((B, N_slot), dtype=torch.bool)

        for b_idx, chunk in enumerate(chunks):
            for n_idx, (t_arr, xy_arr) in enumerate(chunk):
                L = min(len(t_arr), T_slot)
                positions[b_idx, n_idx, :L] = torch.from_numpy(xy_arr[:L])
                times[b_idx, n_idx, :L] = torch.from_numpy(t_arr[:L])
                mask[b_idx, n_idx, :L] = True
                traj_mask[b_idx, n_idx] = True

        geom_batched = _repeat_geometry_for_batch(geometry, B)
        batch = TopDownObservationBatch(
            positions=positions,
            times=times,
            mask=mask,
            traj_mask=traj_mask,
            boundary_dist=None,
            wall_normal=None,
            geometry=geom_batched,
        )
        batch.validate()
        return batch

    @torch.no_grad()
    def _compute_structural_identifiability(self, probe_out: ProbeOutput) -> torch.Tensor:
        """Compute per-target manifold applicability I_k = R_k * S_k [B, 5] (classifier-free when calibrated)."""
        probe_mod = self.model.probe
        if int(probe_mod.cal_target_pos_counts.sum().item()) >= 5:
            _, i_k, _, _, _ = probe_mod.compute_manifold_identifiability(probe_out.z_env)
            return i_k
        pre_ood: Dict[str, torch.Tensor] = {}
        for idx_t, (task_name, head) in enumerate(probe_mod.disc_heads.items()):
            raw_l = head(probe_out.z_env)
            if probe_mod.cal_mode != "none":
                temp_base = probe_mod.cal_disc_temp[idx_t].to(raw_l.dtype).clamp(min=0.2)
                pre_ood[task_name] = raw_l / temp_base
            else:
                pre_ood[task_name] = raw_l
        i_struct, _, _, _ = probe_mod.compute_structural_identifiability(pre_ood)
        return i_struct

    @torch.no_grad()
    def _decode_probe_summary(
        self,
        probe_out: ProbeOutput,
        traj_mask: torch.Tensor,
        weights: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Aggregate/decode a ProbeOutput (possibly across B chunks) into physical-unit dicts."""
        B = probe_out.cont_mean.shape[0]
        if weights is None:
            traj_counts = traj_mask.float().sum(dim=1).clamp(min=1.0)
            weights = probe_out.probe_confidence.squeeze(-1) * traj_counts
            weights = weights / weights.sum().clamp(min=1e-8)

        cont_mean_norm = (probe_out.cont_mean * weights.unsqueeze(-1)).sum(dim=0)
        second_moment = (probe_out.cont_std ** 2 + probe_out.cont_mean ** 2) * weights.unsqueeze(-1)
        cont_var_norm = (second_moment.sum(dim=0) - cont_mean_norm ** 2).clamp(min=1e-8)
        cont_std_norm = torch.sqrt(cont_var_norm)

        raw_m_src = probe_out.raw_cont_mean if probe_out.raw_cont_mean is not None else probe_out.cont_mean
        raw_s_src = probe_out.raw_cont_std if probe_out.raw_cont_std is not None else probe_out.cont_std
        raw_mean_norm = (raw_m_src * weights.unsqueeze(-1)).sum(dim=0)
        raw_second = (raw_s_src ** 2 + raw_m_src ** 2) * weights.unsqueeze(-1)
        raw_var_norm = (raw_second.sum(dim=0) - raw_mean_norm ** 2).clamp(min=1e-8)
        raw_std_norm = torch.sqrt(raw_var_norm)

        phys_mean = cont_mean_norm * self.target_std + self.target_mean
        phys_std = cont_std_norm * self.target_std
        raw_phys_mean = raw_mean_norm * self.target_std + self.target_mean
        raw_phys_std = raw_std_norm * self.target_std

        if probe_out.identifiability_index is not None:
            ident_vec = (probe_out.identifiability_index * weights.unsqueeze(-1)).sum(dim=0).clamp(0.0, 1.0)
        else:
            ident_vec = torch.ones_like(phys_mean)

        if B == 1 and probe_out.applicability_mask is not None:
            in_scope_vec = probe_out.applicability_mask.squeeze(0).bool()
        else:
            in_scope_vec = ident_vec >= 0.35

        if probe_out.conformal_halfwidth_90 is not None:
            conf_hw_norm = torch.sqrt(
                ((probe_out.conformal_halfwidth_90 ** 2) * weights.unsqueeze(-1)).sum(dim=0).clamp(min=1e-8)
            )
            conf_hw_phys = conf_hw_norm * self.target_std
        else:
            conf_hw_phys = _Z_90_PI * phys_std

        has_batch_ref = bool(getattr(probe_out, "has_batch_reference", False))
        vigor_shift_t = getattr(probe_out, "vigor_shift_index", None)
        if vigor_shift_t is not None:
            vigor_shift = float((vigor_shift_t.squeeze(-1) * weights).sum().item())
        else:
            vigor_shift = 0.0

        continuous_dict: Dict[str, Dict[str, Any]] = {}
        for i, name in enumerate(self.continuous_target_names):
            mean_val = float(phys_mean[i].item())
            std_val = float(phys_std[i].item())
            chw_val = float(conf_hw_phys[i].item())
            ident_val = float(ident_vec[i].item())
            in_scope_val = bool(in_scope_vec[i].item())
            if in_scope_val:
                if name == "confinement_height_um" and mean_val >= 27.5:
                    scope_status = "identifiable_unconfined_clearance_ge_30um"
                else:
                    scope_status = "identifiable"
            elif name == "chamber_major_um" and len(in_scope_vec) > 2 and bool(in_scope_vec[2].item()):
                scope_status = "open_channel_streamwise_unbounded"
            elif name in ("chamber_major_um", "chamber_minor_um"):
                scope_status = "unbounded_no_lateral_walls"
            elif name == "temperature_c":
                is_wedged = float(phys_mean[0].item()) < 13.0
                if "confinement_regime" in self.discrete_tasks and "confinement_regime" in probe_out.disc_logits:
                    c_names = self.discrete_tasks["confinement_regime"]
                    p_c = (F.softmax(probe_out.disc_logits["confinement_regime"], dim=-1) * weights.unsqueeze(-1)).sum(dim=0)
                    if "tight_H10" in c_names and int(p_c.argmax().item()) == c_names.index("tight_H10"):
                        is_wedged = True
                if is_wedged:
                    scope_status = "immobilization_degenerate"
                elif not has_batch_ref:
                    scope_status = "unanchored_requires_batch_control"
                else:
                    scope_status = "immobilization_degenerate"
            else:
                scope_status = "unidentifiable_ill_posed"
            ci_lo = float(mean_val - chw_val)
            ci_hi = float(mean_val + chw_val)
            continuous_dict[name] = {
                "mean": mean_val,
                "std": std_val,
                "raw_estimate": float(raw_phys_mean[i].item()),
                "raw_std": float(raw_phys_std[i].item()),
                "identifiability_index": ident_val,
                "observability_score": ident_val,
                "in_scope": in_scope_val,
                "scope_status": scope_status,
                "conformal_halfwidth_90": chw_val,
                "uncertainty_interval": [ci_lo, ci_hi],
                "ci90_low": ci_lo,
                "ci90_high": ci_hi,
            }

        discrete_dict: Dict[str, Dict[str, Any]] = {}
        for task_name, class_names in self.discrete_tasks.items():
            logits_b = probe_out.disc_logits[task_name]
            probs_b = F.softmax(logits_b, dim=-1)
            agg_probs = (probs_b * weights.unsqueeze(-1)).sum(dim=0)
            pred_idx = int(agg_probs.argmax().item())
            discrete_dict[task_name] = {
                "pred_label": class_names[pred_idx],
                "pred_idx": pred_idx,
                "probs": {cls_name: float(agg_probs[c].item()) for c, cls_name in enumerate(class_names)},
            }

        probe_conf = float((probe_out.probe_confidence.squeeze(-1) * weights).sum().item())
        return {
            "continuous": continuous_dict,
            "phys_mean": phys_mean.detach().cpu(),
            "phys_std": phys_std.detach().cpu(),
            "raw_phys_mean": raw_phys_mean.detach().cpu(),
            "raw_phys_std": raw_phys_std.detach().cpu(),
            "identifiability_index": ident_vec.detach().cpu(),
            "in_scope": in_scope_vec.detach().cpu(),
            "discrete": discrete_dict,
            "probe_confidence": probe_conf,
            "has_batch_reference": has_batch_ref,
            "unanchored_vigor_shift_index": vigor_shift,
        }

    @torch.no_grad()
    def infer(
        self,
        obs: TopDownObservationBatch,
        cal_mode: Optional[str] = None,
        known_geometry: bool = False,
        obs_ref: Optional[TopDownObservationBatch] = None,
    ) -> Dict[str, Any]:
        """
        Zero-gradient, zero-leakage inference (Blind-Geometry by default, or Geometry-Given
        when `known_geometry=True`) returning physical-unit environment estimates, Recording-Cluster
        Split Conformal 90% intervals, physical observability diagnostics, behavioral mode fractions,
        and dreaming summary rates. When `obs_ref` is supplied, anchors thermal & batch vigor against
        the same-batch room-temperature control well.
        """
        if obs_ref is not None:
            ref_res = self.infer_with_reference(obs_query=obs, obs_ref=obs_ref, cal_mode=cal_mode)
            obs_dev_q = obs.to(self.device)
            perc_q, _, _, obs_ctx_q = self.model.probe_context(
                obs_dev_q, known_geometry=(True if known_geometry else None)
            )
            t_ctx_q = obs_ctx_q.positions.shape[2]
            valid_q = (obs_dev_q.mask[:, :, :t_ctx_q] & obs_dev_q.traj_mask.unsqueeze(-1)).unsqueeze(-1).float()
            mode_frac_q = (perc_q.mode_probs * valid_q).sum(dim=(0, 1, 2)) / valid_q.sum().clamp(min=1.0)
            ref_res["mode_fractions"] = {
                m_name: float(mode_frac_q[i].item()) for i, m_name in enumerate(MODE_NAMES)
            }
            dream_ro = self.dream_in_target_geometry(
                obs_dev_q, target_geometry=obs_dev_q.geometry, horizon_steps=self.model.horizon_steps, num_virtual_algae=64
            )
            ref_res["dreaming"] = {
                "passage_rate": float(dream_ro.passage_rate.mean().item()) if dream_ro.passage_rate is not None else 0.0,
                "trapping_rate": float(dream_ro.trapping_rate.mean().item()) if dream_ro.trapping_rate is not None else 0.0,
                "spatial_density": dream_ro.spatial_density.squeeze(0).detach().cpu() if dream_ro.spatial_density is not None else None,
                "rollout": dream_ro,
            }
            return ref_res

        obs.validate()
        self.model.eval()
        obs_dev = obs.to(self.device)

        prev_mode = self.cal_mode
        if cal_mode is not None:
            self.set_cal_mode(cal_mode)
        try:
            outputs = self.model(obs_dev, known_geometry=(True if known_geometry else None))
            perception_out = outputs["perception"]
            probe_out = outputs["probe"]
            decoded = self._decode_probe_summary(probe_out, obs_dev.traj_mask)

            # Behavioral mode fractions over valid context frames
            t_ctx = int(outputs["obs_steps"])
            valid_ctx = (obs_dev.mask[:, :, :t_ctx] & obs_dev.traj_mask.unsqueeze(-1)).unsqueeze(-1).float()
            mode_sum = (perception_out.mode_probs * valid_ctx).sum(dim=(0, 1, 2))
            mode_frac = mode_sum / valid_ctx.sum().clamp(min=1.0)
            mode_fractions = {
                m_name: float(mode_frac[i].item()) for i, m_name in enumerate(MODE_NAMES)
            }

            # Ensemble dreaming summary
            dream_rollout = self.dream_in_target_geometry(
                obs_dev, target_geometry=obs_dev.geometry, horizon_steps=self.model.horizon_steps, num_virtual_algae=64
            )
            dreaming_summary = {
                "passage_rate": float(dream_rollout.passage_rate.mean().item()) if dream_rollout.passage_rate is not None else 0.0,
                "trapping_rate": float(dream_rollout.trapping_rate.mean().item()) if dream_rollout.trapping_rate is not None else 0.0,
                "spatial_density": dream_rollout.spatial_density.squeeze(0).detach().cpu() if dream_rollout.spatial_density is not None else None,
                "rollout": dream_rollout,
            }
        finally:
            if cal_mode is not None:
                self.set_cal_mode(prev_mode)

        return {
            **decoded,
            "mode_fractions": mode_fractions,
            "dreaming": dreaming_summary,
            "probe": probe_out,
        }

    @torch.no_grad()
    def infer_batch(
        self,
        obs: TopDownObservationBatch,
        cal_mode: Optional[str] = None,
        known_geometry: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Batched zero-gradient, zero-leakage inference returning one
        per-episode physical-unit dictionary per batch item `b in [0, B)`.
        """
        obs.validate()
        self.model.eval()
        obs_dev = obs.to(self.device)

        prev_mode = self.cal_mode
        if cal_mode is not None:
            self.set_cal_mode(cal_mode)
        try:
            perception_out, probe_out, _, obs_ctx = self.model.probe_context(
                obs_dev, known_geometry=(True if known_geometry else None)
            )
            B = obs_dev.positions.shape[0]
            t_ctx = obs_ctx.positions.shape[2]

            results: List[Dict[str, Any]] = []
            for b in range(B):
                p_b = ProbeOutput(
                    z_trait=probe_out.z_trait[b : b + 1],
                    u_env_local=probe_out.u_env_local[b : b + 1],
                    z_env=probe_out.z_env[b : b + 1],
                    env_logvar=probe_out.env_logvar[b : b + 1],
                    cont_mean=probe_out.cont_mean[b : b + 1],
                    cont_std=probe_out.cont_std[b : b + 1],
                    disc_logits={k: v[b : b + 1] for k, v in probe_out.disc_logits.items()},
                    probe_confidence=probe_out.probe_confidence[b : b + 1],
                    identifiability_index=(
                        probe_out.identifiability_index[b : b + 1]
                        if probe_out.identifiability_index is not None
                        else None
                    ),
                    applicability_mask=(
                        probe_out.applicability_mask[b : b + 1]
                        if probe_out.applicability_mask is not None
                        else None
                    ),
                    raw_cont_mean=(
                        probe_out.raw_cont_mean[b : b + 1]
                        if probe_out.raw_cont_mean is not None
                        else None
                    ),
                    raw_cont_std=(
                        probe_out.raw_cont_std[b : b + 1]
                        if probe_out.raw_cont_std is not None
                        else None
                    ),
                    rel_logits=(
                        probe_out.rel_logits[b : b + 1]
                        if probe_out.rel_logits is not None
                        else None
                    ),
                    z_batch=(
                        probe_out.z_batch[b : b + 1]
                        if probe_out.z_batch is not None
                        else None
                    ),
                    conformal_halfwidth_90=(
                        probe_out.conformal_halfwidth_90[b : b + 1]
                        if probe_out.conformal_halfwidth_90 is not None
                        else None
                    ),
                    observability_mask=(
                        probe_out.observability_mask[b : b + 1]
                        if probe_out.observability_mask is not None
                        else None
                    ),
                    vigor_shift_index=(
                        probe_out.vigor_shift_index[b : b + 1]
                        if probe_out.vigor_shift_index is not None
                        else None
                    ),
                    has_batch_reference=bool(probe_out.has_batch_reference),
                )
                decoded_b = self._decode_probe_summary(
                    p_b,
                    obs_ctx.traj_mask[b : b + 1],
                    weights=torch.ones(1, device=self.device, dtype=torch.float32),
                )
                valid_b = (obs_ctx.mask[b : b + 1, :, :t_ctx] & obs_ctx.traj_mask[b : b + 1].unsqueeze(-1)).unsqueeze(-1).float()
                m_sum_b = (perception_out.mode_probs[b : b + 1] * valid_b).sum(dim=(0, 1, 2))
                m_frac_b = m_sum_b / valid_b.sum().clamp(min=1.0)
                decoded_b["mode_fractions"] = {
                    m_name: float(m_frac_b[i].item()) for i, m_name in enumerate(MODE_NAMES)
                }
                decoded_b["probe"] = p_b
                results.append(decoded_b)
        finally:
            if cal_mode is not None:
                self.set_cal_mode(prev_mode)

        return results

    @torch.no_grad()
    def infer_with_reference(
        self,
        obs_query: TopDownObservationBatch,
        obs_ref: TopDownObservationBatch,
        ref_baseline_obs: Optional[TopDownObservationBatch] = None,
        ref_expected_speed_um_s: Optional[float] = None,
        obs_steps: int = 60,
        cal_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Reference-anchored cargo/batch calibration inference:
        decouples whole-batch hydrodynamic/strain drag (`beta_drag`) from true environmental
        shift using `obs_ref`, returning both anchored and unanchored diagnostics.
        """
        obs_query.validate()
        obs_ref.validate()
        if ref_baseline_obs is not None:
            ref_baseline_obs.validate()
        self.model.eval()

        obs_q_dev = obs_query.to(self.device)
        obs_r_dev = obs_ref.to(self.device)
        ref_b_dev = ref_baseline_obs.to(self.device) if ref_baseline_obs is not None else None

        prev_mode = self.cal_mode
        if cal_mode is not None:
            self.set_cal_mode(cal_mode)
        try:
            res = self.model.infer_with_reference(
                obs_query=obs_q_dev,
                obs_ref=obs_r_dev,
                ref_baseline_obs=ref_b_dev,
                ref_expected_speed_um_s=ref_expected_speed_um_s,
                obs_steps=obs_steps,
            )
            anchored_dec = self._decode_probe_summary(res["probe"], obs_q_dev.traj_mask)
            unanchored_dec = self._decode_probe_summary(res["probe_unanchored"], obs_q_dev.traj_mask)
        finally:
            if cal_mode is not None:
                self.set_cal_mode(prev_mode)

        anchor_raw = res["anchor_info"]
        anchor_info = {
            "beta_drag": float(anchor_raw["beta_drag"].reshape(-1)[0].item()),
            "beta_v": float(anchor_raw.get("beta_v", anchor_raw["beta_drag"]).reshape(-1)[0].item()),
            "beta_omega": float(anchor_raw.get("beta_omega", anchor_raw["beta_drag"]).reshape(-1)[0].item()),
            "omega_chiral_rad_s": float(anchor_raw.get("omega_chiral_rad_s", torch.zeros(1)).reshape(-1)[0].item()),
            "delta_omega_chiral_rad_s": float(
                anchor_raw.get("delta_omega_chiral_rad_s", torch.zeros(1)).reshape(-1)[0].item()
            ),
            "b_ref": anchor_raw["b_ref"].detach().cpu(),
            "b_base": anchor_raw["b_base"].detach().cpu(),
        }
        return {
            "anchored": anchored_dec,
            "unanchored": unanchored_dec,
            "continuous": anchored_dec["continuous"],
            "discrete": anchored_dec["discrete"],
            "phys_mean": anchored_dec["phys_mean"],
            "phys_std": anchored_dec["phys_std"],
            "raw_phys_mean": anchored_dec["raw_phys_mean"],
            "identifiability_index": anchored_dec["identifiability_index"],
            "in_scope": anchored_dec["in_scope"],
            "probe_confidence": anchored_dec["probe_confidence"],
            "unanchored_continuous": unanchored_dec["continuous"],
            "unanchored_discrete": unanchored_dec["discrete"],
            "unanchored_phys_mean": unanchored_dec["phys_mean"],
            "unanchored_phys_std": unanchored_dec["phys_std"],
            "anchor_info": anchor_info,
            "beta_v_est": anchor_info["beta_v"],
            "beta_omega_est": anchor_info["beta_omega"],
            "beta_drag_est": anchor_info["beta_drag"],
            "probe": res["probe"],
            "probe_unanchored": res["probe_unanchored"],
        }

    @torch.no_grad()
    def infer_spatial_field(
        self,
        obs: TopDownObservationBatch,
        grid_shape: Tuple[int, int] = (4, 4),
        branch_masks: Optional[Dict[str, torch.Tensor]] = None,
        min_frames_per_patch: int = 10,
        kernel_sigma_um: Optional[float] = None,
        subsegment_steps: int = 25,
        obs_steps: Optional[int] = None,
        cal_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Infer spatially heterogeneous microenvironment field z_env(x, y) over a (G_y, G_x) grid.
        Computes a shared global `grid_bounds_xy` across all `B > 1` chunks before patch assignment
        so every chunk aligns on the exact same spatial grid.
        """
        obs.validate()
        self.model.eval()
        obs_dev = obs.to(self.device)
        t_ctx = min(obs_dev.positions.shape[2], self.model.obs_steps if obs_steps is None else obs_steps)
        obs_ctx = obs_dev.slice_time(0, t_ctx).blind_copy()

        # Shared global grid_bounds_xy across ALL B chunks
        eff_all = obs_ctx.mask & obs_ctx.traj_mask.unsqueeze(-1)
        pts_all = obs_ctx.positions[eff_all]
        if pts_all.numel() == 0:
            shared_bounds = torch.tensor([[-50.0, -50.0, 50.0, 50.0]], device=self.device, dtype=obs_ctx.positions.dtype)
        else:
            mn = pts_all.min(dim=0).values
            mx = pts_all.max(dim=0).values
            span = (mx - mn).clamp(min=20.0)
            pad = 0.05 * span
            cen = 0.5 * (mn + mx)
            half = 0.5 * span + pad
            shared_bounds = torch.cat([cen - half, cen + half], dim=-1).unsqueeze(0)  # [1, 4]

        prev_mode = self.cal_mode
        if cal_mode is not None:
            self.set_cal_mode(cal_mode)
        try:
            sf = self.model.forward_spatial_field(
                obs_dev,
                grid_shape=grid_shape,
                grid_bounds_xy=shared_bounds,
                branch_masks=branch_masks,
                min_frames_per_patch=min_frames_per_patch,
                kernel_sigma_um=kernel_sigma_um,
                subsegment_steps=subsegment_steps,
                obs_steps=t_ctx,
            )
        finally:
            if cal_mode is not None:
                self.set_cal_mode(prev_mode)

        B = sf.z_env_field.shape[0]
        cov = sf.patch_coverage  # [B, G_y, G_x]
        cov_sum = cov.sum(dim=0)  # [G_y, G_x]
        if B == 1:
            z_env_field = sf.z_env_field[0]
            cont_mean_norm = sf.cont_mean_field[0]
            cont_std_norm = sf.cont_std_field[0]
            flow_prob_field = sf.flow_prob_field[0]
            ident_field = sf.identifiability_field[0] if sf.identifiability_field is not None else None
        else:
            has_cov = cov_sum.unsqueeze(0) > 1e-4
            w_patch = torch.where(has_cov, cov, torch.ones_like(cov))
            w_patch = w_patch / w_patch.sum(dim=0, keepdim=True).clamp(min=1e-6)  # [B, G_y, G_x]
            z_env_field = (sf.z_env_field * w_patch.unsqueeze(-1)).sum(dim=0)
            cont_mean_norm = (sf.cont_mean_field * w_patch.unsqueeze(-1)).sum(dim=0)
            sec_m = ((sf.cont_std_field ** 2 + sf.cont_mean_field ** 2) * w_patch.unsqueeze(-1)).sum(dim=0)
            cont_std_norm = torch.sqrt((sec_m - cont_mean_norm ** 2).clamp(min=1e-8))
            flow_prob_field = (sf.flow_prob_field * w_patch).sum(dim=0)
            ident_field = (
                (sf.identifiability_field * w_patch.unsqueeze(-1)).sum(dim=0)
                if sf.identifiability_field is not None
                else None
            )

        t_m_view = self.target_mean.view(1, 1, -1)
        t_s_view = self.target_std.view(1, 1, -1)
        cont_mean_phys = cont_mean_norm * t_s_view + t_m_view
        cont_std_phys = cont_std_norm * t_s_view

        branches_out: Optional[Dict[str, Dict[str, Any]]] = None
        if branch_masks is not None:
            branches_out = {}
            G_y, G_x = sf.grid_shape
            for b_name, b_mask in branch_masks.items():
                bm = b_mask.to(device=self.device, dtype=torch.bool)
                if bm.ndim == 3:
                    bm = bm[0]
                if bm.shape != (G_y, G_x):
                    raise ValueError(f"branch_masks['{b_name}'] shape {tuple(bm.shape)} != grid_shape {(G_y, G_x)}.")
                bm_f = bm.to(cov_sum.dtype)
                bw = cov_sum * bm_f
                bw_eff = bw if float(bw.sum().item()) > 1e-4 else bm_f
                bw_norm = bw_eff / bw_eff.sum().clamp(min=1e-6)
                b_mean_phys = (cont_mean_phys * bw_norm.unsqueeze(-1)).sum(dim=(0, 1))
                b_sec = ((cont_std_phys ** 2 + cont_mean_phys ** 2) * bw_norm.unsqueeze(-1)).sum(dim=(0, 1))
                b_std_phys = torch.sqrt((b_sec - b_mean_phys ** 2).clamp(min=1e-8))
                b_flow = float((flow_prob_field * bw_norm).sum().item())
                b_cov = float(bw.sum().item())
                b_ident = (
                    (ident_field * bw_norm.unsqueeze(-1)).sum(dim=(0, 1))
                    if ident_field is not None
                    else torch.ones_like(b_mean_phys)
                )
                branches_out[b_name] = {
                    "cont_mean": b_mean_phys.detach().cpu(),
                    "cont_std": b_std_phys.detach().cpu(),
                    "flow_prob": b_flow,
                    "coverage": b_cov,
                    "identifiability_index": b_ident.detach().cpu(),
                    "continuous": {
                        cname: {
                            "mean": float(b_mean_phys[i].item()),
                            "std": float(b_std_phys[i].item()),
                            "identifiability_index": float(b_ident[i].item()),
                            "in_scope": bool(b_ident[i].item() >= 0.35),
                        }
                        for i, cname in enumerate(self.continuous_target_names)
                    },
                }

        return {
            "grid_bounds_xy": shared_bounds[0].detach().cpu(),
            "grid_shape": sf.grid_shape,
            "z_env_field": z_env_field.detach().cpu(),
            "cont_mean_field": cont_mean_phys.detach().cpu(),
            "cont_std_field": cont_std_phys.detach().cpu(),
            "cont_mean_field_norm": cont_mean_norm.detach().cpu(),
            "cont_std_field_norm": cont_std_norm.detach().cpu(),
            "flow_prob_field": flow_prob_field.detach().cpu(),
            "patch_coverage": cov_sum.detach().cpu(),
            "identifiability_field": ident_field.detach().cpu() if ident_field is not None else None,
            "branches": branches_out,
            "spatial_field": sf,
        }

    @torch.no_grad()
    def dream_microfluidic_maze(
        self,
        obs_or_z_env: Union[TopDownObservationBatch, torch.Tensor],
        geometry: Geometry2D,
        z_trait_samples: Optional[torch.Tensor] = None,
        taxis_field: Optional[torch.Tensor] = None,
        horizon_steps: int = 80,
        num_samples: int = 32,
        dt: float = 0.05,
        seed: int = 42,
        inlet_spawn: bool = False,
        carrier_flow_speed_um_s: Optional[float] = None,
        disable_taxis: bool = False,
    ) -> Dict[str, Any]:
        """
        Dream virtual microalgae ensemble inside an arbitrary microfluidic SDF/Stokes maze
        with optional taxis guidance field (`use_context_priors=False`), returning trajectories,
        arrival rates, trapping rate, wall penetration rate (SDF < 0), and exit branch split ratios.
        """
        self.model.eval()
        if isinstance(obs_or_z_env, TopDownObservationBatch):
            obs_or_z_env.validate()
            obs_dev = obs_or_z_env.to(self.device)
            _, probe_out, _, obs_ctx = self.model.probe_context(obs_dev)
            B_obs = obs_dev.positions.shape[0]
            if B_obs == 1:
                z_env = probe_out.z_env
                z_traits = z_trait_samples.to(self.device) if z_trait_samples is not None else probe_out.z_trait
                traj_mask = obs_ctx.traj_mask if z_trait_samples is None else None
            else:
                traj_counts = obs_dev.traj_mask.float().sum(dim=1).clamp(min=1.0)
                weights = probe_out.probe_confidence.squeeze(-1) * traj_counts
                weights = weights / weights.sum().clamp(min=1e-8)
                z_env = (probe_out.z_env * weights.unsqueeze(-1)).sum(dim=0, keepdim=True)
                if z_trait_samples is not None:
                    z_traits = z_trait_samples.to(self.device)
                else:
                    valid_traits = probe_out.z_trait[obs_ctx.traj_mask]
                    z_traits = valid_traits.unsqueeze(0)
                traj_mask = None
        else:
            z_env = obs_or_z_env.to(device=self.device, dtype=torch.float32)
            if z_env.ndim == 1:
                z_env = z_env.unsqueeze(0)
            B_z = z_env.shape[0]
            if z_trait_samples is not None:
                z_traits = z_trait_samples.to(device=self.device, dtype=z_env.dtype)
                if z_traits.ndim == 2:
                    z_traits = z_traits.unsqueeze(0)
                if z_traits.shape[0] == 1 and B_z > 1:
                    z_traits = z_traits.expand(B_z, -1, -1)
            else:
                gen = torch.Generator(device=self.device).manual_seed(int(seed))
                raw_t = torch.randn((B_z, int(num_samples), self.model.d_trait), device=self.device, dtype=z_env.dtype, generator=gen)
                z_traits = F.normalize(raw_t, p=2, dim=-1)
            traj_mask = None

        B_eff = z_env.shape[0]
        geom_dev = geometry.to(self.device)
        if B_eff > 1:
            geom_dev = _repeat_geometry_for_batch(geom_dev, B_eff)  # type: ignore[assignment]
        elif B_eff == 1:
            geom_dev = _slice_geometry_first(geom_dev)  # type: ignore[assignment]

        taxis_dev = (
            None
            if disable_taxis
            else (taxis_field.to(device=self.device, dtype=z_env.dtype) if taxis_field is not None else None)
        )
        if disable_taxis and geom_dev.taxis_field_grid is not None:
            geom_dev = Geometry2D(
                geom_type=geom_dev.geom_type,
                bounds_xy=geom_dev.bounds_xy,
                center_axes=geom_dev.center_axes,
                polygon_verts=geom_dev.polygon_verts,
                polygon_mask=geom_dev.polygon_mask,
                sdf_grid=geom_dev.sdf_grid,
                sdf_bounds_xy=geom_dev.sdf_bounds_xy,
                flow_field_grid=geom_dev.flow_field_grid,
                taxis_field_grid=None,
                target_exit_masks=geom_dev.target_exit_masks,
            )
        dream_params = inspect.signature(self.model.world_model.dream_ensemble).parameters
        dream_kwargs: Dict[str, Any] = {
            "z_env": z_env,
            "z_trait_samples": z_traits,
            "geometry": geom_dev,
            "horizon_steps": int(horizon_steps),
            "num_virtual_algae": int(num_samples),
            "dt": float(dt),
            "traj_mask": traj_mask,
            "seed": seed,
        }
        if "use_context_priors" in dream_params:
            dream_kwargs["use_context_priors"] = False
        if "inlet_spawn" in dream_params:
            dream_kwargs["inlet_spawn"] = bool(inlet_spawn)
        if "carrier_flow_speed_um_s" in dream_params and carrier_flow_speed_um_s is not None:
            dream_kwargs["carrier_flow_speed_um_s"] = float(carrier_flow_speed_um_s)
        if "taxis_field" in dream_params:
            dream_kwargs["taxis_field"] = taxis_dev
        elif taxis_dev is not None and taxis_dev.ndim == 4 and geom_dev.taxis_field_grid is None:
            geom_dev = Geometry2D(
                geom_type=geom_dev.geom_type,
                bounds_xy=geom_dev.bounds_xy,
                center_axes=geom_dev.center_axes,
                polygon_verts=geom_dev.polygon_verts,
                polygon_mask=geom_dev.polygon_mask,
                sdf_grid=geom_dev.sdf_grid,
                sdf_bounds_xy=geom_dev.sdf_bounds_xy,
                flow_field_grid=geom_dev.flow_field_grid,
                taxis_field_grid=taxis_dev,
                target_exit_masks=geom_dev.target_exit_masks,
            )
            dream_kwargs["geometry"] = geom_dev

        ro = self.model.world_model.dream_ensemble(**dream_kwargs)
        pos_eval = ro.sampled_positions if ro.sampled_positions is not None else ro.pred_positions
        maze_metrics = compute_maze_delivery_metrics(
            sampled_positions=pos_eval,
            geometry=geom_dev,
            sampled_mode_logits=ro.pred_mode_logits,
            dt=float(dt),
        )

        return {
            "rollout": ro,
            "pred_positions": ro.pred_positions.detach().cpu(),
            "trajectories": ro.pred_positions.detach().cpu(),
            "spatial_density": ro.spatial_density.detach().cpu() if ro.spatial_density is not None else None,
            "arrival_rate": float(maze_metrics["overall_arrival_rate"]),
            "overall_arrival_rate": float(maze_metrics["overall_arrival_rate"]),
            "trapping_rate": float(maze_metrics["trapping_rate"]),
            "persistent_trapping_rate": float(maze_metrics.get("persistent_trapping_rate", maze_metrics["trapping_rate"])),
            "transient_avoidance_rate": float(maze_metrics.get("transient_avoidance_rate", 0.0)),
            "wall_penetration_rate": float(maze_metrics["wall_penetration_rate"]),
            "min_sdf_um": float(maze_metrics["min_sdf_um"]),
            "exit_arrival_rates": dict(maze_metrics["exit_arrival_rates"]),
            "branch_split_ratios": dict(maze_metrics["branch_split_ratios"]),
        }

    @torch.no_grad()
    def dream_in_target_geometry(
        self,
        obs: TopDownObservationBatch,
        target_geometry: Optional[Geometry2D],
        horizon_steps: int = 40,
        num_virtual_algae: int = 64,
    ) -> RolloutOutput:
        """
        Zero-gradient forward dreaming in a candidate 2D channel/chamber geometry
        for pre-delivery screening.
        """
        obs.validate()
        self.model.eval()
        obs_dev = obs.to(self.device)
        _, probe_out, _, obs_ctx = self.model.probe_context(obs_dev)

        dream_params = inspect.signature(self.model.world_model.dream_ensemble).parameters
        B = obs_dev.positions.shape[0]
        if B == 1:
            geom_dev = target_geometry.to(self.device) if target_geometry is not None else None
            dream_kwargs: Dict[str, Any] = {
                "z_env": probe_out.z_env,
                "z_trait_samples": probe_out.z_trait,
                "geometry": geom_dev,
                "horizon_steps": horizon_steps,
                "num_virtual_algae": num_virtual_algae,
                "dt": self.model.dt,
                "traj_mask": obs_ctx.traj_mask,
            }
            if "use_context_priors" in dream_params:
                dream_kwargs["use_context_priors"] = False
            return self.model.world_model.dream_ensemble(**dream_kwargs)

        # Pool chunked FOV into a single FOV representation for ensemble dreaming
        traj_counts = obs_dev.traj_mask.float().sum(dim=1).clamp(min=1.0)
        weights = probe_out.probe_confidence.squeeze(-1) * traj_counts
        weights = weights / weights.sum().clamp(min=1e-8)

        z_env_agg = (probe_out.z_env * weights.unsqueeze(-1)).sum(dim=0, keepdim=True)  # [1, D_env]
        valid_traits = probe_out.z_trait[obs_ctx.traj_mask]  # [N_valid, D_trait]
        z_trait_agg = valid_traits.unsqueeze(0)  # [1, N_valid, D_trait]

        geom_single = _slice_geometry_first(target_geometry.to(self.device)) if target_geometry is not None else None
        dream_kwargs = {
            "z_env": z_env_agg,
            "z_trait_samples": z_trait_agg,
            "geometry": geom_single,
            "horizon_steps": horizon_steps,
            "num_virtual_algae": num_virtual_algae,
            "dt": self.model.dt,
            "traj_mask": None,
        }
        if "use_context_priors" in dream_params:
            dream_kwargs["use_context_priors"] = False
        return self.model.world_model.dream_ensemble(**dream_kwargs)

    @torch.no_grad()
    def dream_from_design(
        self,
        geometry: Geometry2D,
        phys_spec: Optional[PhysicalDesignSpec] = None,
        source_obs: Optional[TopDownObservationBatch] = None,
        source_phys_spec: Optional[PhysicalDesignSpec] = None,
        horizon_steps: int = 80,
        num_samples: int = 64,
        dt: float = 0.05,
        seed: int = 42,
        inlet_spawn: bool = False,
        carrier_flow_speed_um_s: Optional[float] = None,
        taxis_field: Optional[torch.Tensor] = None,
        disable_taxis: bool = False,
        cargo_speed_scale: float = 1.0,
        cargo_turn_scale: float = 1.0,
        cargo_chiral_bias_rad_s: float = 0.0,
    ) -> Dict[str, Any]:
        """
        Zero-Target-Video CAD Design-to-Sim Pre-Screening:
        Predicts trajectories, arrival rates, trapping rates, wall penetration rate, and branch
        split ratios directly from CAD `geometry` + `phys_spec` (`H(x,y), gamma_dot, T_env`),
        optionally calibrated from a baseline culture recording `source_obs`, without requiring
        any video of the target microfluidic chip.
        """
        self.model.eval()
        geom_dev = _slice_geometry_first(geometry.to(self.device))
        assert geom_dev is not None
        if disable_taxis and geom_dev.taxis_field_grid is not None:
            geom_dev = Geometry2D(
                geom_type=geom_dev.geom_type,
                bounds_xy=geom_dev.bounds_xy,
                center_axes=geom_dev.center_axes,
                polygon_verts=geom_dev.polygon_verts,
                polygon_mask=geom_dev.polygon_mask,
                sdf_grid=geom_dev.sdf_grid,
                sdf_bounds_xy=geom_dev.sdf_bounds_xy,
                flow_field_grid=geom_dev.flow_field_grid,
                taxis_field_grid=None,
                target_exit_masks=geom_dev.target_exit_masks,
                geom_type_ids=geom_dev.geom_type_ids,
                height_grid_um=geom_dev.height_grid_um,
            )
        taxis_dev = None if disable_taxis else (taxis_field.to(self.device) if taxis_field is not None else None)
        ps_dev = phys_spec.to(self.device) if phys_spec is not None else PhysicalDesignSpec()

        if source_obs is not None:
            source_obs.validate()
            src_dev = source_obs.to(self.device)
            if src_dev.positions.shape[0] > 1:
                geom_dev = _repeat_geometry_for_batch(geom_dev, src_dev.positions.shape[0])  # type: ignore[assignment]
            sps_dev = source_phys_spec.to(self.device) if source_phys_spec is not None else None
        else:
            src_dev = None
            sps_dev = None

        ro = self.model.dream_from_design(
            target_geometry=geom_dev,
            phys_spec=ps_dev,
            source_obs=src_dev,
            source_phys_spec=sps_dev,
            horizon_steps=int(horizon_steps),
            num_virtual_algae=int(num_samples),
            seed=int(seed),
            taxis_field=taxis_dev,
            inlet_spawn=bool(inlet_spawn),
            carrier_flow_speed_um_s=carrier_flow_speed_um_s,
            cargo_speed_scale=float(cargo_speed_scale),
            cargo_turn_scale=float(cargo_turn_scale),
            cargo_chiral_bias_rad_s=float(cargo_chiral_bias_rad_s),
        )
        pos_eval = ro.sampled_positions if ro.sampled_positions is not None else ro.pred_positions
        maze_metrics = compute_maze_delivery_metrics(
            sampled_positions=pos_eval,
            geometry=geom_dev,
            sampled_mode_logits=ro.pred_mode_logits,
            dt=float(dt),
        )
        return {
            "rollout": ro,
            "pred_positions": ro.pred_positions.detach().cpu(),
            "trajectories": ro.pred_positions.detach().cpu(),
            "spatial_density": ro.spatial_density.detach().cpu() if ro.spatial_density is not None else None,
            "arrival_rate": float(maze_metrics["overall_arrival_rate"]),
            "overall_arrival_rate": float(maze_metrics["overall_arrival_rate"]),
            "trapping_rate": float(maze_metrics["trapping_rate"]),
            "persistent_trapping_rate": float(maze_metrics.get("persistent_trapping_rate", maze_metrics["trapping_rate"])),
            "transient_avoidance_rate": float(maze_metrics.get("transient_avoidance_rate", 0.0)),
            "wall_penetration_rate": float(maze_metrics["wall_penetration_rate"]),
            "min_sdf_um": float(maze_metrics["min_sdf_um"]),
            "exit_arrival_rates": dict(maze_metrics["exit_arrival_rates"]),
            "branch_split_ratios": dict(maze_metrics["branch_split_ratios"]),
        }

    def adapt_few_shot(
        self,
        support_obs: TopDownObservationBatch,
        support_targets: EnvironmentTargets,
        steps: int = 35,
        lr: float = 2.5e-3,
        l2_anchor: float = 1e-2,
        full_finetune: bool = False,
    ) -> Dict[str, Any]:
        """
        Closed-loop sample-efficient wet-lab media/species adaptation on 8-48 pilot trajectories.
        By default (`full_finetune=False`), updates ONLY the low-rank latent media adapter, affine
        continuous scale/shift, discrete classification readouts, and ciliary/dream priors (4,790 params)
        with L2 anchoring to the pretrained checkpoint, then augments the measured conformal manifold bank
        `B_k^+` with the adapted support embeddings so applicability gating covers the new target medium.
        Never called during `infer()`. Restores `.eval()` mode on completion.
        """
        support_obs.validate()
        obs_dev = support_obs.to(self.device)
        tgt_dev = support_targets.to(self.device)

        loss_fn = AlgaeProbeLoss(d_trait=self.model.d_trait, lambda_dis=0.0).to(self.device)
        if self._loss_state_dict is not None:
            loss_fn.load_state_dict(self._loss_state_dict, strict=False)

        if full_finetune:
            adapt_params = list(self.model.probe.parameters()) + list(self.model.world_model.parameters())
            self.model.train()
        else:
            adapt_params = list(self.model.probe.few_shot_parameters()) + list(
                self.model.world_model.few_shot_parameters()
            )
            # Keep backbone dropout/LayerNorm statistics deterministic on tiny 8-48 trajectory pilot sets
            self.model.eval()
            self.model.world_model.train()
            self.model.probe.train()
            for mod in self.model.probe.modules():
                if isinstance(mod, torch.nn.Dropout):
                    mod.eval()

        anchor_snapshots = [p.detach().clone() for p in adapt_params]
        optimizer = torch.optim.AdamW(adapt_params, lr=lr, weight_decay=1e-4)

        raw_cont_supp = tgt_dev.cont_targets * self.target_std.unsqueeze(0) + self.target_mean.unsqueeze(0)
        ps_supp = build_leak_free_phys_spec(
            raw_cont_targets=raw_cont_supp,
            cont_mask=tgt_dev.cont_mask,
            disc_targets=tgt_dev.disc_targets,
            geometry=obs_dev.geometry,
        ).to(self.device)

        with torch.no_grad():
            future_mode_probs = self.model.compute_future_mode_targets(obs_dev)
            perc_c, _, x_kin_c, obs_c = self.model.probe_context(obs_dev)
            eff_m_c = obs_c.mask & obs_c.traj_mask.unsqueeze(-1)
            p_loss_c, p_dict_c = self.model.perception.compute_switching_loss(perc_c, x_kin_c, eff_m_c)
            cached_perc = (perc_c, x_kin_c, obs_c, p_loss_c, p_dict_c)

        init_loss_val: Optional[float] = None
        final_loss_val: float = 0.0
        orig_p_dream = float(self.model.world_model.p_dream_prior)
        if not full_finetune:
            self.model.world_model.p_dream_prior = 0.0
        try:
            for step_idx in range(max(1, int(steps))):
                optimizer.zero_grad()
                if full_finetune:
                    outputs = self.model(obs_dev, phys_spec=ps_supp, cached_perception=cached_perc)
                    t_ctx_s = int(outputs["obs_steps"])
                    loss, _ = loss_fn(
                        obs_dev,
                        tgt_dev,
                        outputs,
                        obs_steps=t_ctx_s,
                        future_mode_probs=future_mode_probs,
                    )
                else:
                    # Match test-time video-only rollout contract (phys_spec=None, drop_ctx=0) and avoid
                    # Jensen speed inflation from vector-averaged multi-sample displacement norms.
                    outputs = self.model(obs_dev, phys_spec=None, cached_perception=cached_perc)
                    t_ctx_s = int(outputs["obs_steps"])
                    loss_env, _ = loss_fn.compute_env_loss(
                        outputs["probe"],
                        tgt_dev,
                        head_means=outputs.get("probe_head_means"),
                        head_stds=outputs.get("probe_head_stds"),
                    )
                    loss = loss_env + 0.25 * outputs["wm_aux_loss"]
                    ro_s = outputs.get("rollout")
                    if ro_s is not None and obs_dev.positions.shape[2] > t_ctx_s:
                        h_s = min(ro_s.pred_positions.shape[2], obs_dev.positions.shape[2] - t_ctx_s)
                        gt_p_s = obs_dev.positions[:, :, t_ctx_s : t_ctx_s + h_s, :]
                        gt_m_s = obs_dev.mask[:, :, t_ctx_s : t_ctx_s + h_s] & obs_dev.traj_mask.unsqueeze(-1)
                        if bool(gt_m_s.any().item()):
                            err_p_s = torch.linalg.norm(ro_s.pred_positions[:, :, :h_s, :] - gt_p_s, dim=-1)
                            loss = loss + 0.85 * (err_p_s[gt_m_s].mean() / 10.0)
                            if future_mode_probs is not None:
                                log_mp = F.log_softmax(ro_s.pred_mode_logits[:, :, :h_s, :], dim=-1)
                                tgt_mp = future_mode_probs[:, :, :h_s, :].detach()
                                loss = loss + 0.25 * (-(tgt_mp * log_mp).sum(dim=-1))[gt_m_s].mean()
                if l2_anchor > 0.0:
                    reg = sum(((p - p0) ** 2).mean() for p, p0 in zip(adapt_params, anchor_snapshots))
                    loss = loss + float(l2_anchor) * reg
                if init_loss_val is None:
                    init_loss_val = float(loss.detach().item())
                final_loss_val = float(loss.detach().item())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(adapt_params, max_norm=1.0)
                optimizer.step()
        finally:
            self.model.world_model.p_dream_prior = orig_p_dream

        self.model.eval()

        # Augment conformal support & target-specific measured banks with adapted pilot embeddings
        with torch.no_grad():
            _, p_supp, _, _ = self.model.probe_context(obs_dev)
            z_supp = p_supp.z_env.detach().float()  # [B_s, D_env]
            probe_mod = self.model.probe
            B_s = z_supp.shape[0]
            if B_s > 0:
                max_global = probe_mod.cal_z_bank.shape[0]
                cur_n = int(probe_mod.cal_bank_size.item())
                if cur_n >= 5:
                    combined = torch.cat([probe_mod.cal_z_bank[:cur_n], z_supp], dim=0)
                    if combined.shape[0] > max_global:
                        combined = combined[-max_global:]
                    probe_mod.cal_z_bank[: combined.shape[0]].copy_(combined)
                    probe_mod.cal_bank_size.fill_(combined.shape[0])

                max_t = probe_mod.cal_target_pos_banks.shape[1]
                cm = tgt_dev.cont_mask.bool()
                if int(probe_mod.cal_target_pos_counts.sum().item()) >= 5:
                    for k in range(min(cm.shape[1], probe_mod.cont_dim)):
                        z_k = z_supp[cm[:, k]]
                        if z_k.shape[0] > 0:
                            nk = int(probe_mod.cal_target_pos_counts[k].item())
                            comb_k = torch.cat([probe_mod.cal_target_pos_banks[k, :nk], z_k], dim=0)
                            if comb_k.shape[0] > max_t:
                                comb_k = comb_k[-max_t:]
                            probe_mod.cal_target_pos_banks[k, : comb_k.shape[0]].copy_(comb_k)
                            probe_mod.cal_target_pos_counts[k].fill_(comb_k.shape[0])

        return {
            "adapted_param_count": int(sum(p.numel() for p in adapt_params)),
            "init_loss": float(init_loss_val or 0.0),
            "final_loss": float(final_loss_val),
        }
