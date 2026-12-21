"""Behavioral Response & Pre-Delivery Screening Atlas Builder (`BehavioralAtlasBuilder`)."""

from __future__ import annotations

import inspect
import json
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.io
import torch
import torch.nn.functional as F
from scipy import stats

from algae_probe.contracts import (
    CONTINUOUS_TARGET_NAMES,
    DEFAULT_ROOM_TEMP_C,
    DISCRETE_TASKS,
    Geometry2D,
    PhysicalDesignSpec,
    TopDownObservationBatch,
    UNCONFINED_HEIGHT_UM,
)
from algae_probe.data.schema import CANONICAL_DT, H_STEPS, MODE_NAMES, OBS_STEPS
from algae_probe.evaluation.metrics import (
    compute_empirical_delivery_rates,
    compute_maze_delivery_metrics,
)
from algae_probe.sdf_flow import (
    make_pillar_array_geometry,
    make_u_bend_maze_geometry,
    make_y_bifurcation_geometry,
)


def _jsd_1d(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    p = np.asarray(p, dtype=np.float64) + eps
    q = np.asarray(q, dtype=np.float64) + eps
    p /= p.sum()
    q /= q.sum()
    m = 0.5 * (p + q)
    return float(max(0.0, 0.5 * (np.sum(p * np.log(p / m)) + np.sum(q * np.log(q / m)))))


class BehavioralAtlasBuilder:
    """
    Aggregates real microalgae dataset behavioral statistics, world-model dreaming
    parameter sweeps across candidate 2D geometries, and biophysical cross-checks
    against `williams_polin_2022` and `drum_prx2026`.
    """

    def __init__(
        self,
        raw_root: Path = Path("data/raw"),
        output_dir: Path = Path("experiments/results/atlas"),
        device: str = "cpu",
    ) -> None:
        self.raw_root = Path(raw_root)
        self.output_dir = Path(output_dir)
        self.device = device

    @torch.no_grad()
    def aggregate_real_datasets(
        self,
        dataset: Any,
        model: Optional[torch.nn.Module] = None,
        batch_size: int = 32,
        obs_steps: int = OBS_STEPS,
    ) -> pd.DataFrame:
        """
        Aggregate per-(dataset, condition) kinematics, behavioral mode fractions,
        empirical vs dreamed passage/trapping rates, and probe accuracy across real datasets.
        """
        from torch.utils.data import DataLoader
        from algae_probe.data.datamodule import collate_episodes

        loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_episodes
        )
        if model is not None:
            model.eval()

        records: Dict[Tuple[str, str], Dict[str, Any]] = {}

        for obs, targets, extras in loader:
            obs_dev = obs.to(self.device)
            B, N, T, _ = obs.positions.shape

            # Run model if available
            mode_probs_np: Optional[np.ndarray] = None
            pred_passage_np: Optional[np.ndarray] = None
            pred_trapping_np: Optional[np.ndarray] = None
            pred_cont_phys: Optional[np.ndarray] = None
            raw_cont_phys: Optional[np.ndarray] = None
            ident_np: Optional[np.ndarray] = None
            app_mask_np: Optional[np.ndarray] = None

            if model is not None:
                geom_batch = extras.get("geometry")
                if geom_batch is not None:
                    geom_batch = geom_batch.to(self.device)
                    obs_for_model = TopDownObservationBatch(
                        positions=obs_dev.positions,
                        times=obs_dev.times,
                        mask=obs_dev.mask,
                        traj_mask=obs_dev.traj_mask,
                        geometry=geom_batch,
                    )
                else:
                    obs_for_model = obs_dev
                out = model(obs_for_model, obs_steps=obs_steps)
                perc = out.get("perception")
                probe = out.get("probe")
                rollout = out.get("rollout")
                if perc is not None:
                    mode_probs_np = perc.mode_probs.detach().cpu().numpy()
                if rollout is not None and rollout.passage_rate is not None:
                    pred_passage_np = rollout.passage_rate.detach().cpu().numpy().reshape(-1)
                    pred_trapping_np = rollout.trapping_rate.detach().cpu().numpy().reshape(-1)
                if probe is not None:
                    t_mean = extras["target_mean"].numpy().reshape(1, -1)
                    t_std = extras["target_std"].numpy().reshape(1, -1)
                    pred_cont_phys = (
                        probe.cont_mean.detach().cpu().numpy() * t_std + t_mean
                    )
                    if getattr(probe, "raw_cont_mean", None) is not None:
                        raw_cont_phys = (
                            probe.raw_cont_mean.detach().cpu().numpy() * t_std + t_mean
                        )
                    else:
                        raw_cont_phys = pred_cont_phys
                    if getattr(probe, "identifiability_index", None) is not None:
                        ident_np = probe.identifiability_index.detach().cpu().numpy()
                    else:
                        ident_np = np.ones_like(pred_cont_phys)
                    if getattr(probe, "applicability_mask", None) is not None:
                        app_mask_np = probe.applicability_mask.detach().cpu().numpy().astype(bool)
                    else:
                        app_mask_np = ident_np >= 0.35

            pos_np = obs.positions.numpy()
            times_np = obs.times.numpy()
            mask_np = obs.mask.numpy()
            tmask_np = obs.traj_mask.numpy()
            raw_cont = extras["raw_cont_targets"].numpy()
            cont_mask = targets.cont_mask.numpy()

            # Compute empirical future passage/trapping rates per episode on [obs_steps:]
            t_fut_start = min(obs_steps, T - 1)
            for b in range(B):
                dname = targets.dataset_names[b]
                cname = targets.condition_names[b]
                key = (dname, cname)
                if key not in records:
                    records[key] = {
                        "dataset_name": dname,
                        "condition_name": cname,
                        "n_episodes": 0,
                        "n_trajectories": 0,
                        "speeds": [],
                        "abs_omegas": [],
                        "persistences": [],
                        "mode_fractions": [],
                        "emp_passage": [],
                        "emp_trapping": [],
                        "pred_passage": [],
                        "pred_trapping": [],
                        "cont_true": [],
                        "cont_mask": [],
                        "cont_pred": [],
                        "cont_raw_pred": [],
                        "cont_ident": [],
                        "cont_in_scope": [],
                        "geom_type": extras["geom_types"][b],
                        "bounds_xy": extras["bounds_xy"][b].numpy().tolist(),
                        "center_axes": extras["center_axes"][b].numpy().tolist(),
                    }
                rec = records[key]
                rec["n_episodes"] += 1
                rec["n_trajectories"] += int(tmask_np[b].sum())
                rec["cont_true"].append(raw_cont[b])
                rec["cont_mask"].append(cont_mask[b])
                if pred_cont_phys is not None:
                    rec["cont_pred"].append(pred_cont_phys[b])
                if raw_cont_phys is not None:
                    rec["cont_raw_pred"].append(raw_cont_phys[b])
                if ident_np is not None:
                    rec["cont_ident"].append(ident_np[b])
                if app_mask_np is not None:
                    rec["cont_in_scope"].append(app_mask_np[b].astype(np.float64))

                # Context kinematics
                for n in range(N):
                    if not tmask_np[b, n]:
                        continue
                    idx = np.where(mask_np[b, n, :obs_steps])[0]
                    if len(idx) < 3:
                        continue
                    p = pos_np[b, n, idx]
                    t = times_np[b, n, idx]
                    dt = np.clip(np.diff(t), 1e-4, None)
                    disp = np.diff(p, axis=0)
                    slen = np.linalg.norm(disp, axis=-1)
                    sp = slen / dt
                    rec["speeds"].append(float(np.mean(sp)))
                    th = np.arctan2(disp[:, 1], disp[:, 0])
                    if len(th) >= 2:
                        dth = np.arctan2(np.sin(th[1:] - th[:-1]), np.cos(th[1:] - th[:-1]))
                        gate = np.clip((np.minimum(slen[1:], slen[:-1]) - 0.25) / 0.35, 0.0, 1.0)
                        rec["abs_omegas"].append(float(np.mean((np.abs(dth) * gate) / dt[1:])))
                        active_m = gate > 0.1
                        if np.any(active_m):
                            rec["persistences"].append(float(np.mean(np.cos(dth[active_m]))))
                        else:
                            rec["persistences"].append(0.0)

                if mode_probs_np is not None:
                    m_ctx = mask_np[b, :, :obs_steps] & tmask_np[b, :, None]
                    if np.any(m_ctx):
                        rec["mode_fractions"].append(mode_probs_np[b][m_ctx].mean(axis=0))

                # Empirical future passage & trapping rates if future frames exist
                fut_mask = mask_np[b : b + 1, :, t_fut_start:]
                if fut_mask.shape[2] >= 5 and np.any(fut_mask):
                    ep_p, ep_t = compute_empirical_delivery_rates(
                        pos_np[b : b + 1, :, t_fut_start:],
                        fut_mask,
                        tmask_np[b : b + 1],
                        geom_type=extras["geom_types"][b],
                        bounds_xy=extras["bounds_xy"][b : b + 1].numpy(),
                        center_axes=extras["center_axes"][b : b + 1].numpy(),
                    )
                    rec["emp_passage"].append(float(ep_p[0]))
                    rec["emp_trapping"].append(float(ep_t[0]))

                if pred_passage_np is not None:
                    rec["pred_passage"].append(float(pred_passage_np[b]))
                    rec["pred_trapping"].append(float(pred_trapping_np[b]))

        rows: List[Dict[str, Any]] = []
        for (_, _), rec in sorted(records.items()):
            c_true = np.stack(rec["cont_true"], axis=0)
            c_mask = np.stack(rec["cont_mask"], axis=0)
            row: Dict[str, Any] = {
                "dataset_name": rec["dataset_name"],
                "condition_name": rec["condition_name"],
                "geom_type": rec["geom_type"],
                "n_episodes": rec["n_episodes"],
                "n_trajectories": rec["n_trajectories"],
                "mean_speed_um_s": float(np.mean(rec["speeds"])) if rec["speeds"] else float("nan"),
                "std_speed_um_s": float(np.std(rec["speeds"])) if rec["speeds"] else float("nan"),
                "mean_abs_omega_rad_s": float(np.mean(rec["abs_omegas"])) if rec["abs_omegas"] else float("nan"),
                "mean_persistence_lag1": float(np.mean(rec["persistences"])) if rec["persistences"] else float("nan"),
                "empirical_passage_rate": float(np.mean(rec["emp_passage"])) if rec["emp_passage"] else float("nan"),
                "empirical_trapping_rate": float(np.mean(rec["emp_trapping"])) if rec["emp_trapping"] else float("nan"),
                "dreamed_passage_rate": float(np.mean(rec["pred_passage"])) if rec["pred_passage"] else float("nan"),
                "dreamed_trapping_rate": float(np.mean(rec["pred_trapping"])) if rec["pred_trapping"] else float("nan"),
            }
            if rec["mode_fractions"]:
                mf = np.mean(np.stack(rec["mode_fractions"], axis=0), axis=0)
                for idx_m, mname in enumerate(MODE_NAMES):
                    row[f"mode_{mname}_frac"] = float(mf[idx_m])
            else:
                for mname in MODE_NAMES:
                    row[f"mode_{mname}_frac"] = float("nan")

            for k, tname in enumerate(CONTINUOUS_TARGET_NAMES):
                mk = c_mask[:, k]
                row[f"true_{tname}"] = float(np.mean(c_true[mk, k])) if np.any(mk) else float("nan")
                if rec["cont_pred"]:
                    cp = np.stack(rec["cont_pred"], axis=0)
                    row[f"pred_{tname}"] = float(np.mean(cp[:, k]))
                if rec["cont_raw_pred"]:
                    crp = np.stack(rec["cont_raw_pred"], axis=0)
                    row[f"raw_pred_{tname}"] = float(np.mean(crp[:, k]))
                if rec["cont_ident"]:
                    ci = np.stack(rec["cont_ident"], axis=0)
                    mean_ik = float(np.mean(ci[:, k]))
                    row[f"ident_{tname}"] = mean_ik
                    if rec["cont_in_scope"]:
                        cs_in = np.stack(rec["cont_in_scope"], axis=0)
                        row[f"in_scope_{tname}"] = bool(float(np.mean(cs_in[:, k])) >= 0.5)
                    else:
                        row[f"in_scope_{tname}"] = bool(mean_ik >= 0.35)
            if rec["cont_ident"]:
                ci_all = np.stack(rec["cont_ident"], axis=0)
                row["identifiability_index"] = float(np.mean(ci_all))
                row["in_scope"] = bool(float(np.mean(ci_all[:, 0])) >= 0.35) if rec["geom_type"] == "none" else bool(float(np.mean(ci_all)) >= 0.35)
            rows.append(row)

        df = pd.DataFrame(rows)
        return df

    @torch.no_grad()
    def run_dreaming_sweeps(
        self,
        model: torch.nn.Module,
        reference_obs: TopDownObservationBatch,
        reference_labels: Sequence[str],
        channel_widths_um: Sequence[float] = (25.0, 50.0, 75.0, 100.0, 150.0, 200.0, 370.0),
        circular_diameters_um: Sequence[float] = (40.0, 60.0, 120.0, 150.0, 200.0, 300.0),
        elliptical_spans_um: Sequence[Tuple[float, float]] = (
            (218.4, 182.28),
            (314.72, 125.72),
            (539.84, 450.24),
            (674.24, 268.80),
        ),
        horizon_steps: int = H_STEPS,
        num_virtual_algae: int = 64,
        obs_steps: int = OBS_STEPS,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Sweep candidate 2D geometries across probed reference regimes (`z_env`, `z_trait`)
        using Module 3 `dream_ensemble()` to build quantitative passage/trapping response curves
        and pre-delivery parameter screening recommendations.
        """
        model.eval()
        obs_dev = reference_obs.blind_copy().slice_time(0, obs_steps).to(self.device)
        _, probe_out, _, _ = model.probe_context(obs_dev, obs_steps=obs_steps)
        z_env_all = probe_out.z_env  # [B_ref, D_env]
        z_trait_all = probe_out.z_trait  # [B_ref, N, D_trait]
        tmask_all = obs_dev.traj_mask  # [B_ref, N]

        B_ref = z_env_all.shape[0]
        if len(reference_labels) != B_ref:
            raise ValueError("reference_labels length must match reference_obs batch size.")

        sweep_rows: List[Dict[str, Any]] = []
        channel_radial_profiles: Dict[str, Dict[str, List[float]]] = {}
        circular_radial_profiles: Dict[str, Dict[str, List[float]]] = {}

        def _record_sweep(
            ref_idx: int,
            geom_family: str,
            geom_label: str,
            dim_major_um: float,
            dim_minor_um: float,
            geom: Geometry2D,
        ) -> Tuple[np.ndarray, np.ndarray]:
            dream_params = inspect.signature(model.world_model.dream_ensemble).parameters
            dream_kwargs: Dict[str, Any] = {
                "z_env": z_env_all[ref_idx : ref_idx + 1],
                "z_trait_samples": z_trait_all[ref_idx : ref_idx + 1],
                "geometry": geom.to(self.device),
                "horizon_steps": horizon_steps,
                "num_virtual_algae": num_virtual_algae,
                "dt": CANONICAL_DT,
                "traj_mask": tmask_all[ref_idx : ref_idx + 1],
                "positions_ctx": obs_dev.positions[ref_idx : ref_idx + 1],
                "mask_ctx": obs_dev.mask[ref_idx : ref_idx + 1],
            }
            if "use_context_priors" in dream_params:
                dream_kwargs["use_context_priors"] = False
            ro = model.world_model.dream_ensemble(**dream_kwargs)
            pos_r = ro.pred_positions[0].detach().cpu().numpy()  # [M, H, 2]
            disp_r = ro.pred_disp_mean[0].detach().cpu().numpy()
            mp_r = F.softmax(ro.pred_mode_logits[0], dim=-1).detach().cpu().numpy()  # [M, H, 4]
            speeds_r = np.linalg.norm(disp_r, axis=-1) / CANONICAL_DT

            p_rate = float(ro.passage_rate[0, 0].item())
            t_rate = float(ro.trapping_rate[0, 0].item())
            mean_modes = mp_r.mean(axis=(0, 1))

            row = {
                "reference_regime": reference_labels[ref_idx],
                "geom_family": geom_family,
                "geom_label": geom_label,
                "major_span_um": float(dim_major_um),
                "minor_span_um": float(dim_minor_um),
                "aspect_ratio": float(dim_major_um / max(dim_minor_um, 1e-3)),
                "passage_rate": p_rate,
                "trapping_rate": t_rate,
                "delivery_utility": p_rate - t_rate,
                "mean_speed_um_s": float(np.mean(speeds_r)),
            }
            for idx_m, mname in enumerate(MODE_NAMES):
                row[f"mode_{mname}_frac"] = float(mean_modes[idx_m])
            sweep_rows.append(row)
            return pos_r, mp_r

        for b in range(B_ref):
            ref_name = reference_labels[b]
            # 1. Straight channel widths (length L = 100 um for 2.0 s transit horizon)
            for W in channel_widths_um:
                L = 100.0
                geom = Geometry2D(
                    geom_type="channel_walls",
                    bounds_xy=torch.tensor([[0.0, 0.0, L, float(W)]], dtype=torch.float32),
                )
                _record_sweep(b, "channel_walls", f"channel_W{int(W)}", L, W, geom)

            # 1b. Steady-state relaxation dreaming (12.0 s = 240 steps, M = 384 virtual algae)
            # in full channel widths 2*W_half in {50, 100, 150, 200} um for folded wall-distance
            # d_wall in [0, W_half] cross-check against Williams & Polin (2022) PDFs_straight.mat
            wp_phys = PhysicalDesignSpec(
                height_um=torch.tensor([float(UNCONFINED_HEIGHT_UM)], dtype=torch.float32, device=self.device),
                flow_shear_s_inv=torch.tensor([0.0], dtype=torch.float32, device=self.device),
                temperature_c=torch.tensor([float(DEFAULT_ROOM_TEMP_C)], dtype=torch.float32, device=self.device),
            )
            src_obs_b = TopDownObservationBatch(
                positions=obs_dev.positions[b : b + 1],
                times=obs_dev.times[b : b + 1],
                mask=obs_dev.mask[b : b + 1],
                traj_mask=tmask_all[b : b + 1],
            )
            for w_half in (25.0, 50.0, 75.0, 100.0):
                full_w = 2.0 * float(w_half)
                geom_ss = Geometry2D(
                    geom_type="channel_walls",
                    bounds_xy=torch.tensor([[0.0, 0.0, 400.0, full_w]], dtype=torch.float32),
                )
                if hasattr(model, "dream_from_design"):
                    ro_ss = model.dream_from_design(
                        target_geometry=geom_ss.to(self.device),
                        phys_spec=wp_phys,
                        source_obs=src_obs_b,
                        horizon_steps=240,
                        num_virtual_algae=384,
                        obs_steps=obs_steps,
                        seed=42 + int(w_half),
                    )
                else:
                    dream_params_ss = inspect.signature(model.world_model.dream_ensemble).parameters
                    dream_kwargs_ss: Dict[str, Any] = {
                        "z_env": z_env_all[b : b + 1],
                        "z_trait_samples": z_trait_all[b : b + 1],
                        "geometry": geom_ss.to(self.device),
                        "horizon_steps": 240,
                        "num_virtual_algae": 384,
                        "dt": CANONICAL_DT,
                        "traj_mask": tmask_all[b : b + 1],
                        "seed": 42 + int(w_half),
                        "positions_ctx": obs_dev.positions[b : b + 1],
                        "mask_ctx": obs_dev.mask[b : b + 1],
                    }
                    if "use_context_priors" in dream_params_ss:
                        dream_kwargs_ss["use_context_priors"] = False
                    ro_ss = model.world_model.dream_ensemble(**dream_kwargs_ss)
                y_ss = np.clip(
                    ro_ss.pred_positions[0, :, 120:, 1].detach().cpu().numpy().reshape(-1),
                    0.0,
                    full_w,
                )
                d_wall = np.minimum(y_ss, full_w - y_ss)
                hist, edges = np.histogram(d_wall, bins=25, range=(0.0, float(w_half)), density=True)
                centers = 0.5 * (edges[:-1] + edges[1:])
                channel_radial_profiles[f"{ref_name}::W{int(w_half)}"] = {
                    "half_width_um": float(w_half),
                    "full_width_um": float(full_w),
                    "y_um": centers.tolist(),
                    "pdf": hist.tolist(),
                }

            # 2. Circular chambers (diameter D)
            for D in circular_diameters_um:
                R = 0.5 * float(D)
                geom = Geometry2D(
                    geom_type="circular_chamber",
                    center_axes=torch.tensor([[0.0, 0.0, R, R]], dtype=torch.float32),
                )
                pos_r, _ = _record_sweep(b, "circular_chamber", f"circle_D{int(D)}", D, D, geom)
                r_pts = np.clip(np.linalg.norm(pos_r, axis=-1).reshape(-1), 0.0, R)
                hist, edges = np.histogram(r_pts, bins=25, range=(0.0, R), density=True)
                centers = 0.5 * (edges[:-1] + edges[1:])
                circular_radial_profiles[f"{ref_name}::D{int(D)}"] = {
                    "r_um": centers.tolist(),
                    "pdf": hist.tolist(),
                }

            # 3. Elliptical chambers
            for maj, min_s in elliptical_spans_um:
                geom = Geometry2D(
                    geom_type="elliptical_chamber",
                    center_axes=torch.tensor(
                        [[0.0, 0.0, 0.5 * maj, 0.5 * min_s]], dtype=torch.float32
                    ),
                )
                _record_sweep(
                    b,
                    "elliptical_chamber",
                    f"ellipse_{int(round(maj))}x{int(round(min_s))}",
                    maj,
                    min_s,
                    geom,
                )

        df_sweep = pd.DataFrame(sweep_rows)
        # Pre-delivery screening guidance per reference regime and geometry family
        screening: Dict[str, Any] = {"best_geometries_by_regime": {}, "profiles": {
            "channel_transverse_pdfs": channel_radial_profiles,
            "circular_radial_pdfs": circular_radial_profiles,
        }}
        for ref_name in reference_labels:
            sub = df_sweep[df_sweep["reference_regime"] == ref_name]
            by_fam: Dict[str, Any] = {}
            for fam, grp in sub.groupby("geom_family"):
                grp_sorted = grp.sort_values(
                    by=["delivery_utility", "passage_rate", "trapping_rate", "minor_span_um"],
                    ascending=[False, False, True, False],
                    kind="mergesort",
                )
                best_row = grp_sorted.iloc[0]
                by_fam[str(fam)] = {
                    "recommended_geom": str(best_row["geom_label"]),
                    "major_span_um": float(best_row["major_span_um"]),
                    "minor_span_um": float(best_row["minor_span_um"]),
                    "predicted_passage_rate": float(best_row["passage_rate"]),
                    "predicted_trapping_rate": float(best_row["trapping_rate"]),
                    "delivery_utility": float(best_row["delivery_utility"]),
                }
            screening["best_geometries_by_regime"][ref_name] = by_fam

        return df_sweep, screening

    def crosscheck_biophysical_references(
        self,
        real_atlas_df: Optional[pd.DataFrame] = None,
        dream_profiles: Optional[Dict[str, Any]] = None,
        dream_sweep_df: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """
        Cross-check `AlgaeProbe-WM` real observations & dreaming predictions against:
        1. `williams_polin_2022` (Zenodo 6866462): empirical channel & circular chamber PDFs.
        2. `drum_prx2026` (DRUM): holographic PTV body speed & sample trajectory.
        """
        report: Dict[str, Any] = {"williams_polin_2022": {}, "drum_prx2026": {}}

        # 1. Williams & Polin (2022) channel and circular chamber PDFs
        wp_base = (
            self.raw_root
            / "extra_chlamy"
            / "zenodo_6866462"
            / "confined_active_passive_supplementary_data_and_codes"
        )
        straight_path = wp_base / "Probability_distribution_functions_SupFig1" / "PDFs_straight.mat"
        circ_path = wp_base / "Probability_distribution_functions_SupFig2" / "PDFs_circular.mat"

        if straight_path.exists():
            m_st = scipy.io.loadmat(straight_path)
            ch_summary: Dict[str, Any] = {}
            for width, key_cel, key_col in (
                (25, "PDFcel025", "PDFcol025"),
                (50, "PDFcel050", "PDFcol050"),
                (75, "PDFcel075", "PDFcol075"),
                (100, "PDFcel100", "PDFcol100"),
            ):
                if key_cel not in m_st:
                    continue
                arr = np.asarray(m_st[key_cel], dtype=np.float64)
                # In Williams & Polin (2022) PDFs_straight.mat, width in {25, 50, 75, 100} um
                # is the channel HALF-width (full channel width 2*W_half in {50, 100, 150, 200} um),
                # and y_pos in [0, W_half] is the folded distance from the nearest wall d_wall.
                y_pos = arr[:, 0]
                pdf_cel = arr[:, 1]
                peak_y = float(y_pos[np.argmax(pdf_cel)])
                wall_layer = (y_pos >= 8.0) & (y_pos <= 18.0)
                core_mask = y_pos > 20.0
                if not np.any(core_mask):
                    core_mask = y_pos > (0.65 * width)
                if not np.any(wall_layer):
                    wall_layer = np.ones_like(y_pos, dtype=bool)
                core_mean = max(float(np.mean(pdf_cel[core_mask])), 1e-12)
                wall_enrichment = float(np.mean(pdf_cel[wall_layer]) / core_mean)
                peak_to_core = float(np.max(pdf_cel[wall_layer]) / core_mean)

                entry: Dict[str, Any] = {
                    "half_width_um": float(width),
                    "full_channel_width_um": float(2 * width),
                    "empirical_peak_dist_from_wall_um": peak_y,
                    "empirical_wall_to_core_ratio": wall_enrichment,
                    "empirical_peak_to_core_ratio": peak_to_core,
                    "empirical_d_wall_um": y_pos.tolist(),
                    "empirical_pdf": pdf_cel.tolist(),
                }
                if key_col in m_st:
                    arr_col = np.asarray(m_st[key_col], dtype=np.float64)
                    col_core_mask = arr_col[:, 0] > 20.0
                    if not np.any(col_core_mask):
                        col_core_mask = arr_col[:, 0] > (0.65 * width)
                    col_wall_mask = (arr_col[:, 0] >= 8.0) & (arr_col[:, 0] <= 18.0)
                    col_core = max(float(np.mean(arr_col[col_core_mask, 1])), 1e-12)
                    entry["passive_colloid_wall_to_core_ratio"] = float(
                        np.mean(arr_col[col_wall_mask, 1]) / col_core
                    )
                    entry["passive_colloid_peak_to_core_ratio"] = float(
                        np.max(arr_col[col_wall_mask, 1]) / col_core
                    )

                # Compare with dreamed channel PDFs if available
                if dream_profiles and "channel_transverse_pdfs" in dream_profiles:
                    matches = {
                        k: v
                        for k, v in dream_profiles["channel_transverse_pdfs"].items()
                        if k.endswith(f"::W{width}")
                    }
                    if matches:
                        best_key = None
                        if dream_sweep_df is not None and not dream_sweep_df.empty:
                            sub_w = dream_sweep_df[
                                (dream_sweep_df["geom_family"] == "channel_walls")
                                & (dream_sweep_df["geom_label"] == f"channel_W{2 * width}")
                                & (dream_sweep_df["trapping_rate"] < 0.5)
                            ]
                            if sub_w.empty:
                                sub_w = dream_sweep_df[
                                    (dream_sweep_df["geom_family"] == "channel_walls")
                                    & (dream_sweep_df["trapping_rate"] < 0.5)
                                ]
                            if not sub_w.empty:
                                barry_sub = sub_w[
                                    sub_w["reference_regime"].str.contains("barry_noflow_CC125", na=False)
                                ]
                                cand_df = barry_sub if not barry_sub.empty else sub_w.sort_values(
                                    by=["delivery_utility", "mean_speed_um_s"],
                                    ascending=[False, False],
                                )
                                for _, crow in cand_df.iterrows():
                                    cand_key = f"{crow['reference_regime']}::W{width}"
                                    if cand_key in matches:
                                        best_key = cand_key
                                        break
                        if best_key is None:
                            for pref in ("barry_noflow_CC125", "mondal_H30", "accl25_acute25", "cammann_F"):
                                for mk in matches:
                                    if pref in mk:
                                        best_key = mk
                                        break
                                if best_key is not None:
                                    break
                        if best_key is None:
                            best_key = next(iter(matches))
                        d_y = np.asarray(matches[best_key]["y_um"], dtype=np.float64)
                        d_pdf = np.asarray(matches[best_key]["pdf"], dtype=np.float64)
                        interp_emp = np.interp(d_y, y_pos, pdf_cel, left=0.0, right=float(pdf_cel[-1]))
                        jsd_val = _jsd_1d(d_pdf, interp_emp)
                        r_val = (
                            float(stats.pearsonr(d_pdf, interp_emp).statistic)
                            if np.std(d_pdf) > 1e-12 and np.std(interp_emp) > 1e-12
                            else 0.0
                        )
                        entry["dream_ref_key"] = best_key
                        entry["dreamed_d_wall_um"] = d_y.tolist()
                        entry["dreamed_pdf"] = d_pdf.tolist()
                        entry["dreamed_peak_dist_from_wall_um"] = float(d_y[np.argmax(d_pdf)])
                        entry["dream_vs_empirical_jsd"] = jsd_val
                        entry["dream_vs_empirical_pearson_r"] = r_val
                ch_summary[f"W{width}um"] = entry
            report["williams_polin_2022"]["straight_channels"] = ch_summary

        if circ_path.exists():
            m_circ = scipy.io.loadmat(circ_path)
            circ_summary: Dict[str, Any] = {}
            for R, key in ((150, "PDF150"), (200, "PDF200"), (250, "PDF250"), (300, "PDF300")):
                if key not in m_circ:
                    continue
                arr = np.asarray(m_circ[key], dtype=np.float64)
                r_um = arr[:, 0]
                pdf_r = arr[:, 1]
                peak_r = float(r_um[np.argmax(pdf_r)])
                circ_summary[f"R{R}um"] = {
                    "empirical_peak_r_um": peak_r,
                    "empirical_mean_pdf": float(np.mean(pdf_r)),
                }
            report["williams_polin_2022"]["circular_chambers"] = circ_summary

        # 2. DRUM PRX 2026 holographic PTV free-swimming speed reference
        drum_zip = self.raw_root / "drum_prx2026" / "All_Data.zip"
        if drum_zip.exists():
            with zipfile.ZipFile(drum_zip) as zf:
                sp_member = "Fig 5 - Dissipation etc (complete)/Inset Data (Fig 5a)/Body speed - Experiments.csv"
                tr_member = "Fig S7 - Phase (complete)/Sample_trajectory.csv"
                if sp_member in zf.namelist():
                    with zf.open(sp_member) as f:
                        df_sp = pd.read_csv(f)
                    u_vals = df_sp["U (um/s)"].to_numpy(dtype=np.float64)
                    p_vals = df_sp["power (fW)"].to_numpy(dtype=np.float64)
                    report["drum_prx2026"]["body_speed_experiments"] = {
                        "n_phase_bins": int(len(df_sp)),
                        "cycle_net_mean_speed_um_s": float(np.mean(u_vals)),
                        "cycle_abs_mean_speed_um_s": float(np.mean(np.abs(u_vals))),
                        "intra_beat_peak_forward_um_s": float(np.max(u_vals)),
                        "intra_beat_peak_backward_um_s": float(np.min(u_vals)),
                        "mean_power_fW": float(np.mean(p_vals)),
                    }
                if tr_member in zf.namelist():
                    with zf.open(tr_member) as f:
                        df_tr = pd.read_csv(f)
                    t_s = df_tr["t (s)"].to_numpy(dtype=np.float64)
                    x_um = df_tr["x (micron)"].to_numpy(dtype=np.float64)
                    net_v = float((x_um[-1] - x_um[0]) / max(t_s[-1] - t_s[0], 1e-6))
                    report["drum_prx2026"]["sample_trajectory"] = {
                        "duration_s": float(t_s[-1] - t_s[0]),
                        "net_forward_speed_um_s": net_v,
                    }

        if real_atlas_df is not None and not real_atlas_df.empty:
            wide_whitelist = {
                "CR_RL_200",
                "PO_RL_200",
                "cammann_F",
                "cammann_I",
                "barry_noflow_CC125",
                "accl25_acute25",
                "accl25_day0",
            }
            wide_sub = real_atlas_df[real_atlas_df["condition_name"].isin(wide_whitelist)]
            if not wide_sub.empty:
                report["drum_prx2026"]["real_20hz_wide_regime_speed_range_um_s"] = [
                    float(wide_sub["mean_speed_um_s"].min()),
                    float(wide_sub["mean_speed_um_s"].max()),
                ]
                report["drum_prx2026"]["physical_sampling_note"] = (
                    "DRUM holographic PTV resolves 500 Hz intra-beat forward/backward oscillation "
                    "(peak ~656 um/s, cycle-net mean ~119 um/s); our canonical 20 Hz spectrally "
                    "equalized (sigma_post=0.04 s, f_c~3.98 Hz) trajectories measure beat-averaged propulsion speeds."
                )

        return report

    @torch.no_grad()
    def evaluate_sdf_mazes(
        self,
        model: torch.nn.Module,
        reference_obs: TopDownObservationBatch,
        reference_labels: Sequence[str],
        horizon_steps: int = 80,
        num_virtual_algae: int = 48,
        obs_steps: int = OBS_STEPS,
        seed: int = 42,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Evaluate SDF microfluidic mazes (`Y-bifurcation`, `U-bend`, `pillar-array`) with and
        without directed taxis guidance (`taxis_field`) using `use_context_priors=False`.
        """
        model.eval()
        obs_dev = reference_obs.blind_copy().slice_time(0, obs_steps).to(self.device)
        _, probe_out, _, _ = model.probe_context(obs_dev, obs_steps=obs_steps)
        z_env_all = probe_out.z_env
        z_trait_all = probe_out.z_trait
        tmask_all = obs_dev.traj_mask

        B_ref = z_env_all.shape[0]
        if len(reference_labels) != B_ref:
            raise ValueError("reference_labels length must match reference_obs batch size.")

        # Select representative motile regimes (up to 4) to keep atlas generation fast and informative
        preferred_subs = ("barry_noflow_cc125", "cr_rl_200", "mondal_h30", "accl25_acute25")
        selected_indices: List[int] = []
        for sub in preferred_subs:
            for idx, lbl in enumerate(reference_labels):
                if idx not in selected_indices and sub in lbl.lower():
                    selected_indices.append(idx)
                    break
        if not selected_indices:
            selected_indices = list(range(min(3, B_ref)))

        maze_specs = [
            ("Y-bifurcation", False, lambda: make_y_bifurcation_geometry(include_taxis=False, device=self.device)),
            (
                "Y-bifurcation",
                True,
                lambda: make_y_bifurcation_geometry(
                    include_taxis=True, taxis_target="top_exit", taxis_mode="optical_raycast", device=self.device
                ),
            ),
            ("U-bend", False, lambda: make_u_bend_maze_geometry(include_taxis=False, device=self.device)),
            (
                "U-bend",
                True,
                lambda: make_u_bend_maze_geometry(
                    include_taxis=True, taxis_mode="optical_switched_waypoints", device=self.device
                ),
            ),
            ("pillar-array", False, lambda: make_pillar_array_geometry(include_taxis=False, device=self.device)),
            (
                "pillar-array",
                True,
                lambda: make_pillar_array_geometry(
                    include_taxis=True, taxis_mode="optical_raycast", device=self.device
                ),
            ),
        ]

        dream_params = inspect.signature(model.world_model.dream_ensemble).parameters
        rows: List[Dict[str, Any]] = []
        details: Dict[str, Any] = {}

        for maze_name, taxis_on, builder_fn in maze_specs:
            geom = builder_fn()
            for r_idx in selected_indices:
                lbl = reference_labels[r_idx]
                dream_kwargs: Dict[str, Any] = {
                    "z_env": z_env_all[r_idx : r_idx + 1],
                    "z_trait_samples": z_trait_all[r_idx : r_idx + 1],
                    "geometry": geom,
                    "horizon_steps": horizon_steps,
                    "num_virtual_algae": num_virtual_algae,
                    "dt": CANONICAL_DT,
                    "traj_mask": tmask_all[r_idx : r_idx + 1],
                    "seed": seed + r_idx,
                }
                if "use_context_priors" in dream_params:
                    dream_kwargs["use_context_priors"] = False
                if "taxis_field" in dream_params:
                    dream_kwargs["taxis_field"] = geom.taxis_field_grid if taxis_on else None

                ro = model.world_model.dream_ensemble(**dream_kwargs)
                pos_eval = ro.sampled_positions if ro.sampled_positions is not None else ro.pred_positions
                m_metrics = compute_maze_delivery_metrics(
                    sampled_positions=pos_eval,
                    geometry=geom,
                    sampled_mode_logits=ro.pred_mode_logits,
                    dt=CANONICAL_DT,
                )
                row: Dict[str, Any] = {
                    "maze_name": maze_name,
                    "taxis_enabled": bool(taxis_on),
                    "reference_regime": lbl,
                    "horizon_steps": int(horizon_steps),
                    "num_virtual_algae": int(num_virtual_algae),
                    "overall_arrival_rate": float(m_metrics["overall_arrival_rate"]),
                    "trapping_rate": float(m_metrics["trapping_rate"]),
                    "wall_penetration_rate": float(m_metrics["wall_penetration_rate"]),
                    "min_sdf_um": float(m_metrics["min_sdf_um"]),
                }
                for ex_k, ex_v in m_metrics["exit_arrival_rates"].items():
                    row[f"exit_arrival_{ex_k}"] = float(ex_v)
                for ex_k, ex_v in m_metrics["branch_split_ratios"].items():
                    row[f"branch_split_{ex_k}"] = float(ex_v)
                rows.append(row)
                details[f"{maze_name}::taxis_{int(taxis_on)}::{lbl}"] = m_metrics

        df_maze = pd.DataFrame(rows)
        return df_maze, {"rows": rows, "details": details}

    @torch.no_grad()
    def validate_taxis_and_rheotaxis(
        self,
        real_atlas_df: Optional[pd.DataFrame] = None,
        dataset: Optional[Any] = None,
        model: Optional[torch.nn.Module] = None,
        obs_steps: int = OBS_STEPS,
    ) -> Dict[str, Any]:
        """
        Validate real-data rheotactic flow alignment (Barry 2015 shear flow vs no-flow)
        and red/blue photoshock light-switching kinetics (Bentley 2022 CR_AL_120_blue vs red).
        """
        report: Dict[str, Any] = {"barry_rheotaxis": {}, "bentley_light_switching": {}}

        # 1. Bentley 2022 red/blue light-switching from real_atlas_df (and dataset if available)
        if real_atlas_df is not None and not real_atlas_df.empty:
            df_b = real_atlas_df[real_atlas_df["dataset_name"].str.contains("bentley", case=False, na=False)]
            blue_row = df_b[df_b["condition_name"] == "CR_AL_120_blue"]
            red_row = df_b[df_b["condition_name"] == "CR_AL_120_red"]
            if red_row.empty:
                red_row = df_b[df_b["condition_name"] == "CR_RL_120"]

            if not blue_row.empty and not red_row.empty:
                b0 = blue_row.iloc[0]
                r0 = red_row.iloc[0]
                omega_blue = float(b0.get("mean_abs_omega_rad_s", float("nan")))
                omega_red = float(r0.get("mean_abs_omega_rad_s", float("nan")))
                tumble_blue = float(b0.get("mode_sharp_turn_tumble_frac", float("nan")))
                tumble_red = float(r0.get("mode_sharp_turn_tumble_frac", float("nan")))
                pers_blue = float(b0.get("mean_persistence_lag1", float("nan")))
                pers_red = float(r0.get("mean_persistence_lag1", float("nan")))
                speed_blue = float(b0.get("mean_speed_um_s", float("nan")))
                speed_red = float(r0.get("mean_speed_um_s", float("nan")))
                report["bentley_light_switching"] = {
                    "blue_condition": str(b0["condition_name"]),
                    "red_condition": str(r0["condition_name"]),
                    "blue_mean_abs_omega_rad_s": omega_blue,
                    "red_mean_abs_omega_rad_s": omega_red,
                    "omega_delta_blue_minus_red": omega_blue - omega_red,
                    "blue_tumble_frac": tumble_blue,
                    "red_tumble_frac": tumble_red,
                    "tumble_delta_blue_minus_red": tumble_blue - tumble_red,
                    "blue_persistence_lag1": pers_blue,
                    "red_persistence_lag1": pers_red,
                    "blue_mean_speed_um_s": speed_blue,
                    "red_mean_speed_um_s": speed_red,
                }

        # 2. Barry 2015 shear-flow rheotaxis & Jeffery shear rotation in the FLOW-SUBTRACTED PROPULSION FRAME
        def _heading_stats_from_ds(cond_name: str, max_eps: int = 48) -> Optional[Dict[str, Any]]:
            if dataset is None or not hasattr(dataset, "meta_episodes"):
                return None
            idxs = [
                i
                for i, m in enumerate(dataset.meta_episodes)
                if m.get("condition_name") == cond_name
            ][:max_eps]
            if not idxs:
                return None
            is_inflow = "inflow" in cond_name.lower()
            all_vx, all_vy, all_ymid, all_sm, all_dt = [], [], [], [], []
            cos_lab_vals = []
            sampled_items: List[Any] = []
            for idx in idxs:
                item = dataset[idx]
                if len(sampled_items) < 8:
                    sampled_items.append(item)
                pos = item["positions"][:, :obs_steps].numpy()
                t = item["times"][:, :obs_steps].numpy()
                m = item["mask"][:, :obs_steps].numpy() & item["traj_mask"].numpy()[:, None]
                sm = m[:, 1:] & m[:, :-1]
                dr = pos[:, 1:] - pos[:, :-1]
                dt_arr = np.clip(t[:, 1:] - t[:, :-1], 1e-4, None)
                slen = np.linalg.norm(dr, axis=-1)
                valid_lab = sm & (slen > 1e-3)
                if np.any(valid_lab):
                    cos_lab_vals.append(dr[..., 0][valid_lab] / slen[valid_lab])
                all_vx.append(dr[..., 0] / dt_arr)
                all_vy.append(dr[..., 1] / dt_arr)
                all_ymid.append(0.5 * (pos[:, 1:, 1] + pos[:, :-1, 1]))
                all_sm.append(sm)
                all_dt.append(dt_arr)
            if not cos_lab_vals:
                return None
            vx_cat = np.stack(all_vx, axis=0)
            vy_cat = np.stack(all_vy, axis=0)
            ymid_cat = np.stack(all_ymid, axis=0)
            sm_cat = np.stack(all_sm, axis=0)
            dt_cat = np.stack(all_dt, axis=0)

            # Deduct 3D Poiseuille carrier velocity u_x(y, alpha_z) = alpha_z * u_bar(y) with no-slip at y = +/- 185 um
            if is_inflow:
                prof_y = np.clip(1.0 - (ymid_cat / 185.0) ** 2, 0.0, 1.0)
                p_valid = prof_y[sm_cat]
                u_midplane = float(np.sum(p_valid * vx_cat[sm_cat]) / max(float(np.sum(p_valid ** 2)), 1e-6))
                u_base = u_midplane * prof_y
                # Estimate per-trajectory vertical layer factor alpha_z in [0.05, 1.50]
                u_safe = np.maximum(u_base, 60.0)
                ratio = np.where(sm_cat & (prof_y > 0.15), vx_cat / u_safe, np.nan)
                with np.errstate(all="ignore"):
                    alpha_tr = np.nanmedian(ratio, axis=-1, keepdims=True)
                alpha_tr = np.clip(np.where(np.isfinite(alpha_tr), alpha_tr, 1.0), 0.05, 1.50)
                u_flow_3d = alpha_tr * u_base
                u_flow_2d = u_base
            else:
                u_flow_3d = np.zeros_like(vx_cat)
                u_flow_2d = np.zeros_like(vx_cat)

            vpx = vx_cat - u_flow_3d
            vp = np.hypot(vpx, vy_cat)
            v_prop_m = sm_cat & (vp > 5.0)
            if not np.any(v_prop_m):
                v_prop_m = sm_cat & (vp > 1e-3)
            cos_prop = vpx[v_prop_m] / np.maximum(vp[v_prop_m], 1e-6)
            sin_prop = vy_cat[v_prop_m] / np.maximum(vp[v_prop_m], 1e-6)
            nematic_cos2 = 2.0 * (cos_prop ** 2) - 1.0

            # No-slip 2D depth-subtracted nematic order (without per-track centering)
            vpx_2d = vx_cat - u_flow_2d
            vp_2d = np.hypot(vpx_2d, vy_cat)
            v2_m = sm_cat & (vp_2d > 5.0)
            nematic_2d = float(np.mean(2.0 * ((vpx_2d[v2_m] / np.maximum(vp_2d[v2_m], 1e-6)) ** 2) - 1.0)) if np.any(v2_m) else 0.0

            # Vorticity-signed Jeffery angular velocity sign(y) * d(theta_prop)/dt
            th_p = np.arctan2(vy_cat, vpx_2d)
            dth_p = np.arctan2(
                np.sin(th_p[:, :, 1:] - th_p[:, :, :-1]),
                np.cos(th_p[:, :, 1:] - th_p[:, :, :-1]),
            )
            om_m = sm_cat[:, :, 1:] & sm_cat[:, :, :-1] & (np.abs(ymid_cat[:, :, 1:]) > 15.0)
            vort_omega = (
                float(np.mean(np.sign(ymid_cat[:, :, 1:][om_m]) * (dth_p[om_m] / dt_cat[:, :, 1:][om_m])))
                if np.any(om_m)
                else 0.0
            )
            # High-shear near-wall zone |y| > 110 um propulsion upstream bias
            near_m = v_prop_m & (np.abs(ymid_cat) > 110.0)
            cos_near = float(np.mean(vpx[near_m] / np.maximum(vp[near_m], 1e-6))) if np.any(near_m) else float(np.mean(cos_prop))

            return {
                "coordinate_frame": "flow_subtracted_propulsion_frame",
                "mean_cos_flow_align": float(np.mean(cos_prop)),
                "mean_cos_propulsion_rheotaxis": float(np.mean(cos_prop)),
                "near_wall_cos_propulsion_rheotaxis": cos_near,
                "mean_cos_lab_washout": float(np.mean(np.concatenate(cos_lab_vals))),
                "nematic_jeffery_cos2": nematic_2d,
                "vorticity_signed_omega_rad_s": vort_omega,
                "mean_abs_cross_stream_sin": float(np.mean(np.abs(sin_prop))),
                "mean_propulsion_speed_um_s": float(np.mean(vp[v_prop_m])),
                "mean_vx_um_s": float(np.mean(vx_cat[sm_cat])),
                "std_vx_um_s": float(np.std(vx_cat[sm_cat])),
                "n_episodes_sampled": len(idxs),
                "_items": sampled_items,
            }

        inflow_emp = _heading_stats_from_ds("barry_inflow_CC125")
        noflow_emp = _heading_stats_from_ds("barry_noflow_CC125")
        if inflow_emp is not None or noflow_emp is not None:
            barry_rep: Dict[str, Any] = {}
            if inflow_emp is not None:
                barry_rep["inflow_empirical"] = {k: v for k, v in inflow_emp.items() if k != "_items"}
            if noflow_emp is not None:
                barry_rep["noflow_empirical"] = {k: v for k, v in noflow_emp.items() if k != "_items"}
            if model is not None and inflow_emp is not None and noflow_emp is not None and hasattr(model, "dream_from_design"):
                from algae_probe.data.datamodule import collate_episodes
                from algae_probe.models.world_model import evaluate_carrier_flow_field_um_s

                model.eval()
                base_bounds = torch.tensor([[0.0, -185.0, 2900.0, 185.0]], device=self.device, dtype=torch.float32)
                items_src = noflow_emp["_items"][:4]
                obs_src, _, extras_src = collate_episodes(items_src, include_geometry_in_obs=False)
                obs_src_dev = obs_src.blind_copy().slice_time(0, obs_steps).to(self.device)
                ps_src_dev = extras_src["phys_spec"].to(self.device)
                B_ep = obs_src_dev.positions.shape[0]
                chan_geom = Geometry2D(
                    geom_type="channel_walls",
                    bounds_xy=base_bounds.expand(B_ep, 4).contiguous(),
                )
                for tag, shear_val in (("inflow_dreamed", 2.5), ("noflow_dreamed", 0.0)):
                    ps_tgt = PhysicalDesignSpec(
                        height_um=torch.full((B_ep,), float(UNCONFINED_HEIGHT_UM), device=self.device),
                        flow_shear_s_inv=torch.full((B_ep,), float(shear_val), device=self.device),
                        temperature_c=torch.full((B_ep,), float(DEFAULT_ROOM_TEMP_C), device=self.device),
                    )
                    gen_z = torch.Generator(device=self.device).manual_seed(42 + 7919)
                    zeta_z = torch.rand((B_ep, 64, 1), device=self.device, generator=gen_z) * 2.0 - 1.0
                    alpha_z_m = (1.5 * (1.0 - zeta_z * zeta_z)).clamp(0.0, 1.5).detach().cpu().numpy()  # [B_ep, M, 1]

                    ro = model.dream_from_design(
                        target_geometry=chan_geom,
                        phys_spec=ps_tgt,
                        source_obs=obs_src_dev,
                        source_phys_spec=ps_src_dev,
                        horizon_steps=40,
                        num_virtual_algae=64,
                        obs_steps=obs_steps,
                        seed=42,
                    )
                    pos_t = ro.pred_positions  # [B_ep, M, H, 2]
                    H_r = pos_t.shape[2]
                    u_vel_flat, _, _, _ = evaluate_carrier_flow_field_um_s(
                        pos_t[:, :, :-1, :].reshape(B_ep, 64 * (H_r - 1), 2),
                        geometry=chan_geom,
                        phys_spec=ps_tgt,
                        dt=CANONICAL_DT,
                    )
                    u_2d = u_vel_flat.view(B_ep, 64, H_r - 1, 2).detach().cpu().numpy()
                    pos_d = pos_t.detach().cpu().numpy()
                    disp_lab = pos_d[:, :, 1:] - pos_d[:, :, :-1]
                    vel_lab = disp_lab / CANONICAL_DT
                    vel_prop = vel_lab - alpha_z_m[:, :, None, :] * u_2d
                    slen_lab = np.linalg.norm(disp_lab, axis=-1)
                    sp_prop = np.linalg.norm(vel_prop, axis=-1)
                    vm_l = slen_lab > 1e-4
                    vm_p = sp_prop > 2.0
                    cos_lab_d = float(np.mean(disp_lab[..., 0][vm_l] / slen_lab[vm_l])) if np.any(vm_l) else 0.0
                    cos_prop_d = float(np.mean(vel_prop[..., 0][vm_p] / sp_prop[vm_p])) if np.any(vm_p) else 0.0
                    ymid_d = 0.5 * (pos_d[:, :, 1:, 1] + pos_d[:, :, :-1, 1])
                    near_d = vm_p & (np.abs(ymid_d) > 110.0)
                    cos_near_d = float(np.mean(vel_prop[..., 0][near_d] / sp_prop[near_d])) if np.any(near_d) else cos_prop_d
                    nematic_d = float(np.mean(2.0 * ((vel_prop[..., 0][vm_p] / sp_prop[vm_p]) ** 2) - 1.0)) if np.any(vm_p) else 0.0
                    th_pd = np.arctan2(vel_prop[..., 1], vel_prop[..., 0])
                    dth_pd = np.arctan2(np.sin(th_pd[:, :, 1:] - th_pd[:, :, :-1]), np.cos(th_pd[:, :, 1:] - th_pd[:, :, :-1]))
                    om_md = np.abs(ymid_d[:, :, 1:]) > 15.0
                    vort_om_d = float(np.mean(np.sign(ymid_d[:, :, 1:][om_md]) * (dth_pd[om_md] / CANONICAL_DT))) if np.any(om_md) else 0.0

                    barry_rep[tag] = {
                        "coordinate_frame": "flow_subtracted_propulsion_frame",
                        "mean_cos_flow_align": cos_prop_d,
                        "mean_cos_propulsion_rheotaxis": cos_prop_d,
                        "near_wall_cos_propulsion_rheotaxis": cos_near_d,
                        "mean_cos_lab_washout": cos_lab_d,
                        "nematic_jeffery_cos2": nematic_d,
                        "vorticity_signed_omega_rad_s": vort_om_d,
                        "mean_vx_um_s": float(np.mean(vel_lab[..., 0])),
                        "std_vx_um_s": float(np.std(vel_lab[..., 0])),
                        "n_episodes_dreamed": int(B_ep),
                    }
            report["barry_rheotaxis"] = barry_rep

        return report

    def build_and_save(
        self,
        dataset: Any,
        model: Optional[torch.nn.Module] = None,
        reference_obs: Optional[TopDownObservationBatch] = None,
        reference_labels: Optional[Sequence[str]] = None,
        batch_size: int = 32,
        obs_steps: int = OBS_STEPS,
    ) -> Dict[str, Any]:
        """Run full behavioral atlas aggregation, dreaming sweeps, SDF maze eval, taxis validation & cross-checks."""
        self.output_dir.mkdir(parents=True, exist_ok=True)

        real_df = self.aggregate_real_datasets(
            dataset=dataset, model=model, batch_size=batch_size, obs_steps=obs_steps
        )
        real_csv = self.output_dir / "real_condition_atlas.csv"
        real_json = self.output_dir / "real_condition_atlas.json"
        real_df.to_csv(real_csv, index=False)
        real_df.to_json(real_json, orient="records", indent=2)

        dream_df = pd.DataFrame()
        screening: Dict[str, Any] = {}
        maze_df = pd.DataFrame()
        maze_report: Dict[str, Any] = {}
        if model is not None and reference_obs is not None and reference_labels is not None:
            dream_df, screening = self.run_dreaming_sweeps(
                model=model,
                reference_obs=reference_obs,
                reference_labels=reference_labels,
                obs_steps=obs_steps,
            )
            dream_df.to_csv(self.output_dir / "dreaming_geometry_sweeps.csv", index=False)
            dream_df.to_json(
                self.output_dir / "dreaming_geometry_sweeps.json", orient="records", indent=2
            )
            with open(self.output_dir / "delivery_screening_guidance.json", "w", encoding="utf-8") as f:
                json.dump(screening, f, indent=2)

            maze_df, maze_report = self.evaluate_sdf_mazes(
                model=model,
                reference_obs=reference_obs,
                reference_labels=reference_labels,
                obs_steps=obs_steps,
            )
            maze_df.to_csv(self.output_dir / "maze_delivery_benchmark.csv", index=False)
            maze_df.to_json(self.output_dir / "maze_delivery_benchmark.json", orient="records", indent=2)

        crosscheck = self.crosscheck_biophysical_references(
            real_atlas_df=real_df,
            dream_profiles=screening.get("profiles"),
            dream_sweep_df=dream_df if not dream_df.empty else None,
        )
        with open(self.output_dir / "biophysical_crosscheck.json", "w", encoding="utf-8") as f:
            json.dump(crosscheck, f, indent=2)

        taxis_rheotaxis = self.validate_taxis_and_rheotaxis(
            real_atlas_df=real_df,
            dataset=dataset,
            model=model,
            obs_steps=obs_steps,
        )
        with open(self.output_dir / "taxis_rheotaxis_validation.json", "w", encoding="utf-8") as f:
            json.dump(taxis_rheotaxis, f, indent=2)

        summary = {
            "real_condition_atlas": real_df.to_dict(orient="records"),
            "dreaming_geometry_sweeps": dream_df.to_dict(orient="records") if not dream_df.empty else [],
            "delivery_screening_guidance": screening,
            "maze_delivery_benchmark": maze_df.to_dict(orient="records") if not maze_df.empty else [],
            "maze_delivery_details": maze_report.get("details", {}),
            "taxis_rheotaxis_validation": taxis_rheotaxis,
            "biophysical_crosscheck": crosscheck,
            "output_dir": str(self.output_dir),
        }
        with open(self.output_dir / "atlas_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        return summary
