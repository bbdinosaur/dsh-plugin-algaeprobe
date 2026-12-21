"""Canonical episode dataset, train-only target standardization, and zero-leakage collate."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset

from algae_probe.contracts import (
    CONTINUOUS_TARGET_NAMES,
    DISCRETE_TASKS,
    EnvironmentTargets,
    Geometry2D,
    TopDownObservationBatch,
    build_leak_free_phys_spec,
)
from algae_probe.data.schema import EpisodeRecord, N_MAX, OBS_STEPS, T_TOTAL


def infer_strain_lineage_key(
    dataset_name: str,
    condition_name: str,
    species: Optional[str] = None,
) -> str:
    """
    Group episodes by biological strain / thermal-acclimation lineage so Cross-Episode Pairing
    can pair different physical conditions `(H, T_env, shear, D)` of the exact same strain
    without leaking validation/test data.
    """
    ds = str(dataset_name or "")
    cn = str(condition_name or "")
    sp = str(species or "")

    if "mondal" in ds or cn.startswith("mondal_"):
        return "mondal::CR_WT"
    if "barry" in ds or cn.startswith("barry_"):
        parts = cn.split("_")
        taxa = parts[-1] if len(parts) >= 3 else (sp or "CC125")
        return f"barry::{taxa}"
    if "meier" in ds or cn.startswith("accl"):
        accl = cn.split("_")[0] if "_" in cn else "accl25"
        return f"meier::{accl}"
    if "bentley" in ds or cn.startswith(("CR_", "PO_")):
        prefix = "PO" if cn.startswith("PO_") else "CR"
        return f"bentley::{prefix}_WT"
    if "cammann" in ds or cn.startswith("cammann_"):
        return "cammann::CR_WT"
    if "kage" in ds or "uni1_1" in cn:
        kind = "dememb" if "dememb" in cn else "live"
        return f"kage::uni1_1_{kind}"
    return f"{ds}::{sp or cn}"

GEOM_TYPE_ORDER: Tuple[str, ...] = (
    "none",
    "channel_walls",
    "circular_chamber",
    "elliptical_chamber",
    "polygon",
)


def compute_individual_targets(
    positions: torch.Tensor,
    times: torch.Tensor,
    mask: torch.Tensor,
    traj_mask: torch.Tensor,
    obs_steps: int = OBS_STEPS,
) -> torch.Tensor:
    """
    Compute per-trajectory (mean_speed, mean_signed_omega) strictly on context frames [:obs_steps].

    Args:
        positions: [..., N, T, 2] in um
        times: [..., N, T] in seconds
        mask: [..., N, T] bool
        traj_mask: [..., N] bool

    Returns:
        indiv_targets: FloatTensor[..., N, 2] -> (mean_speed_um_s, mean_signed_omega_rad_s)
    """
    t_end = min(obs_steps, positions.shape[-2])
    if t_end < 2:
        return torch.zeros((*positions.shape[:-2], 2), dtype=torch.float32, device=positions.device)

    pos = positions[..., :t_end, :]
    t = times[..., :t_end]
    m = mask[..., :t_end] & traj_mask.unsqueeze(-1)

    dr = pos[..., 1:, :] - pos[..., :-1, :]
    dt = (t[..., 1:] - t[..., :-1]).clamp(min=1e-4)
    step_valid = m[..., 1:] & m[..., :-1]

    step_len = torch.sqrt((dr * dr).sum(dim=-1) + 1e-12)
    speed = torch.where(step_valid, step_len / dt, torch.zeros_like(step_len))
    n_steps = step_valid.sum(dim=-1).clamp(min=1).to(torch.float32)
    mean_speed = speed.sum(dim=-1) / n_steps
    mean_speed = torch.where(step_valid.any(dim=-1), mean_speed, torch.zeros_like(mean_speed))

    # Signed angular velocity from consecutive moving step headings
    moving = step_valid & (step_len > 1e-4)
    if t_end >= 3:
        cos_h = torch.where(moving, dr[..., 0] / step_len.clamp(min=1e-6), torch.zeros_like(step_len))
        sin_h = torch.where(moving, dr[..., 1] / step_len.clamp(min=1e-6), torch.zeros_like(step_len))
        turn_valid = moving[..., 1:] & moving[..., :-1]
        cross = sin_h[..., 1:] * cos_h[..., :-1] - cos_h[..., 1:] * sin_h[..., :-1]
        dot = cos_h[..., 1:] * cos_h[..., :-1] + sin_h[..., 1:] * sin_h[..., :-1]
        dtheta = torch.atan2(cross, dot)
        omega = torch.where(turn_valid, dtheta / dt[..., 1:], torch.zeros_like(dtheta))
        n_turns = turn_valid.sum(dim=-1).clamp(min=1).to(torch.float32)
        mean_omega = omega.sum(dim=-1) / n_turns
        mean_omega = torch.where(turn_valid.any(dim=-1), mean_omega, torch.zeros_like(mean_omega))
    else:
        mean_omega = torch.zeros_like(mean_speed)

    indiv = torch.stack([mean_speed, mean_omega], dim=-1).to(torch.float32)
    indiv = torch.where(traj_mask.unsqueeze(-1), indiv, torch.zeros_like(indiv))
    return indiv


class CanonicalEpisodeDataset(Dataset):
    """
    Dataset backed by locked `canonical_episodes.npz` + `_meta.json` + `canonical_splits.json`
    (or in-memory EpisodeRecord sequences for fast unit tests).

    Target standardization `(target_mean, target_std)` is fit strictly on `subset == 'train'`
    unless explicitly passed in from a training split.
    """

    def __init__(
        self,
        npz_path: Optional[Union[str, Path]] = None,
        meta_path: Optional[Union[str, Path]] = None,
        splits_path: Optional[Union[str, Path]] = None,
        split_name: str = "cross_video_individual",
        subset: str = "train",
        target_mean: Optional[torch.Tensor] = None,
        target_std: Optional[torch.Tensor] = None,
        obs_steps: int = OBS_STEPS,
        max_trajs: Optional[int] = None,
        filter_datasets: Optional[Sequence[str]] = None,
        _arrays: Optional[Dict[str, np.ndarray]] = None,
        _meta_episodes: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        super().__init__()
        self.obs_steps = int(obs_steps)
        self.max_trajs = max_trajs
        self.split_name = split_name
        self.subset = subset

        if _arrays is not None and _meta_episodes is not None:
            arrays = _arrays
            meta_episodes = _meta_episodes
        else:
            if npz_path is None or meta_path is None:
                raise ValueError("npz_path and meta_path are required when _arrays is not provided.")
            with np.load(Path(npz_path), allow_pickle=False) as data:
                arrays = {k: data[k] for k in data.files}
            with open(Path(meta_path), "r", encoding="utf-8") as f:
                meta = json.load(f)
            meta_episodes = meta["episodes"]

        n_total = int(arrays["positions"].shape[0])
        if len(meta_episodes) != n_total:
            raise ValueError(f"Mismatch between NPZ episodes ({n_total}) and meta ({len(meta_episodes)}).")

        # Resolve split indices
        if splits_path is not None and Path(splits_path).exists():
            with open(Path(splits_path), "r", encoding="utf-8") as f:
                splits = json.load(f)
            if split_name not in splits:
                raise KeyError(f"Split '{split_name}' not found in {splits_path}. Available: {list(splits.keys())}")
            split_entry = splits[split_name]
            if subset not in split_entry:
                raise KeyError(f"Subset '{subset}' not found in split '{split_name}'.")
            raw_sel = split_entry[subset]
            id_to_idx = {ep["episode_id"]: i for i, ep in enumerate(meta_episodes)}
            indices: List[int] = []
            for item in raw_sel:
                if isinstance(item, int):
                    indices.append(item)
                elif isinstance(item, str):
                    if item in id_to_idx:
                        indices.append(id_to_idx[item])
                else:
                    raise TypeError(f"Unsupported split selector entry: {item!r}")
        else:
            indices = list(range(n_total))

        if filter_datasets is not None:
            allowed = set(filter_datasets)
            indices = [i for i in indices if meta_episodes[i]["dataset_name"] in allowed]

        self.indices = np.asarray(indices, dtype=np.int64)
        self.meta_episodes = [meta_episodes[i] for i in self.indices]

        self.positions = arrays["positions"][self.indices].astype(np.float32)
        self.times = arrays["times"][self.indices].astype(np.float32)
        self.mask = arrays["mask"][self.indices].astype(bool)
        self.traj_mask = arrays["traj_mask"][self.indices].astype(bool)
        self.state_gt = (
            arrays["state_gt"][self.indices].astype(np.int64)
            if "state_gt" in arrays
            else np.full(self.mask.shape, -1, dtype=np.int64)
        )
        self.raw_cont_targets = arrays["cont_targets"][self.indices].astype(np.float32)
        self.cont_mask = arrays["cont_mask"][self.indices].astype(bool)

        self.disc_targets: Dict[str, np.ndarray] = {}
        for task_name in DISCRETE_TASKS:
            key = f"disc_{task_name}"
            if key in arrays:
                self.disc_targets[task_name] = arrays[key][self.indices].astype(np.int64)
            else:
                self.disc_targets[task_name] = np.full(len(self.indices), -1, dtype=np.int64)

        self.geom_type_id = (
            arrays["geom_type_id"][self.indices].astype(np.int64)
            if "geom_type_id" in arrays
            else np.zeros(len(self.indices), dtype=np.int64)
        )
        self.geom_bounds_xy = (
            arrays["geom_bounds_xy"][self.indices].astype(np.float32)
            if "geom_bounds_xy" in arrays
            else np.zeros((len(self.indices), 4), dtype=np.float32)
        )
        self.geom_center_axes = (
            arrays["geom_center_axes"][self.indices].astype(np.float32)
            if "geom_center_axes" in arrays
            else np.zeros((len(self.indices), 4), dtype=np.float32)
        )

        # Open straight channels (geom_type_id == 1: 'channel_walls') are unbounded streamwise:
        # only lateral width D_min = W is bounded/measured; D_maj (col 1) is strictly unmeasured.
        open_chan_mask = self.geom_type_id == GEOM_TYPE_ORDER.index("channel_walls")
        if np.any(open_chan_mask) and self.cont_mask.shape[1] > 1:
            self.cont_mask[open_chan_mask, 1] = False
            self.raw_cont_targets[open_chan_mask, 1] = 0.0

        # Target standardization strictly fit on train split only
        if target_mean is not None and target_std is not None:
            self.target_mean = target_mean.detach().clone().to(torch.float32)
            self.target_std = target_std.detach().clone().to(torch.float32).clamp(min=1e-6)
        else:
            if subset != "train":
                raise ValueError(
                    f"target_mean and target_std must be supplied from the train split when loading subset='{subset}'."
                )
            self.target_mean, self.target_std = self._fit_target_scaler(
                self.raw_cont_targets, self.cont_mask
            )

        # Precompute strain/lineage grouping strictly within this split subset for Cross-Episode Pairing
        self.strain_keys: List[str] = [
            infer_strain_lineage_key(
                m.get("dataset_name", ""),
                m.get("condition_name", ""),
                m.get("species"),
            )
            for m in self.meta_episodes
        ]
        self.recording_ids: List[str] = [
            str(m.get("recording_id") or m.get("episode_id") or f"ep_{i}")
            for i, m in enumerate(self.meta_episodes)
        ]
        self.strain_to_indices: Dict[str, List[int]] = {}
        self.strain_diff_cond_partners: List[List[int]] = []
        self.strain_any_partners: List[List[int]] = []
        for local_i, sk in enumerate(self.strain_keys):
            self.strain_to_indices.setdefault(sk, []).append(local_i)
        for local_i, sk in enumerate(self.strain_keys):
            c_i = self.meta_episodes[local_i].get("condition_name", "")
            peers = [j for j in self.strain_to_indices.get(sk, []) if j != local_i]
            diff_c = [j for j in peers if self.meta_episodes[j].get("condition_name", "") != c_i]
            self.strain_any_partners.append(peers)
            self.strain_diff_cond_partners.append(diff_c)

        # Precompute same-lineage benign room-temperature reference partners (20-25 C / day0 / noflow / H30)
        # strictly within this dataset split for Reference-Anchored Thermal Probing.
        self.strain_benign_ref_partners: List[List[int]] = []
        for local_i, sk in enumerate(self.strain_keys):
            benign_peers: List[int] = []
            for j in self.strain_to_indices.get(sk, []):
                if j == local_i:
                    continue
                cn_j = str(self.meta_episodes[j].get("condition_name", ""))
                is_room_ref = (
                    ("acute25" in cn_j)
                    or ("day0" in cn_j)
                    or ("H30" in cn_j)
                    or ("noflow" in cn_j)
                    or cn_j.startswith(("CR_RL_", "PO_RL_", "cammann_"))
                )
                if is_room_ref:
                    benign_peers.append(j)
            self.strain_benign_ref_partners.append(benign_peers)

        # Precompute static per-episode individual targets when max_trajs is None to avoid 60k+ CPU recomputations
        self._cached_indiv_len = len(self.positions)
        self._cached_indiv = (
            compute_individual_targets(
                torch.from_numpy(self.positions),
                torch.from_numpy(self.times),
                torch.from_numpy(self.mask),
                torch.from_numpy(self.traj_mask),
                obs_steps=self.obs_steps,
            )
            if self.max_trajs is None and len(self.positions) > 0
            else None
        )

    @staticmethod
    def _fit_target_scaler(
        cont_targets: np.ndarray, cont_mask: np.ndarray
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        K = len(CONTINUOUS_TARGET_NAMES)
        means = np.zeros(K, dtype=np.float32)
        stds = np.ones(K, dtype=np.float32)
        for k in range(K):
            valid = cont_mask[:, k] & np.isfinite(cont_targets[:, k])
            if valid.sum() >= 1:
                vals = cont_targets[valid, k]
                means[k] = float(np.mean(vals))
                if valid.sum() >= 2:
                    s = float(np.std(vals))
                    stds[k] = s if s > 1e-6 else 1.0
        return torch.from_numpy(means), torch.from_numpy(stds)

    @classmethod
    def from_records(
        cls,
        records: Sequence[EpisodeRecord],
        subset: str = "train",
        target_mean: Optional[torch.Tensor] = None,
        target_std: Optional[torch.Tensor] = None,
        obs_steps: int = OBS_STEPS,
        max_trajs: Optional[int] = None,
    ) -> "CanonicalEpisodeDataset":
        E = len(records)
        if E == 0:
            raise ValueError("Cannot build CanonicalEpisodeDataset from empty records.")
        n_max = records[0].positions.shape[0]
        t_tot = records[0].positions.shape[1]
        arrays: Dict[str, np.ndarray] = {
            "positions": np.zeros((E, n_max, t_tot, 2), dtype=np.float32),
            "times": np.zeros((E, n_max, t_tot), dtype=np.float32),
            "mask": np.zeros((E, n_max, t_tot), dtype=bool),
            "traj_mask": np.zeros((E, n_max), dtype=bool),
            "state_gt": np.full((E, n_max, t_tot), -1, dtype=np.int64),
            "cont_targets": np.zeros((E, len(CONTINUOUS_TARGET_NAMES)), dtype=np.float32),
            "cont_mask": np.zeros((E, len(CONTINUOUS_TARGET_NAMES)), dtype=bool),
            "geom_type_id": np.zeros(E, dtype=np.int64),
            "geom_bounds_xy": np.zeros((E, 4), dtype=np.float32),
            "geom_center_axes": np.zeros((E, 4), dtype=np.float32),
        }
        for task in DISCRETE_TASKS:
            arrays[f"disc_{task}"] = np.full(E, -1, dtype=np.int64)

        meta_episodes: List[Dict[str, Any]] = []
        for i, rec in enumerate(records):
            arrays["positions"][i] = rec.positions
            arrays["times"][i] = rec.times
            arrays["mask"][i] = rec.mask
            arrays["traj_mask"][i] = rec.traj_mask
            arrays["state_gt"][i] = rec.state_gt
            arrays["cont_targets"][i] = rec.cont_values
            arrays["cont_mask"][i] = rec.cont_mask
            for task in DISCRETE_TASKS:
                arrays[f"disc_{task}"][i] = rec.disc_values.get(task, -1)
            gtype = rec.geom_type if rec.geom_type in GEOM_TYPE_ORDER else "none"
            arrays["geom_type_id"][i] = GEOM_TYPE_ORDER.index(gtype)
            arrays["geom_bounds_xy"][i] = rec.bounds_xy
            arrays["geom_center_axes"][i] = rec.center_axes
            meta_episodes.append(
                {
                    "episode_idx": i,
                    "episode_id": rec.episode_id,
                    "dataset_name": rec.dataset_name,
                    "condition_name": rec.condition_name,
                    "recording_id": rec.recording_id,
                    "cell_ids": rec.cell_ids,
                    "geom_type": gtype,
                }
            )
        return cls(
            split_name="in_memory",
            subset=subset,
            target_mean=target_mean,
            target_std=target_std,
            obs_steps=obs_steps,
            max_trajs=max_trajs,
            _arrays=arrays,
            _meta_episodes=meta_episodes,
        )

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        pos = torch.from_numpy(self.positions[idx])  # [N, T, 2]
        times = torch.from_numpy(self.times[idx])  # [N, T]
        mask = torch.from_numpy(self.mask[idx])  # [N, T]
        traj_mask = torch.from_numpy(self.traj_mask[idx]).clone()  # [N]
        state_gt = torch.from_numpy(self.state_gt[idx])  # [N, T]

        if self.max_trajs is not None and self.max_trajs < traj_mask.shape[0]:
            # Context scaling ablation A6: keep first `max_trajs` valid trajectories
            valid_idxs = torch.nonzero(traj_mask, as_tuple=False).squeeze(-1)
            keep_mask = torch.zeros_like(traj_mask)
            if len(valid_idxs) > 0:
                keep_mask[valid_idxs[: self.max_trajs]] = True
            traj_mask = keep_mask

        if (
            self._cached_indiv is not None
            and self.max_trajs is None
            and len(self.positions) == self._cached_indiv_len
        ):
            indiv = self._cached_indiv[idx]
        else:
            indiv = compute_individual_targets(
                pos, times, mask, traj_mask, obs_steps=self.obs_steps
            )

        raw_cont = torch.from_numpy(self.raw_cont_targets[idx])
        c_mask = torch.from_numpy(self.cont_mask[idx])
        std_cont = torch.where(
            c_mask,
            (raw_cont - self.target_mean) / self.target_std,
            torch.zeros_like(raw_cont),
        )

        meta = self.meta_episodes[idx]
        g_idx = int(self.geom_type_id[idx])
        geom_type = GEOM_TYPE_ORDER[g_idx] if 0 <= g_idx < len(GEOM_TYPE_ORDER) else "none"

        return {
            "positions": pos,
            "times": times,
            "mask": mask,
            "traj_mask": traj_mask,
            "state_gt": state_gt,
            "indiv_targets": indiv,
            "cont_targets": std_cont,
            "raw_cont_targets": raw_cont,
            "cont_mask": c_mask,
            "disc_targets": {t: int(self.disc_targets[t][idx]) for t in DISCRETE_TASKS},
            "dataset_name": meta["dataset_name"],
            "condition_name": meta["condition_name"],
            "episode_id": meta["episode_id"],
            "recording_id": self.recording_ids[idx],
            "strain_key": self.strain_keys[idx],
            "local_dataset_idx": int(idx),
            "geom_type": geom_type,
            "bounds_xy": torch.from_numpy(self.geom_bounds_xy[idx]),
            "center_axes": torch.from_numpy(self.geom_center_axes[idx]),
            "target_mean": self.target_mean,
            "target_std": self.target_std,
        }


def collate_episodes(
    batch: List[Dict[str, Any]],
    include_geometry_in_obs: bool = False,
) -> Tuple[TopDownObservationBatch, EnvironmentTargets, Dict[str, Any]]:
    """
    Collate episode items into `(TopDownObservationBatch, EnvironmentTargets, extras_dict)`.

    Zero-leakage invariant:
      - `TopDownObservationBatch` NEVER holds target labels, dataset names, or condition names.
      - By default (`include_geometry_in_obs=False`), `obs` has `geometry=None`, `boundary_dist=None`,
        `wall_normal=None`. Module 3 geometry is supplied via `extras_dict["geometry"]` and
        `extras_dict["per_sample_geometry"]`.
    """
    positions = torch.stack([b["positions"] for b in batch], dim=0)
    times = torch.stack([b["times"] for b in batch], dim=0)
    mask = torch.stack([b["mask"] for b in batch], dim=0)
    traj_mask = torch.stack([b["traj_mask"] for b in batch], dim=0)

    bounds_xy = torch.stack([b["bounds_xy"] for b in batch], dim=0)
    center_axes = torch.stack([b["center_axes"] for b in batch], dim=0)
    geom_types = [b["geom_type"] for b in batch]
    unique_gtypes = set(geom_types)

    per_sample_geometry: List[Geometry2D] = []
    for i, gt in enumerate(geom_types):
        per_sample_geometry.append(
            Geometry2D(
                geom_type=gt,
                bounds_xy=bounds_xy[i : i + 1] if gt == "channel_walls" else None,
                center_axes=center_axes[i : i + 1]
                if gt in ("circular_chamber", "elliptical_chamber")
                else None,
            )
        )

    if len(unique_gtypes) == 1:
        gt0 = geom_types[0]
        batch_geom: Optional[Geometry2D] = Geometry2D(
            geom_type=gt0,
            bounds_xy=bounds_xy if gt0 == "channel_walls" else None,
            center_axes=center_axes if gt0 in ("circular_chamber", "elliptical_chamber") else None,
        )
    elif unique_gtypes.issubset({"circular_chamber", "elliptical_chamber"}):
        batch_geom = Geometry2D(
            geom_type="elliptical_chamber",
            bounds_xy=None,
            center_axes=center_axes,
        )
    elif include_geometry_in_obs and unique_gtypes.issubset(
        {"none", "channel_walls", "circular_chamber", "elliptical_chamber"}
    ):
        _gt_map = {"none": 0, "channel_walls": 1, "circular_chamber": 2, "elliptical_chamber": 3}
        gid_t = torch.tensor([_gt_map[g] for g in geom_types], dtype=torch.long)
        batch_geom = Geometry2D(
            geom_type="mixed_analytical",
            bounds_xy=bounds_xy,
            center_axes=center_axes,
            geom_type_ids=gid_t,
        )
    else:
        batch_geom = None

    obs = TopDownObservationBatch(
        positions=positions,
        times=times,
        mask=mask,
        traj_mask=traj_mask,
        boundary_dist=None,
        wall_normal=None,
        geometry=batch_geom if include_geometry_in_obs else None,
    )
    obs.validate()

    targets = EnvironmentTargets(
        cont_targets=torch.stack([b["cont_targets"] for b in batch], dim=0),
        cont_mask=torch.stack([b["cont_mask"] for b in batch], dim=0),
        disc_targets={
            task: torch.tensor([b["disc_targets"][task] for b in batch], dtype=torch.long)
            for task in DISCRETE_TASKS
        },
        dataset_names=[b["dataset_name"] for b in batch],
        condition_names=[b["condition_name"] for b in batch],
    )

    raw_cont_stack = torch.stack([b["raw_cont_targets"] for b in batch], dim=0)
    phys_spec = build_leak_free_phys_spec(
        raw_cont_targets=raw_cont_stack,
        cont_mask=targets.cont_mask,
        disc_targets=targets.disc_targets,
        geometry=batch_geom,
    )

    extras: Dict[str, Any] = {
        "state_gt": torch.stack([b["state_gt"] for b in batch], dim=0),
        "indiv_targets": torch.stack([b["indiv_targets"] for b in batch], dim=0),
        "raw_cont_targets": raw_cont_stack,
        "phys_spec": phys_spec,
        "geometry": batch_geom,
        "per_sample_geometry": per_sample_geometry,
        "geom_types": geom_types,
        "bounds_xy": bounds_xy,
        "center_axes": center_axes,
        "episode_ids": [b["episode_id"] for b in batch],
        "recording_ids": [b.get("recording_id", b["episode_id"]) for b in batch],
        "strain_keys": [b.get("strain_key", "") for b in batch],
        "local_dataset_indices": [int(b.get("local_dataset_idx", -1)) for b in batch],
        "target_mean": batch[0]["target_mean"],
        "target_std": batch[0]["target_std"],
    }
    return obs, targets, extras
