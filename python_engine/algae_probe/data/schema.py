"""Canonical dataset schema, constants, and record structures for AlgaeProbe-WM."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from algae_probe.contracts import CONTINUOUS_TARGET_NAMES, DISCRETE_TASKS

CANONICAL_DT: float = 0.05  # 20.0 Hz
CANONICAL_FPS: float = 20.0
T_TOTAL: int = 140  # 7.0 s at 20 Hz
OBS_STEPS: int = 100  # 5.0 s observation/context window
H_STEPS: int = 40  # 2.0 s future rollout horizon
N_MAX: int = 16  # max trajectories per FOV episode
T_MIN: int = 25  # minimum window length for training/eval (1.25 s)
T_OBS_MIN: int = 15
H_MIN: int = 10
T_MIN_INFER: int = 5  # short-window external API smoke test floor

MODE_NAMES: Tuple[str, ...] = (
    "straight_run",
    "sharp_turn_tumble",
    "wall_gliding_scattering",
    "obstructed_stall",
)

DATASET_KEYS: Tuple[str, ...] = (
    "bentley_elife_2022",
    "cammann_pnas_2021",
    "mondal_elife_2021",
    "barry_jrsi_2015",
    "meier_thermal_2022",
    "kage_uni_2025",
    "bosc_trackmate_2026",
    "sciencedb_019y6",
)


@dataclass
class TrajectoryRecord:
    """Canonical single-trajectory record at 20 Hz (before or after windowing)."""

    dataset_name: str
    condition_name: str
    track_id: str
    recording_id: str
    cell_id: str
    species: str
    positions: np.ndarray  # float32 [T, 2] in um
    times: np.ndarray  # float32 [T] in seconds
    mask: np.ndarray  # bool [T]
    state_gt: Optional[np.ndarray] = None  # int64 [T], -1 where missing (Bentley STATE: 0/1/2)
    geom_type: str = "none"  # "none" | "channel_walls" | "circular_chamber" | "elliptical_chamber" | "polygon"
    bounds_xy: Optional[np.ndarray] = None  # float32 [4] -> (x_min, y_min, x_max, y_max)
    center_axes: Optional[np.ndarray] = None  # float32 [4] -> (cx, cy, rx, ry)
    cont_targets: Optional[Dict[str, float]] = None  # keys from CONTINUOUS_TARGET_NAMES
    disc_targets: Optional[Dict[str, str]] = None  # keys from DISCRETE_TASKS
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EpisodeRecord:
    """Canonical FOV/condition episode set of up to N_MAX=16 trajectories of length T_TOTAL=140."""

    episode_id: str
    dataset_name: str
    condition_name: str
    recording_id: str
    cell_ids: List[str]
    positions: np.ndarray  # float32 [N_MAX, T_TOTAL, 2]
    times: np.ndarray  # float32 [N_MAX, T_TOTAL]
    mask: np.ndarray  # bool [N_MAX, T_TOTAL]
    traj_mask: np.ndarray  # bool [N_MAX]
    state_gt: np.ndarray  # int64 [N_MAX, T_TOTAL], -1 where missing
    cont_values: np.ndarray  # float32 [5], NaN or 0 where unmeasured
    cont_mask: np.ndarray  # bool [5]
    disc_values: Dict[str, int]  # {task_name: class_idx or -1}
    geom_type: str = "none"
    bounds_xy: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float32))
    center_axes: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float32))

    @staticmethod
    def encode_targets(
        cont_dict: Optional[Dict[str, float]],
        disc_dict: Optional[Dict[str, str]],
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
        cont_values = np.zeros(len(CONTINUOUS_TARGET_NAMES), dtype=np.float32)
        cont_mask = np.zeros(len(CONTINUOUS_TARGET_NAMES), dtype=bool)
        if cont_dict:
            for idx, name in enumerate(CONTINUOUS_TARGET_NAMES):
                if name in cont_dict and cont_dict[name] is not None and np.isfinite(cont_dict[name]):
                    cont_values[idx] = float(cont_dict[name])
                    cont_mask[idx] = True

        disc_values: Dict[str, int] = {}
        for task_name, classes in DISCRETE_TASKS.items():
            label = disc_dict.get(task_name) if disc_dict else None
            if label is not None and label in classes:
                disc_values[task_name] = classes.index(label)
            else:
                disc_values[task_name] = -1
        return cont_values, cont_mask, disc_values
