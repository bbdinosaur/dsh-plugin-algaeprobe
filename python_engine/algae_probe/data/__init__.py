"""Data schema, anti-aliased resampling, kinematic feature extraction, and dataset loading."""

from algae_probe.data.kinematics import compute_kinematic_features
from algae_probe.data.resampling import (
    apply_gaussian_antialias,
    resample_state_majority_vote,
    resample_trajectory,
    slice_trajectory_windows,
)
from algae_probe.data.schema import (
    CANONICAL_DT,
    CANONICAL_FPS,
    H_MIN,
    H_STEPS,
    MODE_NAMES,
    N_MAX,
    OBS_STEPS,
    T_MIN,
    T_MIN_INFER,
    T_OBS_MIN,
    T_TOTAL,
    EpisodeRecord,
    TrajectoryRecord,
)

__all__ = [
    "CANONICAL_DT",
    "CANONICAL_FPS",
    "T_TOTAL",
    "OBS_STEPS",
    "H_STEPS",
    "N_MAX",
    "T_MIN",
    "T_OBS_MIN",
    "H_MIN",
    "T_MIN_INFER",
    "MODE_NAMES",
    "TrajectoryRecord",
    "EpisodeRecord",
    "apply_gaussian_antialias",
    "resample_trajectory",
    "resample_state_majority_vote",
    "slice_trajectory_windows",
    "compute_kinematic_features",
]
