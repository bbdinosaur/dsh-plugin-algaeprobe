"""AlgaeProbe-WM: In-Context Microalgae Living Probe & Conditional World Model."""

from algae_probe.contracts import (
    CONTINUOUS_TARGET_NAMES,
    DISCRETE_TASKS,
    EnvironmentTargets,
    Geometry2D,
    PerceptionOutput,
    ProbeOutput,
    RolloutOutput,
    TopDownObservationBatch,
    compute_2d_boundary_features,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "CONTINUOUS_TARGET_NAMES",
    "DISCRETE_TASKS",
    "Geometry2D",
    "TopDownObservationBatch",
    "EnvironmentTargets",
    "PerceptionOutput",
    "ProbeOutput",
    "RolloutOutput",
    "compute_2d_boundary_features",
]
