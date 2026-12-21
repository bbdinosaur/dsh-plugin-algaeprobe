"""Evaluation metrics and behavioral atlas builder for AlgaeProbe-WM."""

try:
    from algae_probe.evaluation.atlas import BehavioralAtlasBuilder
except ImportError:  # Optional offline paper-atlas dependency (pandas)
    BehavioralAtlasBuilder = None  # type: ignore[assignment]

from algae_probe.evaluation.metrics import (
    compute_continuous_probe_metrics,
    compute_discrete_probe_metrics,
    compute_disentanglement_metrics,
    compute_ece,
    compute_empirical_delivery_rates,
    compute_maze_delivery_metrics,
    compute_perception_state_metrics,
    compute_rollout_metrics,
)

__all__ = [
    "BehavioralAtlasBuilder",
    "compute_ece",
    "compute_continuous_probe_metrics",
    "compute_discrete_probe_metrics",
    "compute_perception_state_metrics",
    "compute_disentanglement_metrics",
    "compute_empirical_delivery_rates",
    "compute_maze_delivery_metrics",
    "compute_rollout_metrics",
]
