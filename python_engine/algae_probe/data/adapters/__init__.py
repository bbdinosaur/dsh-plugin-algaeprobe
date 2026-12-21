"""Dataset adapters for verified real public microalgae trajectory datasets."""

from __future__ import annotations

from typing import Any, Dict, List

RawTrajectory = Dict[str, Any]

from algae_probe.data.adapters.barry import load_barry_trajectories
from algae_probe.data.adapters.bentley import (
    BENTLEY_EXCLUDED_CONDITIONS,
    load_bentley_trajectories,
)
from algae_probe.data.adapters.cammann import (
    CAMMANN_CHAMBERS,
    load_cammann_trajectories,
)
from algae_probe.data.adapters.external_wetlab import (
    load_bosc_trajectories,
    load_drum_reference,
    load_sciencedb_trajectories,
    load_williams_polin_reference,
)
from algae_probe.data.adapters.kage import load_kage_trajectories
from algae_probe.data.adapters.meier import load_meier_trajectories
from algae_probe.data.adapters.mondal import (
    MONDAL_FILES,
    load_mondal_trajectories,
)

__all__ = [
    "RawTrajectory",
    "BENTLEY_EXCLUDED_CONDITIONS",
    "CAMMANN_CHAMBERS",
    "MONDAL_FILES",
    "load_bentley_trajectories",
    "load_cammann_trajectories",
    "load_mondal_trajectories",
    "load_barry_trajectories",
    "load_meier_trajectories",
    "load_kage_trajectories",
    "load_bosc_trajectories",
    "load_sciencedb_trajectories",
    "load_williams_polin_reference",
    "load_drum_reference",
]
