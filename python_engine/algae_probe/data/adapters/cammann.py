"""Adapter for Cammann et al. (PNAS 2021, Zenodo 5497768) elliptical chamber dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

DEFAULT_CAMMANN_ROOT = (
    Path(__file__).resolve().parents[4]
    / "data"
    / "raw"
    / "discovered_real"
    / "zenodo_5497768_cammann_pnas2021"
)
CAMMANN_RAW_FPS = 24.0
CAMMANN_SPECIES = "Chlamydomonas reinhardtii"
CAMMANN_CHAMBERS: Dict[str, Dict[str, float]] = {
    "A": {"rx": 109.20, "ry": 91.14, "major": 218.40, "minor": 182.28},
    "E": {"rx": 157.36, "ry": 62.86, "major": 314.72, "minor": 125.72},
    "F": {"rx": 269.92, "ry": 225.12, "major": 539.84, "minor": 450.24},
    "I": {"rx": 337.12, "ry": 134.40, "major": 674.24, "minor": 268.80},
}


def _read_chamber_axes(cond_dir: Path, cond: str) -> tuple[float, float]:
    info_path = cond_dir / "info.txt"
    defaults = CAMMANN_CHAMBERS[cond]
    rx, ry = defaults["rx"], defaults["ry"]
    if info_path.exists():
        parsed: Dict[str, float] = {}
        for line in info_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) >= 2:
                try:
                    parsed[parts[0]] = float(parts[1])
                except ValueError:
                    continue
        if "Major-HALF-axis" in parsed and "Minor-HALF-axis" in parsed:
            rx = parsed["Major-HALF-axis"]
            ry = parsed["Minor-HALF-axis"]
    return float(rx), float(ry)


def load_trajectories(
    root_dir: Optional[Path | str] = None,
    *,
    chambers: Sequence[str] = ("A", "E", "F", "I"),
    max_tracks_per_chamber: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Load real Cammann et al. (PNAS 2021) elliptical chamber trajectories.

    Only reads `exp_trajectories/{A,E,F,I}/aligned-*.txt`, strictly excluding
    any filename containing `mirror` (case-insensitive) and ignoring `simulation/`.
    """
    base = Path(root_dir) if root_dir is not None else DEFAULT_CAMMANN_ROOT
    exp_dir = base / "exp_trajectories" if (base / "exp_trajectories").is_dir() else base
    if not exp_dir.is_dir():
        raise FileNotFoundError(f"Cammann exp_trajectories directory not found under {base}")

    records: List[Dict[str, Any]] = []
    for cond in chambers:
        if cond not in CAMMANN_CHAMBERS:
            raise ValueError(f"Unknown Cammann chamber key: {cond!r}")
        cond_dir = exp_dir / cond
        if not cond_dir.is_dir():
            raise FileNotFoundError(f"Missing Cammann chamber directory: {cond_dir}")

        rx, ry = _read_chamber_axes(cond_dir, cond)
        major_um = 2.0 * rx
        minor_um = 2.0 * ry
        geom_spec = {
            "geom_type": "elliptical_chamber",
            "center_axes": (0.0, 0.0, rx, ry),
            "bounds_xy": (-rx, -ry, rx, ry),
        }

        traj_files = sorted(
            p
            for p in cond_dir.iterdir()
            if p.is_file()
            and p.name.startswith("aligned-")
            and p.suffix == ".txt"
            and "mirror" not in p.name.lower()
        )
        if max_tracks_per_chamber is not None:
            traj_files = traj_files[:max_tracks_per_chamber]

        for p in traj_files:
            arr = np.loadtxt(p, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            if arr.shape[1] < 2 or arr.shape[0] < 2:
                continue
            x_um = np.ascontiguousarray(arr[:, 0], dtype=np.float64)
            y_um = np.ascontiguousarray(arr[:, 1], dtype=np.float64)
            if not (np.all(np.isfinite(x_um)) and np.all(np.isfinite(y_um))):
                raise ValueError(f"Non-finite coordinates in {p}")
            times_s = np.arange(len(x_um), dtype=np.float64) / CAMMANN_RAW_FPS
            track_id = f"cammann_{cond}_{p.stem}"

            records.append(
                {
                    "track_id": track_id,
                    "group_id": track_id,
                    "dataset_name": "cammann_pnas_2021",
                    "condition_name": f"cammann_{cond}",
                    "species": CAMMANN_SPECIES,
                    "times_s": times_s,
                    "x_um": x_um,
                    "y_um": y_um,
                    "raw_fps": CAMMANN_RAW_FPS,
                    "state_gt": None,
                    "geometry_spec": dict(geom_spec),
                    "cont_targets": {
                        "confinement_height_um": float("nan"),
                        "chamber_major_um": float(major_um),
                        "chamber_minor_um": float(minor_um),
                        "flow_shear_s_inv": 0.0,
                        "temperature_c": float("nan"),
                    },
                    "disc_targets": {
                        "confinement_regime": "elliptical",
                        "flow_regime": "no_flow",
                        "stimulus_regime": None,
                    },
                }
            )

    return records


load_cammann_trajectories = load_trajectories
