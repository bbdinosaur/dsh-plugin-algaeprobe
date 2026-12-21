"""Adapter for Barry et al. (JRSI 2015, Zenodo 5003858) microfluidic shear-flow dataset.

Canonical raw path:
    data/raw/discovered_real/zenodo_5003858_barry_shear/

Strictly uses this single canonical path (never double-reads `extra_chlamy/zenodo_5003858/`).
In the raw `.mat` files (`new_tracks`), `x` is the cross-channel coordinate (~[-185, 185] um
for in-flow) and `y` is the streamwise coordinate (~[0, 2900] um, flow along +y).
To match `contracts.py` (`channel_walls`: walls at `y_min, y_max`, streamwise progress along `+x`),
we apply a +det (90-degree CW) rotation `(x_um, y_um) = (raw_y, -raw_x)`, which preserves
handedness/chirality while aligning streamwise flow along `+x_um` and channel walls at
`y_um = +/- 185.0 um` (`width = 370.0 um`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import scipy.io as sio

DEFAULT_BARRY_ROOT = (
    Path(__file__).resolve().parents[4]
    / "data"
    / "raw"
    / "discovered_real"
    / "zenodo_5003858_barry_shear"
)
BARRY_RAW_FPS: float = 15.0
BARRY_CHANNEL_WIDTH_UM: float = 370.0
BARRY_HALF_WIDTH_UM: float = 0.5 * BARRY_CHANNEL_WIDTH_UM
BARRY_INFLOW_SHEAR_S_INV: float = 2.5
BARRY_STREAMWISE_BOUNDS_UM: tuple[float, float] = (0.0, 2900.0)

BARRY_SPECIES_MAP: Dict[str, str] = {
    "CC125": "Chlamydomonas reinhardtii (CC125)",
    "CCMP1320": "Dunaliella tertiolecta (CCMP1320)",
    "CCMP452": "Heterosigma akashiwo (CCMP452)",
    "amphiCart": "Amphidinium carterae (amphiCart)",
}

BARRY_FLOW_CONDITIONS: Dict[str, Dict[str, Any]] = {
    "trajectoriesNoFlow": {
        "tag": "noflow",
        "flow_shear_s_inv": 0.0,
        "flow_regime": "no_flow",
        "confinement_regime": "unbounded",
        "chamber_major_um": float("nan"),
        "chamber_minor_um": float("nan"),
        "geometry_spec": {
            "geom_type": "none",
            "center_axes": None,
            "bounds_xy": None,
        },
    },
    "trajectoriesInFlow": {
        "tag": "inflow",
        "flow_shear_s_inv": BARRY_INFLOW_SHEAR_S_INV,
        "flow_regime": "poiseuille_flow",
        "confinement_regime": "channel_flow",
        "chamber_major_um": float("nan"),
        "chamber_minor_um": BARRY_CHANNEL_WIDTH_UM,
        "geometry_spec": {
            "geom_type": "channel_walls",
            "center_axes": None,
            "bounds_xy": (
                BARRY_STREAMWISE_BOUNDS_UM[0],
                -BARRY_HALF_WIDTH_UM,
                BARRY_STREAMWISE_BOUNDS_UM[1],
                BARRY_HALF_WIDTH_UM,
            ),
        },
    },
}


def load_trajectories(
    root_dir: Optional[Path | str] = None,
    *,
    species_codes: Sequence[str] = ("CC125", "CCMP1320", "CCMP452", "amphiCart"),
    flow_folders: Sequence[str] = ("trajectoriesNoFlow", "trajectoriesInFlow"),
    min_raw_frames: int = 19,
    max_tracks_per_condition: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Load Barry et al. (JRSI 2015) real microfluidic shear & no-flow trajectories.

    Args:
        root_dir: Path to `zenodo_5003858_barry_shear/` (defaults to canonical discovered_real path).
        species_codes: Species keys in `{"CC125", "CCMP1320", "CCMP452", "amphiCart"}`.
        flow_folders: Subfolders in `{"trajectoriesNoFlow", "trajectoriesInFlow"}`.
        min_raw_frames: Minimum raw frames at 15 fps (`19` frames = `1.20 s` -> `25` canonical
            frames at 20 Hz, preserving fast center-streamline tracks).
        max_tracks_per_condition: Optional cap per `(flow_folder, species_code)` file.
    """
    base = Path(root_dir) if root_dir is not None else DEFAULT_BARRY_ROOT
    if not base.is_dir():
        raise FileNotFoundError(f"Barry canonical directory not found: {base}")

    records: List[Dict[str, Any]] = []
    for folder in flow_folders:
        if folder not in BARRY_FLOW_CONDITIONS:
            raise ValueError(f"Unknown Barry flow folder: {folder!r}")
        cfg = BARRY_FLOW_CONDITIONS[folder]
        folder_dir = base / folder
        if not folder_dir.is_dir():
            raise FileNotFoundError(f"Missing Barry subfolder: {folder_dir}")

        for sp_code in species_codes:
            if sp_code not in BARRY_SPECIES_MAP:
                raise ValueError(f"Unknown Barry species code: {sp_code!r}")
            mat_path = folder_dir / f"{sp_code}.mat"
            if not mat_path.exists():
                raise FileNotFoundError(f"Missing Barry .mat file: {mat_path}")

            mat = sio.loadmat(mat_path, squeeze_me=True, struct_as_record=False)
            if "new_tracks" not in mat:
                raise KeyError(f"Expected 'new_tracks' in {mat_path}")
            tracks_arr = np.atleast_1d(mat["new_tracks"])

            condition_name = f"barry_{cfg['tag']}_{sp_code}"
            species_label = BARRY_SPECIES_MAP[sp_code]
            geom_spec = dict(cfg["geometry_spec"])

            loaded_count = 0
            for idx, tr in enumerate(tracks_arr):
                if max_tracks_per_condition is not None and loaded_count >= max_tracks_per_condition:
                    break
                t_raw = np.asarray(tr.t, dtype=np.float64).ravel()
                raw_x = np.asarray(tr.x, dtype=np.float64).ravel()
                raw_y = np.asarray(tr.y, dtype=np.float64).ravel()
                if len(t_raw) < min_raw_frames or len(raw_x) != len(t_raw) or len(raw_y) != len(t_raw):
                    continue
                if not (np.all(np.isfinite(t_raw)) and np.all(np.isfinite(raw_x)) and np.all(np.isfinite(raw_y))):
                    continue
                if len(t_raw) > 1 and not np.all(np.diff(t_raw) > 0):
                    order = np.argsort(t_raw, kind="mergesort")
                    t_raw = t_raw[order]
                    raw_x = raw_x[order]
                    raw_y = raw_y[order]
                    keep = np.concatenate([[True], np.diff(t_raw) > 1e-9])
                    t_raw = t_raw[keep]
                    raw_x = raw_x[keep]
                    raw_y = raw_y[keep]
                    if len(t_raw) < min_raw_frames:
                        continue

                # Rotate -90 deg (det=+1) so +x_um is streamwise (+raw_y) and y_um is cross-channel (-raw_x)
                x_um = np.ascontiguousarray(raw_y, dtype=np.float64)
                y_um = np.ascontiguousarray(-raw_x, dtype=np.float64)
                times_s = np.ascontiguousarray(t_raw - t_raw[0], dtype=np.float64)

                track_id = f"{condition_name}_tr{idx:05d}"
                records.append(
                    {
                        "track_id": track_id,
                        "group_id": track_id,
                        "dataset_name": "barry_jrsi_2015",
                        "condition_name": condition_name,
                        "species": species_label,
                        "times_s": times_s,
                        "x_um": x_um,
                        "y_um": y_um,
                        "raw_fps": BARRY_RAW_FPS,
                        "state_gt": None,
                        "geometry_spec": dict(geom_spec),
                        "cont_targets": {
                            "confinement_height_um": float("nan"),
                            "chamber_major_um": float(cfg["chamber_major_um"]),
                            "chamber_minor_um": float(cfg["chamber_minor_um"]),
                            "flow_shear_s_inv": float(cfg["flow_shear_s_inv"]),
                            "temperature_c": float("nan"),
                        },
                        "disc_targets": {
                            "confinement_regime": cfg["confinement_regime"],
                            "flow_regime": cfg["flow_regime"],
                            "stimulus_regime": None,
                        },
                    }
                )
                loaded_count += 1

    return records


load_barry_trajectories = load_trajectories
