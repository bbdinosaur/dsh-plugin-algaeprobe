"""Adapter for Kage et al. (microPublication Biology 2025, Zenodo 15098911) uni1-1 dataset.

Reads DeepLabCut scaled CSV trajectories (200.0 fps, um & s) from:
- `230530_csv_live_scaled/230530_csv_live_scaled/*.csv` (`live_uni1_1`, 46 cells)
- `230530_csv_de_scaled/230530_csv_de_scaled/*.csv` (`demembranated_uni1_1`, 56 cells)

Body centroid computation:
- Uses `(base + posterior) / 2` on frames where both `base_likelihood` and `posterior_likelihood`
  meet `min_likelihood` (default `0.5`, satisfied by >98.3% of frames across both conditions).
- Frames where one or both keypoints fall below `min_likelihood` are smoothly interpolated
  from surrounding high-likelihood body-centroid frames (or, if an entire file lacks dual-keypoint
  support, falls back to the highest-likelihood keypoint among `base`, `posterior`, `tip`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

DEFAULT_KAGE_ROOT = Path(__file__).resolve().parents[4] / "data" / "raw" / "zenodo_15098911"
KAGE_RAW_FPS: float = 200.0
KAGE_SPECIES: str = "Chlamydomonas reinhardtii (uni1-1)"

KAGE_CONDITIONS: Dict[str, Dict[str, str]] = {
    "live_uni1_1": {
        "subdir": "230530_csv_live_scaled",
        "stimulus_regime": "live_uni",
    },
    "demembranated_uni1_1": {
        "subdir": "230530_csv_de_scaled",
        "stimulus_regime": "demembranated",
    },
}


def _find_csv_dir(base: Path, subdir_name: str) -> Path:
    nested = base / subdir_name / subdir_name
    if nested.is_dir():
        return nested
    direct = base / subdir_name
    if direct.is_dir():
        return direct
    raise FileNotFoundError(f"Missing Kage directory '{subdir_name}' under {base}")


def _extract_body_centroid(df: pd.DataFrame, min_likelihood: float) -> tuple[np.ndarray, np.ndarray]:
    bx = df["base_x"].to_numpy(dtype=np.float64)
    by = df["base_y"].to_numpy(dtype=np.float64)
    bl = df["base_likelihood"].to_numpy(dtype=np.float64)

    px = df["posterior_x"].to_numpy(dtype=np.float64)
    py = df["posterior_y"].to_numpy(dtype=np.float64)
    pl = df["posterior_likelihood"].to_numpy(dtype=np.float64)

    tx = df["tip_x"].to_numpy(dtype=np.float64)
    ty = df["tip_y"].to_numpy(dtype=np.float64)
    tl = df["tip_likelihood"].to_numpy(dtype=np.float64)

    good_bp = (
        (bl >= min_likelihood)
        & (pl >= min_likelihood)
        & np.isfinite(bx)
        & np.isfinite(by)
        & np.isfinite(px)
        & np.isfinite(py)
    )
    n = len(df)
    idx = np.arange(n, dtype=np.float64)

    if good_bp.sum() >= 2:
        cx_good = 0.5 * (bx[good_bp] + px[good_bp])
        cy_good = 0.5 * (by[good_bp] + py[good_bp])
        cx = np.interp(idx, idx[good_bp], cx_good)
        cy = np.interp(idx, idx[good_bp], cy_good)
        return np.ascontiguousarray(cx, dtype=np.float64), np.ascontiguousarray(cy, dtype=np.float64)

    # Fallback: pick whichever keypoint has highest confidence per frame
    scores = np.stack([bl, pl, tl], axis=1)
    xs = np.stack([bx, px, tx], axis=1)
    ys = np.stack([by, py, ty], axis=1)
    best = np.argmax(scores, axis=1)
    rows = np.arange(n)
    return (
        np.ascontiguousarray(xs[rows, best], dtype=np.float64),
        np.ascontiguousarray(ys[rows, best], dtype=np.float64),
    )


def load_trajectories(
    root_dir: Optional[Path | str] = None,
    *,
    conditions: Sequence[str] = ("live_uni1_1", "demembranated_uni1_1"),
    min_likelihood: float = 0.5,
    max_tracks_per_condition: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Load Kage et al. (2025) 200 fps DeepLabCut uni1-1 body-centroid trajectories."""
    base = Path(root_dir) if root_dir is not None else DEFAULT_KAGE_ROOT
    if not base.is_dir():
        raise FileNotFoundError(f"Kage directory not found: {base}")

    records: List[Dict[str, Any]] = []
    for cond_name in conditions:
        if cond_name not in KAGE_CONDITIONS:
            raise ValueError(f"Unknown Kage condition: {cond_name!r}")
        cfg = KAGE_CONDITIONS[cond_name]
        csv_dir = _find_csv_dir(base, cfg["subdir"])
        csv_paths = sorted(csv_path for csv_path in csv_dir.glob("*.csv") if not csv_path.name.startswith("."))
        if max_tracks_per_condition is not None:
            csv_paths = csv_paths[:max_tracks_per_condition]

        for idx, csv_path in enumerate(csv_paths):
            df = pd.read_csv(csv_path)
            if len(df) < 2:
                continue
            times_s = np.ascontiguousarray(df["time"].to_numpy(dtype=np.float64), dtype=np.float64)
            times_s = times_s - times_s[0]
            x_um, y_um = _extract_body_centroid(df, min_likelihood=min_likelihood)
            if not (np.all(np.isfinite(times_s)) and np.all(np.isfinite(x_um)) and np.all(np.isfinite(y_um))):
                raise ValueError(f"Non-finite values in {csv_path}")
            if not np.all(np.diff(times_s) > 0):
                raise ValueError(f"Non-monotonic timestamps in {csv_path}")

            track_id = f"kage_{cond_name}_{idx:03d}"
            records.append(
                {
                    "track_id": track_id,
                    "group_id": track_id,
                    "dataset_name": "kage_uni_2025",
                    "condition_name": cond_name,
                    "species": KAGE_SPECIES,
                    "times_s": times_s,
                    "x_um": x_um,
                    "y_um": y_um,
                    "raw_fps": KAGE_RAW_FPS,
                    "state_gt": None,
                    "geometry_spec": {
                        "geom_type": "none",
                        "center_axes": None,
                        "bounds_xy": None,
                    },
                    "cont_targets": {
                        "confinement_height_um": float("nan"),
                        "chamber_major_um": float("nan"),
                        "chamber_minor_um": float("nan"),
                        "flow_shear_s_inv": 0.0,
                        "temperature_c": float("nan"),
                    },
                    "disc_targets": {
                        "confinement_regime": "unbounded",
                        "flow_regime": "no_flow",
                        "stimulus_regime": cfg["stimulus_regime"],
                    },
                }
            )

    return records


load_kage_trajectories = load_trajectories
