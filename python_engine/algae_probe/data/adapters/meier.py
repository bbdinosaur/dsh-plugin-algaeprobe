"""Adapter for Meier et al. (Functional Ecology 2022, Zenodo 7232031) thermal dataset.

Reads `data/raw/discovered_real/zenodo_7232031_meier_thermal/filtered_phyto_mov_data/*.csv`
plus reference summary `null_hypothesis_track_info.csv` (60.0 C heat-killed control).

Hygiene:
- Skips empty CSVs (e.g., severe heat-shock replicates where 0 motile cells remained).
- Sorts strictly by `(TRACK_ID, EDGE_TIME)` and splits tracks at ANY frame gap
  (`abs(diff(EDGE_TIME) - 1.0) > 1e-6`, including 1.5-frame midpoint jumps) before returning
  continuous 20 Hz segments.
- Maps treatments 1..9 to the 3x3 factorial (acclimation_c, acute_c) temperatures
  across {12.5, 25.0, 37.5} C. On `day == 0`, measurements occurred immediately PRIOR
  to transitioning to the acute environment, so cells are at `accl_temp`
  (`condition_name = f"accl{accl}_day0"`). On `day >= 1`, cells are at `acute_temp`
  (`condition_name = f"accl{accl}_acute{acute}"`), allowing `leave_condition_out` to
  cleanly hold out specific acclimation x acute combinations (e.g., `accl25_acute37.5`,
  `accl12.5_acute25`).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

DEFAULT_MEIER_ROOT = (
    Path(__file__).resolve().parents[4]
    / "data"
    / "raw"
    / "discovered_real"
    / "zenodo_7232031_meier_thermal"
)
MEIER_RAW_FPS: float = 20.0
MEIER_SPECIES: str = "Chlamydomonas reinhardtii"

# 3x3 factorial design: treatment index 1..9 -> (acclimation_c, acute_c)
MEIER_TREATMENT_MAP: Dict[int, Dict[str, float]] = {
    1: {"acclimation_c": 12.5, "acute_c": 12.5},
    2: {"acclimation_c": 12.5, "acute_c": 25.0},
    3: {"acclimation_c": 12.5, "acute_c": 37.5},
    4: {"acclimation_c": 25.0, "acute_c": 12.5},
    5: {"acclimation_c": 25.0, "acute_c": 25.0},
    6: {"acclimation_c": 25.0, "acute_c": 37.5},
    7: {"acclimation_c": 37.5, "acute_c": 12.5},
    8: {"acclimation_c": 37.5, "acute_c": 25.0},
    9: {"acclimation_c": 37.5, "acute_c": 37.5},
}

_FILENAME_RE = re.compile(r"filtered_[Pp]hyto_mov_(\d+)([A-Za-z]+)_(\d{2}-\d{2}-\d{4})\.csv$")


def _fmt_temp(temp_c: float) -> str:
    if abs(temp_c - round(temp_c)) < 1e-6:
        return str(int(round(temp_c)))
    return f"{temp_c:g}"


def _stimulus_from_temp(temp_c: float) -> str:
    if temp_c <= 15.0:
        return "thermal_cold"
    if temp_c <= 30.0:
        return "thermal_opt"
    if temp_c <= 45.0:
        return "thermal_hot"
    return "heat_killed"


def load_null_hypothesis_summary(root_dir: Optional[Path | str] = None) -> Dict[str, Any]:
    """Load `null_hypothesis_track_info.csv` (60.0 C heat-killed immotile cell control).

    Note: This TrackMate track-summary CSV provides per-track summary statistics (284 tracks)
    rather than frame-by-frame (x, y) coordinates, so it serves as the empirical 60.0 C
    `heat_killed` motility threshold reference.
    """
    base = Path(root_dir) if root_dir is not None else DEFAULT_MEIER_ROOT
    nh_path = base / "null_hypothesis_track_info.csv"
    if not nh_path.exists():
        raise FileNotFoundError(f"Missing Meier null hypothesis CSV: {nh_path}")

    df = pd.read_csv(nh_path)
    speed_um_s = df["TRACK_MEAN_SPEED"].to_numpy(dtype=np.float64) * MEIER_RAW_FPS
    return {
        "dataset_name": "meier_thermal_2022",
        "condition_name": "heat_killed_60C_null",
        "temperature_c": 60.0,
        "stimulus_regime": "heat_killed",
        "n_tracks": int(len(df)),
        "mean_speed_um_s": float(np.mean(speed_um_s)),
        "median_speed_um_s": float(np.median(speed_um_s)),
        "p90_speed_um_s": float(np.percentile(speed_um_s, 90)),
        "mean_duration_frames": float(df["TRACK_DURATION"].mean()),
        "mean_displacement_um": float(df["TRACK_DISPLACEMENT"].mean()),
    }


def load_trajectories(
    root_dir: Optional[Path | str] = None,
    *,
    treatments: Optional[Sequence[int]] = None,
    include_day0: bool = True,
    min_raw_frames: int = 25,
    max_tracks_per_condition: Optional[int] = None,
    max_files: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Load Meier et al. (2022) TrackMate link CSVs with strict gap-splitting.

    Args:
        root_dir: Path to `zenodo_7232031_meier_thermal/`.
        treatments: Optional subset of treatment numbers in `{1..9}`.
        include_day0: Whether to include Day-0 pre-transition recordings (labeled at `accl_temp`).
        min_raw_frames: Minimum contiguous frames at 20 Hz (`25` = `1.25 s` = `T_MIN`).
        max_tracks_per_condition: Optional cap on returned track segments per `condition_name`.
        max_files: Optional cap on CSV files scanned (useful for fast smoke tests).
    """
    base = Path(root_dir) if root_dir is not None else DEFAULT_MEIER_ROOT
    mov_dir = base / "filtered_phyto_mov_data" if (base / "filtered_phyto_mov_data").is_dir() else base
    if not mov_dir.is_dir():
        raise FileNotFoundError(f"Meier filtered_phyto_mov_data directory not found under {base}")

    csv_paths = sorted(mov_dir.glob("*.csv"))
    if not csv_paths:
        raise FileNotFoundError(f"No CSV files found under {mov_dir}")

    allowed_treatments = set(treatments) if treatments is not None else set(MEIER_TREATMENT_MAP.keys())
    per_cond_counts: Dict[str, int] = {}
    records: List[Dict[str, Any]] = []

    files_scanned = 0
    for csv_path in csv_paths:
        m = _FILENAME_RE.match(csv_path.name)
        if m is not None:
            t_num_hint = int(m.group(1))
            if t_num_hint not in allowed_treatments:
                continue
        if max_files is not None and files_scanned >= max_files:
            break
        files_scanned += 1

        try:
            df = pd.read_csv(
                csv_path,
                usecols=["TRACK_ID", "EDGE_TIME", "EDGE_X_LOCATION", "EDGE_Y_LOCATION", "treatment", "day"],
            )
        except pd.errors.EmptyDataError:
            continue
        if len(df) == 0:
            continue

        # Sort strictly by (TRACK_ID, EDGE_TIME)
        df = df.sort_values(["TRACK_ID", "EDGE_TIME"], kind="mergesort")

        treat_str = str(df["treatment"].iloc[0]).strip()
        t_num = int(re.match(r"^(\d+)", treat_str).group(1))
        if t_num not in allowed_treatments:
            continue
        rep_str = treat_str[len(str(t_num)) :] or "A"
        day = int(df["day"].iloc[0])
        if day == 0 and not include_day0:
            continue

        t_cfg = MEIER_TREATMENT_MAP[t_num]
        accl_c = t_cfg["acclimation_c"]
        acute_c = t_cfg["acute_c"]

        if day == 0:
            actual_temp_c = accl_c
            condition_name = f"accl{_fmt_temp(accl_c)}_day0"
        else:
            actual_temp_c = acute_c
            condition_name = f"accl{_fmt_temp(accl_c)}_acute{_fmt_temp(acute_c)}"

        if max_tracks_per_condition is not None and per_cond_counts.get(condition_name, 0) >= max_tracks_per_condition:
            continue

        stimulus_regime = _stimulus_from_temp(actual_temp_c)

        tids = df["TRACK_ID"].to_numpy(dtype=np.int64)
        edge_t = df["EDGE_TIME"].to_numpy(dtype=np.float64)
        xs = df["EDGE_X_LOCATION"].to_numpy(dtype=np.float64)
        ys = df["EDGE_Y_LOCATION"].to_numpy(dtype=np.float64)

        finite = np.isfinite(edge_t) & np.isfinite(xs) & np.isfinite(ys)
        if not np.all(finite):
            tids = tids[finite]
            edge_t = edge_t[finite]
            xs = xs[finite]
            ys = ys[finite]
        if len(tids) < min_raw_frames:
            continue

        # Split strictly at TRACK_ID boundaries OR any non-unit EDGE_TIME jump (diff != 1.0)
        same_track = tids[1:] == tids[:-1]
        unit_step = np.abs((edge_t[1:] - edge_t[:-1]) - 1.0) <= 1e-6
        contiguous = same_track & unit_step
        split_idx = np.flatnonzero(~contiguous) + 1
        starts = np.concatenate([[0], split_idx])
        ends = np.concatenate([split_idx, [len(tids)]])

        recording_tag = f"t{t_num}{rep_str}_d{day:02d}"
        for seg_idx, (st, en) in enumerate(zip(starts, ends)):
            if (en - st) < min_raw_frames:
                continue
            if max_tracks_per_condition is not None and per_cond_counts.get(condition_name, 0) >= max_tracks_per_condition:
                break

            seg_t = (edge_t[st:en] - edge_t[st]) / MEIER_RAW_FPS
            seg_x = np.ascontiguousarray(xs[st:en], dtype=np.float64)
            seg_y = np.ascontiguousarray(ys[st:en], dtype=np.float64)
            seg_tid = int(tids[st])

            track_id = f"meier_{recording_tag}_tr{seg_tid}_s{seg_idx}"
            records.append(
                {
                    "track_id": track_id,
                    "group_id": f"meier_{recording_tag}",
                    "dataset_name": "meier_thermal_2022",
                    "condition_name": condition_name,
                    "species": MEIER_SPECIES,
                    "times_s": np.ascontiguousarray(seg_t, dtype=np.float64),
                    "x_um": seg_x,
                    "y_um": seg_y,
                    "raw_fps": MEIER_RAW_FPS,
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
                        "temperature_c": float(actual_temp_c),
                    },
                    "disc_targets": {
                        "confinement_regime": "unbounded",
                        "flow_regime": "no_flow",
                        "stimulus_regime": stimulus_regime,
                    },
                }
            )
            per_cond_counts[condition_name] = per_cond_counts.get(condition_name, 0) + 1

    return records


load_meier_trajectories = load_trajectories
