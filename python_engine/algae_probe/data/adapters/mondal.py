"""Adapter for Mondal et al. (eLife 2021, 10.7554/eLife.67663) parallel-plate dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import openpyxl

DEFAULT_MONDAL_ROOT = Path(__file__).resolve().parents[4] / "data" / "raw" / "elife_mondal"
MONDAL_SPECIES = "Chlamydomonas reinhardtii"

MONDAL_FILES: List[Dict[str, Any]] = [
    {
        "filename": "elife-67663-fig2-data1-v3.xlsx",
        "condition_name": "mondal_H30",
        "raw_fps": 100.0,
        "confinement_height_um": 30.0,
        "confinement_regime": "moderate_H30",
        "expected_tracks": 25,
    },
    {
        "filename": "elife-67663-fig2-data2-v3.xlsx",
        "condition_name": "mondal_H10_Wobbler",
        "raw_fps": 500.0,
        "confinement_height_um": 10.0,
        "confinement_regime": "tight_H10",
        "expected_tracks": 13,
    },
    {
        "filename": "elife-67663-fig2-data3-v3.xlsx",
        "condition_name": "mondal_H10_Synchronous",
        "raw_fps": 500.0,
        "confinement_height_um": 10.0,
        "confinement_regime": "tight_H10",
        "expected_tracks": 17,
    },
]


def _parse_mondal_sheet(xlsx_path: Path, expected_tracks: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, List[int]]:
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    try:
        ws = wb[wb.sheetnames[0]]
        rows = list(ws.iter_rows(values_only=True))
    finally:
        wb.close()

    header_row_idx = None
    for idx, row in enumerate(rows[:10]):
        if row and isinstance(row[0], str) and "Cell index" in row[0]:
            header_row_idx = idx
            break
    if header_row_idx is None:
        raise ValueError(f"Could not locate 'Cell index' header row in {xlsx_path}")

    # Find X and Y block start columns from the row above header_row_idx
    block_row = rows[header_row_idx - 1]
    x_block_start = None
    y_block_start = None
    for col_idx, val in enumerate(block_row):
        if isinstance(val, str):
            low = val.lower()
            if "x-coordinates" in low and x_block_start is None:
                x_block_start = col_idx
            elif "y-coordinates" in low and y_block_start is None:
                y_block_start = col_idx
    if x_block_start is None or y_block_start is None:
        raise ValueError(f"Could not locate X/Y block headers in {xlsx_path}")

    cell_row = rows[header_row_idx]
    # Collect non-blank columns in X block and Y block (dropping blank separator columns)
    x_cols: List[tuple[int, int]] = []
    y_cols: List[tuple[int, int]] = []
    for col_idx, val in enumerate(cell_row):
        if col_idx == 0 or val is None:
            continue
        cell_num = int(val)
        if x_block_start <= col_idx < y_block_start:
            x_cols.append((col_idx, cell_num))
        elif col_idx >= y_block_start:
            y_cols.append((col_idx, cell_num))

    if len(x_cols) != expected_tracks or len(y_cols) != expected_tracks:
        raise ValueError(
            f"Expected {expected_tracks} X/Y columns in {xlsx_path.name}, "
            f"found {len(x_cols)} X and {len(y_cols)} Y"
        )
    if [c[1] for c in x_cols] != [c[1] for c in y_cols]:
        raise ValueError(f"Mismatched X/Y cell indices in {xlsx_path.name}")

    # Data begins after 'Time (s)' label row
    data_start_idx = header_row_idx + 1
    while data_start_idx < len(rows):
        first_val = rows[data_start_idx][0] if rows[data_start_idx] else None
        if isinstance(first_val, (int, float)):
            break
        data_start_idx += 1

    times: List[float] = []
    x_rows: List[List[float]] = []
    y_rows: List[List[float]] = []
    for row in rows[data_start_idx:]:
        if not row or row[0] is None:
            continue
        t_val = float(row[0])
        xs = [float(row[c_idx]) for c_idx, _ in x_cols]
        ys = [float(row[c_idx]) for c_idx, _ in y_cols]
        times.append(t_val)
        x_rows.append(xs)
        y_rows.append(ys)

    times_arr = np.asarray(times, dtype=np.float64)
    x_mat = np.asarray(x_rows, dtype=np.float64)
    y_mat = np.asarray(y_rows, dtype=np.float64)
    if not (np.all(np.isfinite(times_arr)) and np.all(np.isfinite(x_mat)) and np.all(np.isfinite(y_mat))):
        raise ValueError(f"Non-finite values detected in {xlsx_path.name}")
    if not np.all(np.diff(times_arr) > 0):
        raise ValueError(f"Non-monotonic timestamps in {xlsx_path.name}")
    cell_ids = [c[1] for c in x_cols]
    return times_arr, x_mat, y_mat, cell_ids


def load_trajectories(root_dir: Optional[Path | str] = None) -> List[Dict[str, Any]]:
    """Load all 55 real Mondal et al. (eLife 2021) parallel-plate trajectories."""
    base = Path(root_dir) if root_dir is not None else DEFAULT_MONDAL_ROOT
    if not base.is_dir():
        raise FileNotFoundError(f"Mondal directory not found: {base}")

    records: List[Dict[str, Any]] = []
    for spec in MONDAL_FILES:
        xlsx_path = base / spec["filename"]
        if not xlsx_path.exists():
            raise FileNotFoundError(f"Missing Mondal Excel file: {xlsx_path}")
        times_s, x_mat, y_mat, cell_ids = _parse_mondal_sheet(xlsx_path, spec["expected_tracks"])
        cond_name = spec["condition_name"]
        height_um = float(spec["confinement_height_um"])
        raw_fps = float(spec["raw_fps"])
        conf_regime = spec["confinement_regime"]

        for col_i, cell_id in enumerate(cell_ids):
            track_id = f"{cond_name}_cell{cell_id:02d}"
            records.append(
                {
                    "track_id": track_id,
                    "group_id": track_id,
                    "dataset_name": "mondal_elife_2021",
                    "condition_name": cond_name,
                    "species": MONDAL_SPECIES,
                    "times_s": np.ascontiguousarray(times_s, dtype=np.float64),
                    "x_um": np.ascontiguousarray(x_mat[:, col_i], dtype=np.float64),
                    "y_um": np.ascontiguousarray(y_mat[:, col_i], dtype=np.float64),
                    "raw_fps": raw_fps,
                    "state_gt": None,
                    "geometry_spec": {
                        "geom_type": "none",
                        "center_axes": None,
                        "bounds_xy": None,
                    },
                    "cont_targets": {
                        "confinement_height_um": height_um,
                        "chamber_major_um": float("nan"),
                        "chamber_minor_um": float("nan"),
                        "flow_shear_s_inv": 0.0,
                        "temperature_c": float("nan"),
                    },
                    "disc_targets": {
                        "confinement_regime": conf_regime,
                        "flow_regime": "no_flow",
                        "stimulus_regime": None,
                    },
                }
            )

    return records


load_mondal_trajectories = load_trajectories
