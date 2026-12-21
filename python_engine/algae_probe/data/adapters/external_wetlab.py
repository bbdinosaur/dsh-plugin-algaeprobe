"""Adapters & biophysical reference loaders for external wet-lab and reference datasets:

1. `bosc_trackmate_2026` (`data/raw/extra_chlamy/zenodo_19678887/`):
   TrackMate XML (`sample1_save.xml`), 10.0 fps, calibrated 1.5625 um/px (6.4 px = 10 um).
   Used for quantitative external wet-lab API validation.
2. `sciencedb_019y6` (`data/raw/discovered_real/sciencedb_019y6_microfluidic_channel/`):
   30.0 fps microfluidic fluorescence channel detections (`analysis/frames_1_126.json`)
   linked via the dataset's `CentroidTracker` (36 unique short tracks, uncalibrated pixels).
   Used for short-window (`T_min_infer = 5`) API ingestion smoke tests.
3. `williams_polin_2022` (`data/raw/extra_chlamy/zenodo_6866462/`):
   Experimental confinement accumulation spatial PDFs and cargo entrainment jump/wait stats
   (excludes `SM_codes/` simulations).
4. `drum_prx2026` (`data/raw/drum_prx2026/`):
   Experimental holographic PTV body speed, power dissipation, and 500 fps sample trajectory
   (strictly excludes Regularized Stokeslet / 3-Stokeslet simulation files).
"""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from math import pi
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.io as sio

_PROJECT_ROOT = Path(__file__).resolve().parents[4]

DEFAULT_BOSC_ROOT = _PROJECT_ROOT / "data" / "raw" / "extra_chlamy" / "zenodo_19678887"
BOSC_RAW_FPS: float = 10.0
BOSC_UM_PER_PX: float = 10.0 / 6.4  # 1.5625 um/px per Example_dataset/README.md
BOSC_SPECIES: str = "Chlamydomonas reinhardtii"

DEFAULT_SCIENCEDB_ROOT = (
    _PROJECT_ROOT / "data" / "raw" / "discovered_real" / "sciencedb_019y6_microfluidic_channel"
)
SCIENCEDB_RAW_FPS: float = 30.0
SCIENCEDB_SPECIES: str = "Microalgae"

DEFAULT_WILLIAMS_ROOT = _PROJECT_ROOT / "data" / "raw" / "extra_chlamy" / "zenodo_6866462"
DEFAULT_DRUM_ROOT = _PROJECT_ROOT / "data" / "raw" / "drum_prx2026"


def _resolve_bosc_xml(root_dir: Optional[Path | str]) -> Path:
    base = Path(root_dir) if root_dir is not None else DEFAULT_BOSC_ROOT
    if base.is_file() and base.suffix.lower() == ".xml":
        return base
    candidates = [
        base / "Example_dataset" / "Trackmate_files" / "sample1_save.xml",
        base / "Example_dataset" / "Main_folder" / "Analysis_1" / "sample_1" / "sample1_save.xml",
        base / "sample1_save.xml",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Could not locate Bosc TrackMate sample1_save.xml under {base}")


def load_bosc_trajectories(
    root_dir: Optional[Path | str] = None,
    *,
    pixel_size_um: float = BOSC_UM_PER_PX,
    fps: float = BOSC_RAW_FPS,
    min_raw_frames: int = 13,
    max_tracks: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Load Bosc (Zenodo 19678887) calibrated TrackMate XML trajectories.

    `min_raw_frames=13` at 10 fps spans `1.20 s`, resampling via PCHIP to `25` frames (`T_MIN`)
    at 20 Hz. Set `min_raw_frames=1` to load all 3,951 raw TrackMate tracks.
    """
    xml_path = _resolve_bosc_xml(root_dir)
    tree = ET.parse(xml_path)
    root = tree.getroot()

    spots: Dict[str, Tuple[int, float, float]] = {}
    for sp in root.findall(".//Spot"):
        sid = sp.attrib["ID"]
        frame = int(float(sp.attrib.get("FRAME", sp.attrib.get("POSITION_T", 0))))
        x_px = float(sp.attrib["POSITION_X"])
        y_px = float(sp.attrib["POSITION_Y"])
        spots[sid] = (frame, x_px * pixel_size_um, y_px * pixel_size_um)

    records: List[Dict[str, Any]] = []
    for tr_el in root.findall(".//Track"):
        if max_tracks is not None and len(records) >= max_tracks:
            break
        tid_str = tr_el.attrib.get("TRACK_ID", tr_el.attrib.get("name", str(len(records))))
        spot_ids = set()
        for edge in tr_el.findall("Edge"):
            spot_ids.add(edge.attrib["SPOT_SOURCE_ID"])
            spot_ids.add(edge.attrib["SPOT_TARGET_ID"])
        if len(spot_ids) < min_raw_frames:
            continue

        pts = sorted((spots[sid] for sid in spot_ids if sid in spots), key=lambda p: p[0])
        if len(pts) < min_raw_frames:
            continue

        frames = np.array([p[0] for p in pts], dtype=np.float64)
        xs = np.array([p[1] for p in pts], dtype=np.float64)
        ys = np.array([p[2] for p in pts], dtype=np.float64)

        # Split if any frame gap > 1
        jumps = np.flatnonzero(np.diff(frames) > 1.0) + 1
        starts = np.concatenate([[0], jumps])
        ends = np.concatenate([jumps, [len(frames)]])

        for seg_i, (st, en) in enumerate(zip(starts, ends)):
            if (en - st) < min_raw_frames:
                continue
            if max_tracks is not None and len(records) >= max_tracks:
                break
            times_s = np.ascontiguousarray((frames[st:en] - frames[st]) / fps, dtype=np.float64)
            x_um = np.ascontiguousarray(xs[st:en], dtype=np.float64)
            y_um = np.ascontiguousarray(ys[st:en], dtype=np.float64)
            track_id = f"bosc_s1_tr{tid_str}" if len(starts) == 1 else f"bosc_s1_tr{tid_str}_s{seg_i}"
            records.append(
                {
                    "track_id": track_id,
                    "group_id": "bosc_sample1",
                    "dataset_name": "bosc_trackmate_2026",
                    "condition_name": "bosc_sample1_xml",
                    "species": BOSC_SPECIES,
                    "times_s": times_s,
                    "x_um": x_um,
                    "y_um": y_um,
                    "raw_fps": float(fps),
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
                        "stimulus_regime": None,
                    },
                }
            )

    return records


@dataclass
class _ScienceDBCell:
    cell_id: int
    center_x: float
    center_y: float
    bbox_x: int
    bbox_y: int
    bbox_w: int
    bbox_h: int
    area_px: float
    mean_intensity: float
    max_intensity: float
    integrated_intensity: float
    circularity: float
    component_label: int
    mean_r: float
    mean_g: float
    mean_b: float
    red_excess: float
    red_ratio: float


def _prepare_sciencedb_cells(
    raw_cells: List[Dict[str, Any]],
    min_red_excess: float = 3.0,
) -> List[_ScienceDBCell]:
    """Pure-Python equivalent of `video_detection_stabilizer.prepare_tracking_cells` (no cv2)."""
    cells = [
        _ScienceDBCell(
            cell_id=int(c["cell_id"]),
            center_x=float(c["center_x"]),
            center_y=float(c["center_y"]),
            bbox_x=int(c["bbox_x"]),
            bbox_y=int(c["bbox_y"]),
            bbox_w=int(c["bbox_w"]),
            bbox_h=int(c["bbox_h"]),
            area_px=float(c["area_px"]),
            mean_intensity=float(c["mean_intensity"]),
            max_intensity=float(c["max_intensity"]),
            integrated_intensity=float(c["integrated_intensity"]),
            circularity=float(c["circularity"]),
            component_label=int(c["component_label"]),
            mean_r=float(c["mean_r"]),
            mean_g=float(c["mean_g"]),
            mean_b=float(c["mean_b"]),
            red_excess=float(c["red_excess"]),
            red_ratio=float(c["red_ratio"]),
        )
        for c in raw_cells
    ]

    def overlap(a: _ScienceDBCell, b: _ScienceDBCell) -> bool:
        return (
            min(a.bbox_x + a.bbox_w, b.bbox_x + b.bbox_w) > max(a.bbox_x, b.bbox_x)
            and min(a.bbox_y + a.bbox_h, b.bbox_y + b.bbox_h) > max(a.bbox_y, b.bbox_y)
        )

    primary_raw = [c for c in cells if c.red_excess >= min_red_excess]
    if len(primary_raw) >= 2:
        parent = list(range(len(primary_raw)))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for i in range(len(primary_raw)):
            for j in range(i + 1, len(primary_raw)):
                if overlap(primary_raw[i], primary_raw[j]):
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        parent[rj] = ri

        groups: Dict[int, List[_ScienceDBCell]] = {}
        for i, c in enumerate(primary_raw):
            groups.setdefault(find(i), []).append(c)

        primary: List[_ScienceDBCell] = []
        for grp in groups.values():
            if len(grp) == 1:
                primary.append(grp[0])
                continue
            tot_area = max(1.0, sum(c.area_px for c in grp))
            left = min(c.bbox_x for c in grp)
            top = min(c.bbox_y for c in grp)
            right = max(c.bbox_x + c.bbox_w for c in grp)
            bottom = max(c.bbox_y + c.bbox_h for c in grp)
            w, h = right - left, bottom - top
            perim = 2.0 * (w + h)
            wmean = lambda attr: sum(getattr(c, attr) * c.area_px for c in grp) / tot_area
            primary.append(
                _ScienceDBCell(
                    cell_id=0,
                    center_x=wmean("center_x"),
                    center_y=wmean("center_y"),
                    bbox_x=left,
                    bbox_y=top,
                    bbox_w=w,
                    bbox_h=h,
                    area_px=tot_area,
                    mean_intensity=wmean("mean_intensity"),
                    max_intensity=max(c.max_intensity for c in grp),
                    integrated_intensity=sum(c.integrated_intensity for c in grp),
                    circularity=(4.0 * pi * tot_area / (perim * perim)) if perim else 0.0,
                    component_label=0,
                    mean_r=wmean("mean_r"),
                    mean_g=wmean("mean_g"),
                    mean_b=wmean("mean_b"),
                    red_excess=wmean("red_excess"),
                    red_ratio=wmean("red_ratio"),
                )
            )
    else:
        primary = list(primary_raw)

    context = [
        c
        for c in cells
        if c.red_excess < min_red_excess and not any(overlap(c, p) for p in primary)
    ]
    result = sorted(primary + context, key=lambda c: (c.center_x, c.center_y))
    for i, c in enumerate(result, start=1):
        c.cell_id = i
    return result


def load_sciencedb_trajectories(
    root_dir: Optional[Path | str] = None,
    *,
    pixel_size_um: float = 1.0,
    fps: float = SCIENCEDB_RAW_FPS,
    min_raw_frames: int = 5,
) -> List[Dict[str, Any]]:
    """Load ScienceDB 019y6 external microfluidic channel trajectories from `frames_1_126.json`.

    Uses the dataset's own `CentroidTracker` (without cv2) to reconstruct the 36 unique
    cell tracks across frames 0..125 in pixel coordinates (uncalibrated external smoke test).
    """
    base = Path(root_dir) if root_dir is not None else DEFAULT_SCIENCEDB_ROOT
    json_path = base / "analysis" / "frames_1_126.json"
    if not json_path.exists():
        raise FileNotFoundError(f"Missing ScienceDB JSON: {json_path}")

    sw_dir = base / "software"
    if str(sw_dir) not in sys.path:
        sys.path.insert(0, str(sw_dir))
    from algorithms.centroid_tracker import CentroidTracker  # type: ignore

    frames_data = json.loads(json_path.read_text(encoding="utf-8"))
    tracker = CentroidTracker(
        max_distance=100,
        max_missing_frames=5,
        history_length=20,
        merge_max_frames=15,
        adaptive_distance=False,
    )

    track_obs: Dict[int, List[Tuple[int, float, float]]] = {}
    for row in frames_data:
        f_idx = int(row["frame_index"])
        cells = _prepare_sciencedb_cells(row["cells"], min_red_excess=3.0)
        snaps = tracker.update(
            [(c.center_x, c.center_y) for c in cells],
            cells=cells,
            frame_index=f_idx,
            min_red_excess=3.0,
        )
        for snap in snaps:
            track_obs.setdefault(int(snap.target_id), []).append(
                (f_idx, float(snap.current_position[0]), float(snap.current_position[1]))
            )

    records: List[Dict[str, Any]] = []
    for tid in sorted(track_obs.keys()):
        pts = sorted(track_obs[tid], key=lambda item: item[0])
        if len(pts) < min_raw_frames:
            continue
        frames = np.array([p[0] for p in pts], dtype=np.float64)
        xs = np.array([p[1] * pixel_size_um for p in pts], dtype=np.float64)
        ys = np.array([p[2] * pixel_size_um for p in pts], dtype=np.float64)
        times_s = np.ascontiguousarray((frames - frames[0]) / float(fps), dtype=np.float64)

        records.append(
            {
                "track_id": f"sciencedb_019y6_tr{tid:03d}",
                "group_id": "sciencedb_019y6_demo1",
                "dataset_name": "sciencedb_019y6",
                "condition_name": "sciencedb_demo1_px",
                "species": SCIENCEDB_SPECIES,
                "times_s": times_s,
                "x_um": np.ascontiguousarray(xs, dtype=np.float64),
                "y_um": np.ascontiguousarray(ys, dtype=np.float64),
                "raw_fps": float(fps),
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
                    "flow_shear_s_inv": float("nan"),
                    "temperature_c": float("nan"),
                },
                "disc_targets": {
                    "confinement_regime": None,
                    "flow_regime": None,
                    "stimulus_regime": None,
                },
            }
        )

    return records


def load_williams_polin_reference(root_dir: Optional[Path | str] = None) -> Dict[str, Any]:
    """Load experimental spatial PDFs and jump/wait-time summaries from Williams & Polin (2022).

    Strictly excludes `SM_codes/` theoretical simulations.
    """
    base = Path(root_dir) if root_dir is not None else DEFAULT_WILLIAMS_ROOT
    data_dir = base / "confined_active_passive_supplementary_data_and_codes"
    if not data_dir.is_dir():
        data_dir = base
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Williams & Polin directory not found: {base}")

    straight_mat = sio.loadmat(
        data_dir / "Probability_distribution_functions_SupFig1" / "PDFs_straight.mat",
        squeeze_me=True,
    )
    circular_mat = sio.loadmat(
        data_dir / "Probability_distribution_functions_SupFig2" / "PDFs_circular.mat",
        squeeze_me=True,
    )

    straight_channels: Dict[int, Dict[str, Any]] = {}
    for w in (25, 50, 75, 100):
        cel = np.asarray(straight_mat[f"PDFcel{w:03d}"], dtype=np.float64)
        col = np.asarray(straight_mat[f"PDFcol{w:03d}"], dtype=np.float64)
        straight_channels[w] = {
            "width_um": float(w),
            "cell_pdf_xy": cel,
            "colloid_pdf_xy": col,
            "wall_enrichment_ratio": float(np.max(cel[:, 1]) / max(np.median(cel[:, 1]), 1e-12)),
        }

    circular_chambers: Dict[int, Dict[str, Any]] = {}
    for r in (150, 200, 250, 300):
        arr = np.asarray(circular_mat[f"PDF{r}"], dtype=np.float64)
        circular_chambers[r] = {
            "radius_um": float(r),
            "radial_pdf": arr,
            "peak_dist_from_wall_um": float(arr[int(np.argmax(arr[:, 1])), 0]),
        }

    jump_stats: Dict[int, Dict[str, Any]] = {}
    for w in (50, 100, 150, 200):
        wt_mat = sio.loadmat(data_dir / "Jump_dynamics" / f"waitTime_{w}.mat", squeeze_me=True)
        qy_mat = sio.loadmat(data_dir / "Jump_dynamics" / f"qy_{w}.mat", squeeze_me=True)
        jumplist = np.asarray(qy_mat["jumplist"], dtype=np.float64)
        wt_avg = np.asarray(wt_mat["wtAvg"], dtype=np.float64)
        jump_stats[w] = {
            "width_um": float(w),
            "fps": float(qy_mat["fps"]),
            "um_per_px": float(qy_mat["umpxl"]),
            "n_jumps": int(len(jumplist)),
            "median_wait_time_s": float(np.nanmedian(wt_avg)) if wt_avg.size else float("nan"),
        }

    return {
        "dataset_name": "williams_polin_2022",
        "straight_channels": straight_channels,
        "circular_chambers": circular_chambers,
        "jump_dynamics": jump_stats,
    }


def load_drum_reference(root_dir: Optional[Path | str] = None) -> Dict[str, Any]:
    """Load experimental PTV summaries from DRUM PRX 2026 (`10.13020/49g2-mb02`).

    Strictly reads experimental CSVs ONLY (`Body speed - Experiments.csv`,
    `Dissipation - Experiment.csv`, `Sample_trajectory.csv`) and excludes all Stokeslet
    simulation files.
    """
    base = Path(root_dir) if root_dir is not None else DEFAULT_DRUM_ROOT
    zip_path = base / "All_Data.zip"
    if not zip_path.exists():
        raise FileNotFoundError(f"DRUM All_Data.zip not found: {zip_path}")

    with zipfile.ZipFile(zip_path, "r") as zf:
        body_speed_df = pd.read_csv(
            zf.open("Fig 5 - Dissipation etc (complete)/Inset Data (Fig 5a)/Body speed - Experiments.csv")
        )
        dissipation_df = pd.read_csv(
            zf.open("Fig 5 - Dissipation etc (complete)/Dissipation data (Fig 5a)/Dissipation - Experiment.csv"),
            header=None,
            names=["phase", "power_fW"],
        )
        sample_traj_df = pd.read_csv(
            zf.open("Fig S7 - Phase (complete)/Sample_trajectory.csv")
        )

    u_um_s = body_speed_df["U (um/s)"].to_numpy(dtype=np.float64)
    p_fw = body_speed_df["power (fW)"].to_numpy(dtype=np.float64)
    t_traj = sample_traj_df["t (s)"].to_numpy(dtype=np.float64)
    x_traj = sample_traj_df["x (micron)"].to_numpy(dtype=np.float64)

    return {
        "dataset_name": "drum_prx2026",
        "phase_t_over_T": body_speed_df["t/T"].to_numpy(dtype=np.float64),
        "body_speed_um_s": u_um_s,
        "mean_body_speed_um_s": float(np.mean(u_um_s)),
        "peak_body_speed_um_s": float(np.max(u_um_s)),
        "mean_power_fW": float(np.mean(p_fw)),
        "dissipation_phase": dissipation_df["phase"].to_numpy(dtype=np.float64),
        "dissipation_power_fW": dissipation_df["power_fW"].to_numpy(dtype=np.float64),
        "sample_trajectory_t_s": t_traj,
        "sample_trajectory_x_um": x_traj,
        "sample_trajectory_fps": 500.0,
    }


__all__ = [
    "load_bosc_trajectories",
    "load_sciencedb_trajectories",
    "load_williams_polin_reference",
    "load_drum_reference",
]
