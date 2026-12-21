"""Adapter for Bentley et al. (eLife 2022, Zenodo 7226288) circular trap dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

DEFAULT_BENTLEY_ROOT = Path(__file__).resolve().parents[4] / "data" / "raw" / "zenodo_7226288"
BENTLEY_RAW_FPS = 500.0
BENTLEY_EXCLUDED_CONDITIONS = frozenset({"PO_DC_100", "PO_DK_100"})
BENTLEY_SPECIES_MAP = {
    "CR": "Chlamydomonas reinhardtii",
    "PO": "Pyramimonas octopus",
}
BENTLEY_EMPIRICAL_RADIUS_CONDITIONS = frozenset({"CR_WL_060", "CR_WL_120"})


def _resolve_data_root(root_dir: Optional[Path | str]) -> Path:
    base = Path(root_dir) if root_dir is not None else DEFAULT_BENTLEY_ROOT
    if (base / "data" / "chlamydomonas_reinhardtii").is_dir():
        return base / "data"
    if (base / "chlamydomonas_reinhardtii").is_dir():
        return base
    raise FileNotFoundError(
        f"Bentley data directory not found under {base} "
        "(expected chlamydomonas_reinhardtii/ and pyramimonas_octopus/)."
    )


def _parse_track_filename(filename: str) -> Dict[str, Any]:
    if not filename.endswith("_TRACK.csv"):
        raise ValueError(f"Expected *_TRACK.csv filename, got {filename}")
    stem = filename[: -len("_TRACK.csv")]
    parts = stem.split("_")
    if len(parts) < 6:
        raise ValueError(f"Unexpected Bentley filename format: {filename}")
    species_code = parts[0]
    light_code = parts[1]
    diam_str = parts[2]
    cell_id = parts[3]
    tp_str = "_".join(parts[4:])
    return {
        "stem": stem,
        "species_code": species_code,
        "light_code": light_code,
        "diam_str": diam_str,
        "diam_um": int(diam_str),
        "cell_id": cell_id,
        "tp_str": tp_str,
        "cond_prefix": f"{species_code}_{light_code}_{diam_str}",
    }


def _stimulus_from_codes(light_code: str, tp_str: str) -> str:
    if light_code == "RL":
        return "red_light"
    if light_code == "WL":
        return "white_light"
    if light_code == "AL":
        if tp_str == "2_B1":
            return "blue_light"
        if tp_str in {"1_R1", "3_R2", "4_R3"}:
            return "red_light"
        raise ValueError(f"Unexpected AL timepoint tag: {tp_str}")
    raise ValueError(f"Unsupported light condition code: {light_code}")


def load_trajectories(
    root_dir: Optional[Path | str] = None,
    *,
    include_species: Sequence[str] = ("CR", "PO"),
    max_tracks_per_condition: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Load real Bentley et al. (eLife 2022) trajectories.

    Excludes corrupted upstream duplicates `PO_DC_100` and `PO_DK_100` and
    ignores `simulation_codes/`. Handles missing `STATE` files on `CR_RL_200`
    and `PO_RL_200` by setting `state_gt = None`.
    """
    data_root = _resolve_data_root(root_dir)
    species_subdirs = {
        "CR": data_root / "chlamydomonas_reinhardtii",
        "PO": data_root / "pyramimonas_octopus",
    }

    per_cond_entries: Dict[str, List[Dict[str, Any]]] = {}
    for sp_code in include_species:
        if sp_code not in species_subdirs:
            raise ValueError(f"Unknown Bentley species code: {sp_code!r}")
        sp_dir = species_subdirs[sp_code]
        if not sp_dir.is_dir():
            raise FileNotFoundError(f"Missing species directory: {sp_dir}")

        for track_path in sorted(sp_dir.glob("*_TRACK.csv")):
            meta = _parse_track_filename(track_path.name)
            cond_prefix = meta["cond_prefix"]
            if cond_prefix in BENTLEY_EXCLUDED_CONDITIONS:
                continue
            if meta["light_code"] not in {"RL", "WL", "AL"}:
                continue

            entries = per_cond_entries.setdefault(cond_prefix, [])
            if max_tracks_per_condition is not None and len(entries) >= max_tracks_per_condition:
                continue

            track_df = pd.read_csv(track_path, header=None, dtype=np.float64)
            if track_df.shape[1] < 3 or len(track_df) == 0:
                raise ValueError(f"Malformed Bentley TRACK CSV: {track_path}")
            track_arr = track_df.to_numpy(dtype=np.float64)
            frame_idx = track_arr[:, 0]
            x_um = np.ascontiguousarray(track_arr[:, 1], dtype=np.float64)
            y_um = np.ascontiguousarray(track_arr[:, 2], dtype=np.float64)
            if not (np.all(np.isfinite(x_um)) and np.all(np.isfinite(y_um))):
                raise ValueError(f"Non-finite coordinates in {track_path}")
            times_s = np.ascontiguousarray((frame_idx - 1.0) / BENTLEY_RAW_FPS, dtype=np.float64)

            state_path = track_path.with_name(f"{meta['stem']}_STATE.csv")
            state_gt: Optional[np.ndarray] = None
            if state_path.exists():
                state_df = pd.read_csv(state_path, header=None, dtype=np.int64)
                state_arr = state_df.to_numpy(dtype=np.int64)
                if len(state_arr) != len(times_s):
                    raise ValueError(
                        f"Length mismatch between {track_path.name} ({len(times_s)}) "
                        f"and {state_path.name} ({len(state_arr)})"
                    )
                state_gt = np.ascontiguousarray(state_arr[:, 1], dtype=np.int64)
                if not np.all((state_gt >= 0) & (state_gt <= 2)):
                    raise ValueError(f"Unexpected state values in {state_path}")

            entries.append(
                {
                    "meta": meta,
                    "times_s": times_s,
                    "x_um": x_um,
                    "y_um": y_um,
                    "state_gt": state_gt,
                }
            )

    records: List[Dict[str, Any]] = []
    for cond_prefix in sorted(per_cond_entries.keys()):
        entries = per_cond_entries[cond_prefix]
        diam_um = entries[0]["meta"]["diam_um"]
        if cond_prefix in BENTLEY_EMPIRICAL_RADIUS_CONDITIONS:
            max_r = max(float(np.hypot(e["x_um"], e["y_um"]).max()) for e in entries)
            r_eff = max_r + 1.0
        else:
            r_eff = float(diam_um) / 2.0

        geom_spec = {
            "geom_type": "circular_chamber",
            "center_axes": (0.0, 0.0, float(r_eff), float(r_eff)),
            "bounds_xy": (float(-r_eff), float(-r_eff), float(r_eff), float(r_eff)),
        }
        confinement_regime = "circular_40_60" if diam_um in (40, 60) else "circular_120_200"

        for e in entries:
            meta = e["meta"]
            stimulus_regime = _stimulus_from_codes(meta["light_code"], meta["tp_str"])
            if meta["light_code"] == "AL":
                phase_tag = "blue" if stimulus_regime == "blue_light" else "red"
                condition_name = f"{cond_prefix}_{phase_tag}"
            else:
                condition_name = cond_prefix

            records.append(
                {
                    "track_id": meta["stem"],
                    "group_id": f"{cond_prefix}_{meta['cell_id']}",
                    "dataset_name": "bentley_elife_2022",
                    "condition_name": condition_name,
                    "species": BENTLEY_SPECIES_MAP[meta["species_code"]],
                    "times_s": e["times_s"],
                    "x_um": e["x_um"],
                    "y_um": e["y_um"],
                    "raw_fps": BENTLEY_RAW_FPS,
                    "state_gt": e["state_gt"],
                    "geometry_spec": dict(geom_spec),
                    "cont_targets": {
                        "confinement_height_um": float("nan"),
                        "chamber_major_um": float(diam_um),
                        "chamber_minor_um": float(diam_um),
                        "flow_shear_s_inv": 0.0,
                        "temperature_c": float("nan"),
                    },
                    "disc_targets": {
                        "confinement_regime": confinement_regime,
                        "flow_regime": "no_flow",
                        "stimulus_regime": stimulus_regime,
                    },
                }
            )

    return records


load_bentley_trajectories = load_trajectories
