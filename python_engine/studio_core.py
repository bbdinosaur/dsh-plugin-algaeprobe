"""
AlgaeProbeStudioEngine: CPU-optimized wet-lab inference, spatial anomaly mapping,
cargo-load calibration, effective payload delivery optimization, and reverse parameter
recommendation engine.
"""

from __future__ import annotations

import csv
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from algae_probe.api.wetlab import WetLabProbeInterface, _repeat_geometry_for_batch
from algae_probe.contracts import (
    CONTINUOUS_TARGET_NAMES,
    EnvironmentTargets,
    Geometry2D,
    PhysicalDesignSpec,
    TopDownObservationBatch,
)
from algae_probe.data.kinematics import compute_kinematic_features
from algae_probe.sdf_flow import (
    make_pillar_array_geometry,
    make_poiseuille_channel_geometry,
    make_taxis_guidance_field,
    make_u_bend_maze_geometry,
    make_y_bifurcation_geometry,
)
from algae_probe.evaluation.metrics import compute_maze_delivery_metrics
from video_tracker import extract_tracks_from_video

# Cap CPU threads moderately so light laptops stay cool & responsive
torch.set_num_threads(min(4, max(1, (os.cpu_count() or 2) // 2)))

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".tif", ".tiff"}
TRACK_EXTENSIONS = {".csv", ".xml"}

SPECIES_PRESETS: Dict[str, Dict[str, Any]] = {
    "chlamydomonas_wt": {
        "id": "chlamydomonas_wt",
        "name_zh": "莱茵衣藻 (C. reinhardtii 野生型)",
        "name_en": "Chlamydomonas reinhardtii (WT)",
        "cell_diam_um": 10.0,
        "cell_diam_std_um": 1.1,
        "base_speed_um_s": 95.0,
        "cargo_m50_pg": 28.0,
        "max_cargo_pg": 60.0,
        "diam_sweep_um": [8.5, 10.0, 12.0, 14.5],
        "speed_sweep_um_s": [55.0, 85.0, 115.0],
    },
    "haematococcus_motile": {
        "id": "haematococcus_motile",
        "name_zh": "雨生红球藻 (H. pluvialis 游动双鞭毛期)",
        "name_en": "Haematococcus pluvialis (Motile Zoospore)",
        "cell_diam_um": 20.0,
        "cell_diam_std_um": 3.0,
        "base_speed_um_s": 58.0,
        "cargo_m50_pg": 85.0,
        "max_cargo_pg": 160.0,
        "diam_sweep_um": [15.0, 19.0, 23.0, 28.0],
        "speed_sweep_um_s": [35.0, 58.0, 80.0],
    },
    "pyramimonas_octopus": {
        "id": "pyramimonas_octopus",
        "name_zh": "八鞭毛微藻 (P. octopus)",
        "name_en": "Pyramimonas octopus",
        "cell_diam_um": 13.5,
        "cell_diam_std_um": 1.5,
        "base_speed_um_s": 115.0,
        "cargo_m50_pg": 45.0,
        "max_cargo_pg": 90.0,
        "diam_sweep_um": [11.0, 13.5, 16.0, 19.0],
        "speed_sweep_um_s": [65.0, 95.0, 125.0],
    },
    "custom": {
        "id": "custom",
        "name_zh": "自定义微藻批次",
        "name_en": "Custom Microalgae Batch",
        "cell_diam_um": 12.0,
        "cell_diam_std_um": 1.5,
        "base_speed_um_s": 80.0,
        "cargo_m50_pg": 35.0,
        "max_cargo_pg": 80.0,
        "diam_sweep_um": [9.0, 12.0, 16.0, 22.0],
        "speed_sweep_um_s": [45.0, 75.0, 105.0],
    },
}

TARGET_META_ZH: Dict[str, Tuple[str, str]] = {
    "confinement_height_um": ("垂直通道净空高度 H", "µm"),
    "chamber_major_um": ("腔室长轴尺度 D_maj", "µm"),
    "chamber_minor_um": ("通道横向宽度 W", "µm"),
    "flow_shear_s_inv": ("局部流体剪切率 γ̇", "s⁻¹"),
    "temperature_c": ("环境绝对温度 T_env", "°C"),
}

MODE_LABELS_ZH = [
    ("straight_run", "直行游动 (Straight Run)", "#1B4965"),
    ("sharp_turn_tumble", "急转翻转 (Sharp Turn)", "#C85A32"),
    ("wall_gliding_scattering", "贴壁滑行 (Wall Gliding)", "#2A9D8F"),
    ("obstructed_stall", "受阻停滞 (Obstructed Stall)", "#D98B2B"),
]


class CargoLoadMapper:
    """
    Maps material-science payload loading `m_cargo` (pg/cell) to dimensionless
    biophysical propulsion, rotational drag, gravitational settling, and steric thickness.
    Supports both empirical multi-point wet-lab calibration and Stokes-buoyancy priors.
    """

    @staticmethod
    def fit_empirical(
        load_speed_points: List[Tuple[float, float]],
        cell_diam_um: float = 10.0,
    ) -> Dict[str, float]:
        """
        Fit monotone Hill-Stokes attenuation v(m) = v0 / (1 + (m / m50)^p) from >= 2
        measured `(cargo_load_pg, free_swimming_speed_um_s)` slide calibration points.
        """
        pts = sorted([(max(0.0, float(m)), max(0.5, float(v))) for m, v in load_speed_points], key=lambda x: x[0])
        if len(pts) < 2:
            raise ValueError("Empirical cargo calibration requires at least 2 (load_pg, speed_um_s) points.")

        v0 = pts[0][1] if pts[0][0] <= 1e-3 else max(p[1] for p in pts) * 1.08
        best_m50, best_p, best_mse = 30.0, 1.35, float("inf")
        ms = np.array([p[0] for p in pts], dtype=np.float64)
        vs = np.array([p[1] for p in pts], dtype=np.float64)

        for m50_cand in np.geomspace(2.0, max(300.0, float(ms.max()) * 3.0), 48):
            for p_cand in (0.9, 1.1, 1.3, 1.5, 1.8, 2.2):
                pred = v0 / (1.0 + np.power(ms / m50_cand, p_cand))
                mse = float(np.mean((pred - vs) ** 2))
                if mse < best_mse:
                    best_mse = mse
                    best_m50 = float(m50_cand)
                    best_p = float(p_cand)

        ss_tot = float(np.sum((vs - vs.mean()) ** 2))
        r2 = 1.0 - (best_mse * len(vs)) / max(ss_tot, 1e-6) if ss_tot > 1e-4 else 1.0
        return {
            "v0_um_s": round(float(v0), 3),
            "m50_pg": round(best_m50, 3),
            "hill_p": round(best_p, 3),
            "cell_diam_um": round(float(cell_diam_um), 2),
            "fit_rmse_um_s": round(math.sqrt(best_mse), 3),
            "fit_r2": round(float(r2), 4),
            "n_points": len(pts),
        }

    @staticmethod
    def map_load(
        cargo_load_pg: float,
        cell_diam_um: float = 10.0,
        empirical_fit: Optional[Dict[str, float]] = None,
        default_m50_pg: Optional[float] = None,
        viscosity_ratio: float = 1.0,
        cargo_density_g_cm3: float = 1.85,
    ) -> Dict[str, Any]:
        """
        Convert `cargo_load_pg` (pg/cell) and optional qualitative medium viscosity multiplier
        `viscosity_ratio` (mu / mu_water) into Module 3 physical modifiers.
        """
        m = max(0.0, float(cargo_load_pg))
        d0 = max(4.0, float(cell_diam_um))
        visc = max(0.7, float(viscosity_ratio))

        # Equivalent nanoparticle shell thickness (pg = 1e-12 g = 1 um^3 at 1 g/cm^3)
        vol_cargo_um3 = m / max(float(cargo_density_g_cm3), 0.8)
        r0 = 0.5 * d0
        # Porous biohybrid corona occupies ~2.4x solid nanoparticle volume
        r_eff = (r0 ** 3 + 2.4 * vol_cargo_um3 * (3.0 / (4.0 * math.pi))) ** (1.0 / 3.0)
        d_eff = 2.0 * r_eff

        if empirical_fit is not None and "m50_pg" in empirical_fit:
            m50 = max(1.0, float(empirical_fit["m50_pg"]))
            p_exp = max(0.5, float(empirical_fit.get("hill_p", 1.35)))
            cal_mode = "empirical_fitted"
        else:
            # Surface-area scaling: larger cells (e.g., 20 um H. pluvialis) tolerate larger pg loads
            m50 = float(default_m50_pg) if default_m50_pg is not None else (28.0 * ((d0 / 10.0) ** 1.65))
            p_exp = 1.35
            cal_mode = "analytical_stokes_prior"

        # Translational drag retention (beta_v) vs rotational drag retention (beta_omega ~ (r0/r_eff)^3)
        cargo_v_factor = 1.0 / (1.0 + (m / max(m50, 1e-3)) ** p_exp)
        visc_v_factor = 1.0 / (visc ** 0.78)  # Ciliary power-limited viscous scaling
        beta_v = max(0.06, min(1.15, cargo_v_factor * visc_v_factor))

        rot_shell_ratio = (r0 / max(r_eff, 1e-3)) ** 2.4
        beta_omega = max(0.10, min(1.15, (0.55 * cargo_v_factor + 0.45 * rot_shell_ratio) / (visc ** 0.55)))

        # Gravitational settling factor eta_sed in [0, 0.92]: excess cargo weight vs Stokes drag
        excess_density = max(0.05, float(cargo_density_g_cm3) - 1.0)
        settling_ratio = (m * (excess_density / 0.85)) / (max(m50, 1.0) * 1.15 * visc)
        sedimentation_eta = max(0.0, min(0.92, 1.0 - math.exp(-0.95 * settling_ratio)))

        # Partial eyespot shading at high surface coverage
        surface_cov = min(1.0, (vol_cargo_um3 / max(math.pi * (d0 ** 2) * 0.35, 1e-3)))
        eyespot_occlusion_eta = max(0.0, min(0.82, 0.65 * surface_cov))

        # Slight unilateral attachment asymmetry chiral bias
        chiral_bias_rad_s = 0.85 * min(1.0, m / max(m50 * 1.5, 1.0))

        return {
            "cargo_load_pg": round(m, 3),
            "base_cell_diam_um": round(d0, 2),
            "effective_diam_um": round(d_eff, 2),
            "beta_v": round(beta_v, 4),
            "beta_omega": round(beta_omega, 4),
            "speed_drop_pct": round((1.0 - beta_v) * 100.0, 1),
            "sedimentation_eta": round(sedimentation_eta, 4),
            "eyespot_occlusion_eta": round(eyespot_occlusion_eta, 4),
            "chiral_bias_rad_s": round(chiral_bias_rad_s, 4),
            "viscosity_ratio": round(visc, 2),
            "calibration_mode": cal_mode,
        }


class AlgaeProbeStudioEngine:
    """
    Stateful, thread-safe CPU inference & optimization engine backing both:
      1. The DeepSeek Harness visual `AlgaeProbe Studio` React workspace, and
      2. The 6 DeepSeek Harness Agent batch-processing tools.
    """

    def __init__(
        self,
        checkpoint_path: Optional[Path | str] = None,
        storage_dir: Optional[Path | str] = None,
    ) -> None:
        base_dir = Path(__file__).resolve().parent
        self.checkpoint_path = (
            Path(checkpoint_path)
            if checkpoint_path is not None
            else base_dir / "checkpoints" / "AlgaeProbe-WM.pt"
        )
        self.storage_dir = (
            Path(storage_dir)
            if storage_dir is not None
            else Path.home() / ".algaeprobe"
        )
        self.repo_demo_dir = Path(__file__).resolve().parent.parent / "demo_data"
        self.profiles_dir = self.storage_dir / "profiles"
        self.uploads_dir = self.storage_dir / "uploads"
        self.reports_dir = self.storage_dir / "reports"
        self.demo_dir = self.storage_dir / "demo_data"
        for d in (self.profiles_dir, self.uploads_dir, self.reports_dir, self.demo_dir):
            d.mkdir(parents=True, exist_ok=True)

        self._iface: Optional[WetLabProbeInterface] = None
        self._active_profile_id: str = "default_pretrained"
        self.last_active_ts: float = time.time()
        self.recent_events: List[Dict[str, Any]] = []
        self._ensure_demo_files()

    def touch(self) -> None:
        self.last_active_ts = time.time()

    @property
    def is_loaded(self) -> bool:
        return self._iface is not None

    def unload_if_idle(self, idle_timeout_s: float = 600.0) -> bool:
        """Release PyTorch model RAM automatically after idle timeout on low-memory laptops."""
        if self._iface is not None and (time.time() - self.last_active_ts) >= idle_timeout_s:
            self._iface = None
            self._active_profile_id = "default_pretrained"
            return True
        return False

    def _get_iface(self, profile_id: Optional[str] = None) -> WetLabProbeInterface:
        self.touch()
        req_prof = profile_id or "default_pretrained"
        if self._iface is None or req_prof != self._active_profile_id:
            self._iface = WetLabProbeInterface(self.checkpoint_path, device="cpu", cal_mode="val_full_ood")
            self._active_profile_id = "default_pretrained"
            if req_prof != "default_pretrained":
                prof_pt = self.profiles_dir / f"{req_prof}.pt"
                if prof_pt.exists():
                    state = torch.load(prof_pt, map_location="cpu", weights_only=False)
                    if "model_state_dict" in state:
                        self._iface.model.load_state_dict(state["model_state_dict"], strict=False)
                    self._active_profile_id = req_prof
        return self._iface

    def _record_event(self, kind: str, title: str, summary: Dict[str, Any]) -> None:
        evt = {
            "id": f"evt_{int(time.time() * 1000)}_{len(self.recent_events) + 1}",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "kind": kind,
            "title": title,
            "summary": summary,
        }
        self.recent_events.insert(0, evt)
        if len(self.recent_events) > 30:
            self.recent_events = self.recent_events[:30]

    def _ensure_demo_files(self) -> None:
        """Create ready-to-click realistic TrackMate CSV demo datasets (Chlamydomonas & Haematococcus)."""
        chlamy_csv = self.demo_dir / "demo_chlamydomonas_shear_channel.csv"
        haema_ctrl_csv = self.demo_dir / "demo_haematococcus_control_22C.csv"
        haema_sten_csv = self.demo_dir / "demo_haematococcus_constricted_chip.csv"
        if chlamy_csv.exists() and haema_ctrl_csv.exists() and haema_sten_csv.exists():
            return

        rng = np.random.default_rng(2026)

        def _write_sim_csv(
            path: Path,
            n_tracks: int,
            n_frames: int,
            fps: float,
            v_mean: float,
            drift_x: float,
            box_w: float,
            box_l: float,
            stall_zone_x: Optional[float] = None,
        ) -> None:
            dt = 1.0 / fps
            with open(path, "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["TRACK_ID", "FRAME", "POSITION_T", "POSITION_X", "POSITION_Y"])
                for tid in range(1, n_tracks + 1):
                    x = float(rng.uniform(-0.42 * box_l, 0.42 * box_l))
                    y = float(rng.uniform(-0.44 * box_w, 0.44 * box_w))
                    th = float(rng.uniform(-math.pi, math.pi))
                    v_indiv = max(8.0, float(v_mean * rng.uniform(0.72, 1.28)))
                    for fr in range(n_frames):
                        t_s = fr * dt
                        w.writerow([tid, fr, f"{t_s:.4f}", f"{x:.3f}", f"{y:.3f}"])
                        loc_scale = 0.16 if (stall_zone_x is not None and x > stall_zone_x) else 1.0
                        if rng.random() < 0.06:
                            th += float(rng.normal(0.0, 1.45))
                        else:
                            th += float(rng.normal(0.0, 0.22))
                        parab = max(0.15, 1.0 - (y / max(0.5 * box_w, 10.0)) ** 2)
                        x += (v_indiv * loc_scale * math.cos(th) + drift_x * parab) * dt
                        y += (v_indiv * loc_scale * math.sin(th)) * dt
                        if abs(y) > 0.48 * box_w:
                            y = math.copysign(0.48 * box_w, y)
                            th = math.copysign(0.08, -y) if math.cos(th) >= 0 else (math.pi - math.copysign(0.08, y))
                        if abs(x) > 0.48 * box_l and abs(drift_x) < 1.0:
                            x = math.copysign(0.48 * box_l, x)
                            th = math.pi - th

        # 1) Chlamydomonas in W=370 um Poiseuille shear channel
        _write_sim_csv(chlamy_csv, n_tracks=16, n_frames=100, fps=20.0, v_mean=96.0, drift_x=75.0, box_w=370.0, box_l=680.0)
        # 2) Haematococcus pluvialis free control slide (22 C)
        _write_sim_csv(haema_ctrl_csv, n_tracks=16, n_frames=100, fps=20.0, v_mean=58.0, drift_x=0.0, box_w=900.0, box_l=900.0)
        # 3) Haematococcus pluvialis entering a right-side shallow steric shelf (x > 35 um wedges)
        _write_sim_csv(
            haema_sten_csv,
            n_tracks=16,
            n_frames=100,
            fps=20.0,
            v_mean=56.0,
            drift_x=0.0,
            box_w=180.0,
            box_l=240.0,
            stall_zone_x=30.0,
        )

        # Also materialize Haematococcus 20 um biophysical sandbox folder inside repo demo_data/ if present
        if self.repo_demo_dir.exists():
            h_box = self.repo_demo_dir / "haematococcus_sandbox"
            h_box.mkdir(parents=True, exist_ok=True)
            h_ctrl = h_box / "00_haematococcus_control_22C.csv"
            h_step = h_box / "01_haematococcus_step_chip_right_stall.csv"
            h_load = h_box / "02_haematococcus_loaded_60pg_slide.csv"
            if not (h_ctrl.exists() and h_step.exists() and h_load.exists()):
                _write_sim_csv(h_ctrl, n_tracks=16, n_frames=100, fps=20.0, v_mean=58.0, drift_x=0.0, box_w=900.0, box_l=900.0)
                _write_sim_csv(h_step, n_tracks=16, n_frames=100, fps=20.0, v_mean=56.0, drift_x=0.0, box_w=180.0, box_l=240.0, stall_zone_x=30.0)
                _write_sim_csv(h_load, n_tracks=16, n_frames=100, fps=20.0, v_mean=34.0, drift_x=0.0, box_w=900.0, box_l=900.0)

    def list_presets_and_profiles(self) -> Dict[str, Any]:
        saved_profiles: List[Dict[str, Any]] = []
        for jf in sorted(self.profiles_dir.glob("*.json")):
            try:
                saved_profiles.append(json.loads(jf.read_text(encoding="utf-8")))
            except Exception:
                continue

        rd = self.repo_demo_dir
        demos: List[Dict[str, Any]] = []

        # Index 0: Real Barry 2015 Poiseuille microfluidic shear channel (or synthetic fallback)
        barry_in = rd / "real_microfluidics_csv" / "barry2015_jrsi_channel_W370_shear2p5.csv"
        barry_no = rd / "real_microfluidics_csv" / "barry2015_jrsi_noflow_control.csv"
        if barry_in.exists():
            demos.append(
                {
                    "id": "real_barry2015_shear",
                    "label": "[实测 CSV · JRSI 2015] 莱茵衣藻 370 µm 微流控剪切流道 (真值 W=370µm, γ̇=2.5 s⁻¹)",
                    "file_path": str(barry_in),
                    "control_file_path": str(barry_no) if barry_no.exists() else "",
                    "species_preset": "chlamydomonas_wt",
                    "fps": 15.0,
                    "pixel_size_um": 1.0,
                }
            )
        else:
            demos.append(
                {
                    "id": "demo_chlamydomonas_shear",
                    "label": "示例 1：莱茵衣藻 370 µm 微流控剪切流道 (CSV)",
                    "file_path": str(self.demo_dir / "demo_chlamydomonas_shear_channel.csv"),
                    "species_preset": "chlamydomonas_wt",
                    "fps": 20.0,
                    "pixel_size_um": 1.0,
                }
            )

        # Index 1: Haematococcus pluvialis 20 um step-chip spatial anomaly + control sandbox
        h_box = rd / "haematococcus_sandbox"
        h_step = h_box / "01_haematococcus_step_chip_right_stall.csv"
        h_ctrl = h_box / "00_haematococcus_control_22C.csv"
        demos.append(
            {
                "id": "sandbox_haematococcus_shelf",
                "label": "[雨生红球藻沙盒 · 20 µm] 局部受限台阶芯片右侧卡死定位 + 同批室温对照 (CSV)",
                "file_path": str(h_step if h_step.exists() else (self.demo_dir / "demo_haematococcus_constricted_chip.csv")),
                "control_file_path": str(h_ctrl if h_ctrl.exists() else (self.demo_dir / "demo_haematococcus_control_22C.csv")),
                "species_preset": "haematococcus_motile",
                "fps": 20.0,
                "pixel_size_um": 1.0,
            }
        )

        # Real open-access microscopy videos & published trajectory datasets in demo_data/
        extra_candidates = [
            {
                "id": "real_video_zhang2026_microfluidic",
                "label": "[实拍视频 MP4 · ScienceDB 2026] 4K微流控荧光流道多藻游动与底壁黏附识别 (30 fps)",
                "path": rd / "videos" / "zhang2026_microfluidic_fluorescence_30fps.mp4",
                "ctrl": None,
                "species_preset": "chlamydomonas_wt",
                "fps": 30.0,
                "pixel_size_um": 0.22,
            },
            {
                "id": "real_video_mondal2021_H10_squeezed",
                "label": "[实拍视频 MP4 · eLife 2021] 10 µm 窄缝单藻失步摇摆推进高速显微视频 (500 fps, H=10 µm)",
                "path": rd / "videos" / "mondal2021_elife_squeezed_H10um.mp4",
                "ctrl": None,
                "species_preset": "chlamydomonas_wt",
                "fps": 500.0,
                "pixel_size_um": 0.135,
            },
            {
                "id": "real_video_mondal2021_H30_free",
                "label": "[实拍视频 MP4 · eLife 2021] 10 µm 窄缝单藻同步划水受阻停滞高速视频 (500 fps, H=10 µm)",
                "path": rd / "videos" / "mondal2021_elife_free_H30um.mp4",
                "ctrl": None,
                "species_preset": "chlamydomonas_wt",
                "fps": 500.0,
                "pixel_size_um": 0.135,
            },
            {
                "id": "real_xml_bosc2026_trackmate",
                "label": "[实测 XML · Zenodo 2026] Fiji TrackMate 原生导出莱茵衣藻轨迹 (.xml, 10 fps)",
                "path": rd / "trackmate_xml" / "bosc2026_chlamydomonas_trackmate.xml",
                "ctrl": None,
                "species_preset": "chlamydomonas_wt",
                "fps": 10.0,
                "pixel_size_um": 1.5625,
            },
            {
                "id": "real_csv_mondal2021_H10",
                "label": "[实测 CSV · eLife 2021] 平行板窄缝受限标定轨迹 (真值 H=10.0 µm)",
                "path": rd / "real_microfluidics_csv" / "mondal2021_H10um_tight_squeeze.csv",
                "ctrl": None,
                "species_preset": "chlamydomonas_wt",
                "fps": 500.0,
                "pixel_size_um": 1.0,
            },
            {
                "id": "real_csv_mondal2021_H30",
                "label": "[实测 CSV · eLife 2021] 平行板自由游动标定轨迹 (真值 H=30.0 µm)",
                "path": rd / "real_microfluidics_csv" / "mondal2021_H30um_free_chamber.csv",
                "ctrl": None,
                "species_preset": "chlamydomonas_wt",
                "fps": 100.0,
                "pixel_size_um": 1.0,
            },
            {
                "id": "real_csv_cammann2021_ellipse",
                "label": "[实测 CSV · PNAS 2021] 封闭椭圆微流控腔室碰壁滑行轨迹 (真值 315×126 µm)",
                "path": rd / "real_microfluidics_csv" / "cammann2021_pnas_ellipse_315x126um.csv",
                "ctrl": None,
                "species_preset": "chlamydomonas_wt",
                "fps": 24.0,
                "pixel_size_um": 1.0,
            },
            {
                "id": "real_csv_meier2022_heatshock",
                "label": "[实测 CSV · Func.Ecol. 2022] 37.5°C 急性热休克 + 同批 25°C 对照锚定测温",
                "path": rd / "batch_thermal_experiment" / "03_sample_heatshock_37p5C.csv",
                "ctrl": rd / "batch_thermal_experiment" / "00_control_25C_room_temp.csv",
                "species_preset": "chlamydomonas_wt",
                "fps": 20.0,
                "pixel_size_um": 1.0,
            },
        ]
        for item in extra_candidates:
            if item["path"].exists():
                demos.append(
                    {
                        "id": item["id"],
                        "label": item["label"],
                        "file_path": str(item["path"]),
                        "control_file_path": str(item["ctrl"]) if (item["ctrl"] and item["ctrl"].exists()) else "",
                        "species_preset": item["species_preset"],
                        "fps": item["fps"],
                        "pixel_size_um": item["pixel_size_um"],
                    }
                )
        return {
            "species_presets": list(SPECIES_PRESETS.values()),
            "saved_profiles": saved_profiles,
            "demo_datasets": demos,
            "engine_loaded": self.is_loaded,
            "active_profile_id": self._active_profile_id,
            "recent_events": self.recent_events[:12],
        }

    def ingest_file(
        self,
        file_path: Path | str,
        fps: float = 20.0,
        pixel_size_um: float = 1.0,
        cell_diam_um: float = 10.0,
        imaging_mode: str = "auto",
        known_width_um: Optional[float] = None,
        known_major_um: Optional[float] = None,
    ) -> Tuple[TopDownObservationBatch, Dict[str, Any]]:
        """Load either a microscopy video (.mp4/.avi/.tif) or standard trajectory file (.csv/.xml)."""
        p = Path(file_path).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"Input file not found: {p}")

        ext = p.suffix.lower()
        video_meta: Optional[Dict[str, Any]] = None
        track_file = p
        eff_px_size = float(pixel_size_um)
        eff_fps = float(fps)

        if ext in VIDEO_EXTENSIONS:
            out_csv = self.uploads_dir / f"{p.stem}_extracted_tracks.csv"
            vt = extract_tracks_from_video(
                video_path=p,
                output_csv_path=out_csv,
                pixel_size_um=float(pixel_size_um),
                fps_override=(float(fps) if fps > 0 else None),
                cell_diam_um=float(cell_diam_um),
                imaging_mode=imaging_mode,
            )
            track_file = vt.csv_path
            eff_px_size = 1.0  # Already converted to micrometers in extracted CSV
            eff_fps = vt.native_fps
            video_meta = {
                "extracted_csv_path": str(vt.csv_path),
                "num_tracks_extracted": vt.num_tracks,
                "num_frames_processed": vt.num_frames_processed,
                "native_fps": round(vt.native_fps, 2),
                "container_fps": round(vt.container_fps, 2),
                "resolution_px": [vt.frame_width_px, vt.frame_height_px],
                "pixel_size_um": float(pixel_size_um),
                "mean_speed_um_s": round(vt.mean_speed_um_s, 2),
                "recommended_brightness_gain": float(vt.recommended_brightness_gain),
                "preview_png_base64": vt.preview_png_base64,
                "_raw_frame_tracks": vt.raw_frame_tracks,
                "_fallback_frames_b64": vt.fallback_frames_b64,
                "_fallback_frame_indices": vt.fallback_frame_indices,
            }
        elif ext not in TRACK_EXTENSIONS:
            raise ValueError(f"Unsupported file extension '{ext}'. Upload .mp4/.avi/.tif video or .csv/.xml tracks.")

        known_geom: Optional[Geometry2D] = None
        if known_width_um is not None and known_width_um > 0:
            w_half = 0.5 * float(known_width_um)
            if known_major_um is not None and known_major_um >= known_width_um:
                l_half = 0.5 * float(known_major_um)
                known_geom = Geometry2D(
                    geom_type="elliptical_chamber",
                    center_axes=torch.tensor([[0.0, 0.0, l_half, w_half]], dtype=torch.float32),
                    geom_type_ids=torch.tensor([3], dtype=torch.long),
                )
            else:
                known_geom = Geometry2D(
                    geom_type="channel_walls",
                    bounds_xy=torch.tensor([[-500.0, -w_half, 500.0, w_half]], dtype=torch.float32),
                    geom_type_ids=torch.tensor([1], dtype=torch.long),
                )

        obs = WetLabProbeInterface.from_csv_or_trackmate(
            path=track_file,
            fps=eff_fps,
            pixel_size_um=eff_px_size,
            max_trajs_per_set=16,
            geometry=known_geom,
        )
        n_chunks, n_slots, t_len, _ = obs.positions.shape
        n_valid_trajs = int(obs.traj_mask.sum().item())
        meta = {
            "source_file": str(p),
            "track_file": str(track_file),
            "is_video": ext in VIDEO_EXTENSIONS,
            "num_valid_segments": n_valid_trajs,
            "num_fov_chunks": n_chunks,
            "window_steps_20hz": t_len,
            "video_tracking": video_meta,
        }
        return obs, meta

    def calibrate_batch(
        self,
        profile_name: str,
        file_path: Path | str,
        species_preset: str = "haematococcus_motile",
        fps: float = 20.0,
        pixel_size_um: float = 1.0,
        cell_diam_um: Optional[float] = None,
        known_height_um: Optional[float] = None,
        known_width_um: Optional[float] = None,
        known_major_um: Optional[float] = None,
        known_shear_s_inv: Optional[float] = 0.0,
        known_temperature_c: Optional[float] = 22.0,
        empirical_cargo_points: Optional[List[Tuple[float, float]]] = None,
        lora_steps: int = 25,
    ) -> Dict[str, Any]:
        """
        Rapid 8-48 track calibration for a new batch (e.g., new Haematococcus pluvialis culture):
          1. Extracts empirical baseline swimming speed & chirality on the control sample;
          2. Runs 6,141-parameter coupled LoRA (`adapt_few_shot`) on CPU (~1 s);
          3. Fits optional multi-load cargo attenuation points `[(load_pg, speed_um_s), ...]`;
          4. Persists the named profile to `~/.algaeprobe/profiles/` for 1-click reuse.
        """
        t0 = time.perf_counter()
        preset = SPECIES_PRESETS.get(species_preset, SPECIES_PRESETS["custom"])
        d_cell = float(cell_diam_um) if (cell_diam_um is not None and cell_diam_um > 0) else float(preset["cell_diam_um"])

        iface = WetLabProbeInterface(self.checkpoint_path, device="cpu", cal_mode="val_full_ood")
        obs, ingest_meta = self.ingest_file(
            file_path=file_path,
            fps=fps,
            pixel_size_um=pixel_size_um,
            cell_diam_um=d_cell,
            known_width_um=known_width_um,
            known_major_um=known_major_um,
        )

        # Compute empirical free-swimming speed of this new batch
        eff_mask = obs.mask & obs.traj_mask.unsqueeze(-1)
        kin = compute_kinematic_features(obs)
        valid_speeds = (kin[..., 0] * 100.0)[eff_mask]
        measured_mean_speed = float(valid_speeds.mean().item()) if valid_speeds.numel() > 0 else float(preset["base_speed_um_s"])

        # Construct EnvironmentTargets for measured calibration axes
        B = obs.positions.shape[0]
        raw_vals = [
            known_height_um,
            known_major_um,
            known_width_um,
            known_shear_s_inv,
            known_temperature_c,
        ]
        cont_norm = torch.zeros((B, 5), dtype=torch.float32)
        cont_mask = torch.zeros((B, 5), dtype=torch.bool)
        for k, val in enumerate(raw_vals):
            if val is not None and math.isfinite(float(val)):
                norm_v = (float(val) - float(iface.target_mean[k].item())) / max(float(iface.target_std[k].item()), 1e-6)
                cont_norm[:, k] = norm_v
                cont_mask[:, k] = True

        lora_report: Dict[str, Any] = {"adapted_param_count": 0, "init_loss": 0.0, "final_loss": 0.0}
        if bool(cont_mask.any().item()) and int(lora_steps) > 0:
            has_flow = (known_shear_s_inv or 0.0) > 0.2
            conf_cls = 5 if (known_width_um and has_flow) else (6 if not known_width_um else -1)
            disc_t = {
                "confinement_regime": torch.full((B,), conf_cls, dtype=torch.long),
                "flow_regime": torch.full((B,), (1 if has_flow else 0), dtype=torch.long),
                "stimulus_regime": torch.full((B,), -1, dtype=torch.long),
            }
            targets = EnvironmentTargets(
                cont_targets=cont_norm,
                cont_mask=cont_mask,
                disc_targets=disc_t,
                dataset_names=[species_preset] * B,
                condition_names=[profile_name] * B,
            )
            lora_report = iface.adapt_few_shot(obs, targets, steps=int(lora_steps), full_finetune=False)

        cargo_fit: Optional[Dict[str, Any]] = None
        if empirical_cargo_points and len(empirical_cargo_points) >= 2:
            cargo_fit = CargoLoadMapper.fit_empirical(empirical_cargo_points, cell_diam_um=d_cell)

        safe_slug = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in profile_name.strip())
        if not safe_slug:
            safe_slug = f"batch_{int(time.time())}"
        profile_id = f"{safe_slug}_{int(time.time()) % 100000}"

        torch.save(
            {"model_state_dict": iface.model.state_dict()},
            self.profiles_dir / f"{profile_id}.pt",
        )
        # Copy reference CSV into profile dir for control-anchored probing
        ref_track_src = Path(ingest_meta["track_file"])
        ref_track_dst = self.profiles_dir / f"{profile_id}_control_tracks.csv"
        if ref_track_src.exists() and ref_track_src.suffix.lower() == ".csv":
            ref_track_dst.write_bytes(ref_track_src.read_bytes())

        prof_record = {
            "profile_id": profile_id,
            "profile_name": profile_name,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "species_preset": species_preset,
            "cell_diam_um": round(d_cell, 2),
            "measured_base_speed_um_s": round(measured_mean_speed, 2),
            "num_calibration_segments": ingest_meta["num_valid_segments"],
            "control_tracks_path": str(ref_track_dst) if ref_track_dst.exists() else str(ref_track_src),
            "lora_adapted_params": lora_report["adapted_param_count"],
            "lora_init_loss": round(lora_report["init_loss"], 4),
            "lora_final_loss": round(lora_report["final_loss"], 4),
            "empirical_cargo_fit": cargo_fit,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
        (self.profiles_dir / f"{profile_id}.json").write_text(
            json.dumps(prof_record, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self._iface = iface
        self._active_profile_id = profile_id
        self._record_event("calibrate_batch", f"批次快速校准: {profile_name}", prof_record)
        return prof_record

    def _score_video_frame_tracks(
        self,
        iface: WetLabProbeInterface,
        video_path: Path,
        raw_tracks: List[Dict[str, Any]],
        container_fps: float,
        physical_fps: float,
        width_px: int,
        height_px: int,
        pixel_size_um: float,
        num_frames: int,
        recommended_brightness_gain: float = 1.0,
        fallback_frames_b64: Optional[List[str]] = None,
        fallback_frame_indices: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        """Run neural Module 1 switching perception on frame-exact video tracks for side-by-side comparison."""
        ext = video_path.suffix.lower()
        is_html5 = ext in {".mp4", ".webm", ".mov"}
        if not raw_tracks:
            return {
                "has_original_video": True,
                "video_path": str(video_path),
                "video_name": video_path.name,
                "is_html5_video": is_html5,
                "container_fps": round(container_fps, 3),
                "physical_fps": round(physical_fps, 3),
                "num_frames": int(num_frames),
                "width_px": int(width_px),
                "height_px": int(height_px),
                "pixel_size_um": float(pixel_size_um),
                "recommended_brightness_gain": float(recommended_brightness_gain),
                "tracks": [],
                "fallback_frames_b64": fallback_frames_b64,
                "fallback_frame_indices": fallback_frame_indices,
            }

        n_tr = len(raw_tracks)
        l_max = max(len(t["frames"]) for t in raw_tracks)
        pos_t = torch.zeros((1, n_tr, l_max, 2), dtype=torch.float32)
        tim_t = torch.zeros((1, n_tr, l_max), dtype=torch.float32)
        msk_t = torch.zeros((1, n_tr, l_max), dtype=torch.bool)
        tmsk_t = torch.ones((1, n_tr), dtype=torch.bool)

        for i, trk in enumerate(raw_tracks):
            L = len(trk["frames"])
            pos_t[0, i, :L] = torch.tensor(trk["xy_um"], dtype=torch.float32)
            tim_t[0, i, :L] = torch.tensor(trk["times_s"], dtype=torch.float32)
            if L < l_max:
                tim_t[0, i, L:] = float(trk["times_s"][-1]) + 0.05 * torch.arange(1, l_max - L + 1, dtype=torch.float32)
            msk_t[0, i, :L] = True

        vid_obs = TopDownObservationBatch(
            positions=pos_t,
            times=tim_t,
            mask=msk_t,
            traj_mask=tmsk_t,
        )
        with torch.no_grad():
            x_kv = compute_kinematic_features(vid_obs)
            p_vid = iface.model.perception(x_kv, mask=msk_t)
            speeds_v = (x_kv[0, :, :, 0] * 100.0).cpu().numpy()
            modes_v = p_vid.mode_probs[0].argmax(dim=-1).cpu().numpy()

        overlay_tracks: List[Dict[str, Any]] = []
        for i, trk in enumerate(raw_tracks):
            L = len(trk["frames"])
            dom_m = int(np.bincount(modes_v[i, :L], minlength=4).argmax())
            pts_compact = [
                [
                    int(trk["frames"][k]),
                    float(trk["xy_px"][k][0]),
                    float(trk["xy_px"][k][1]),
                    round(float(speeds_v[i, k]), 1),
                    int(modes_v[i, k]),
                ]
                for k in range(L)
            ]
            overlay_tracks.append(
                {
                    "id": int(trk["track_id"]),
                    "radius_px": float(trk.get("radius_px", 10.0)),
                    "dominant_mode": dom_m,
                    "points": pts_compact,
                }
            )

        return {
            "has_original_video": True,
            "video_path": str(video_path),
            "video_name": video_path.name,
            "is_html5_video": is_html5,
            "container_fps": round(container_fps, 3),
            "physical_fps": round(physical_fps, 3),
            "num_frames": int(num_frames),
            "width_px": int(width_px),
            "height_px": int(height_px),
            "pixel_size_um": float(pixel_size_um),
            "recommended_brightness_gain": float(recommended_brightness_gain),
            "tracks": overlay_tracks,
            "fallback_frames_b64": fallback_frames_b64,
            "fallback_frame_indices": fallback_frame_indices,
        }

    def analyze_sample(
        self,
        file_path: Path | str,
        control_file_path: Optional[Path | str] = None,
        video_file_path: Optional[Path | str] = None,
        profile_id: Optional[str] = None,
        species_preset: str = "chlamydomonas_wt",
        fps: float = 20.0,
        pixel_size_um: float = 1.0,
        cell_diam_um: Optional[float] = None,
        cargo_load_pg: float = 0.0,
        known_width_um: Optional[float] = None,
        known_major_um: Optional[float] = None,
        grid_size: int = 5,
    ) -> Dict[str, Any]:
        """
        Comprehensive single-sample analysis:
          1. Video/trajectory ingestion & kinematic quality audit;
          2. Global microenvironment probing + 90% Split-Conformal CI + Physical Observability O_k;
          3. 4-mode motility switching analysis & (speed, angular_rate) phase distribution;
          4. (G x G) local microenvironment spatial distribution & anomaly map.
        """
        t0 = time.perf_counter()
        preset = SPECIES_PRESETS.get(species_preset, SPECIES_PRESETS["custom"])
        d_cell = float(cell_diam_um) if (cell_diam_um is not None and cell_diam_um > 0) else float(preset["cell_diam_um"])

        prof_meta: Optional[Dict[str, Any]] = None
        if profile_id and profile_id != "default_pretrained":
            pf = self.profiles_dir / f"{profile_id}.json"
            if pf.exists():
                prof_meta = json.loads(pf.read_text(encoding="utf-8"))
                if cell_diam_um is None:
                    d_cell = float(prof_meta.get("cell_diam_um", d_cell))
                if not control_file_path and prof_meta.get("control_tracks_path"):
                    cand_ctrl = Path(prof_meta["control_tracks_path"])
                    if cand_ctrl.exists():
                        control_file_path = cand_ctrl

        iface = self._get_iface(profile_id)
        obs, ingest_meta = self.ingest_file(
            file_path=file_path,
            fps=fps,
            pixel_size_um=pixel_size_um,
            cell_diam_um=d_cell,
            known_width_um=known_width_um,
            known_major_um=known_major_um,
        )

        has_known_geom = obs.geometry is not None
        anchor_summary: Optional[Dict[str, Any]] = None

        # Extract 4-mode switching posteriors, phase space points, and probe output in one pass
        with torch.no_grad():
            p_out, probe_out, x_kin, obs_ctx = iface.model.probe_context(
                obs, known_geometry=(True if has_known_geom else None)
            )
            eff_m = obs_ctx.mask & obs_ctx.traj_mask.unsqueeze(-1)
            m_probs = p_out.mode_probs[eff_m]  # [N_active_frames, 4]
            mode_fracs = m_probs.mean(dim=0).cpu().numpy().tolist() if m_probs.numel() > 0 else [0.25, 0.25, 0.25, 0.25]

            speeds_all = (x_kin[..., 0] * 100.0)[eff_m].cpu().numpy()
            omegas_all = (x_kin[..., 5].abs() * 10.0)[eff_m].cpu().numpy()
            modes_arg = p_out.mode_probs.argmax(dim=-1)[eff_m].cpu().numpy()

        if control_file_path:
            obs_ctrl, _ = self.ingest_file(
                file_path=control_file_path,
                fps=fps,
                pixel_size_um=pixel_size_um,
                cell_diam_um=d_cell,
            )
            ref_res = iface.infer_with_reference(obs, obs_ctrl)
            dec = ref_res["anchored"]
            anchor_summary = {
                "control_anchored": True,
                "control_file": str(control_file_path),
                "estimated_speed_retention_beta_v": round(float(ref_res["beta_v_est"]), 3),
                "estimated_turn_retention_beta_omega": round(float(ref_res["beta_omega_est"]), 3),
                "chiral_omega_rad_s": round(float(ref_res["anchor_info"]["omega_chiral_rad_s"]), 3),
            }
        else:
            dec = iface._decode_probe_summary(probe_out, obs_ctx.traj_mask)

        # Subsample up to 240 phase-space scatter points for snappy frontend rendering
        phase_points: List[Dict[str, Any]] = []
        if len(speeds_all) > 0:
            step_p = max(1, len(speeds_all) // 220)
            for idx_p in range(0, len(speeds_all), step_p):
                phase_points.append(
                    {
                        "speed_um_s": round(float(speeds_all[idx_p]), 2),
                        "omega_rad_s": round(float(omegas_all[idx_p]), 2),
                        "mode": int(modes_arg[idx_p]),
                    }
                )

        # Extract up to 28 2D trajectory polylines with dominant mode
        trajs_2d: List[Dict[str, Any]] = []
        pos_np = obs_ctx.positions.cpu().numpy()
        msk_np = obs_ctx.mask.cpu().numpy()
        tmsk_np = obs_ctx.traj_mask.cpu().numpy()
        mp_np = p_out.mode_probs.cpu().numpy()
        for b_i in range(pos_np.shape[0]):
            for n_i in range(pos_np.shape[1]):
                if not tmsk_np[b_i, n_i] or len(trajs_2d) >= 28:
                    continue
                vi = np.where(msk_np[b_i, n_i])[0]
                if len(vi) < 4:
                    continue
                pts = pos_np[b_i, n_i, vi]
                dom_m = int(mp_np[b_i, n_i, vi].mean(axis=0).argmax())
                step_t = max(1, len(pts) // 50)
                trajs_2d.append(
                    {
                        "id": len(trajs_2d) + 1,
                        "dominant_mode": dom_m,
                        "xy": [[round(float(xy[0]), 2), round(float(xy[1]), 2)] for xy in pts[::step_t]],
                    }
                )

        # Scale dimensionless vertical clearance prediction when species d_cell != 10 um
        d_ratio = d_cell / 10.0
        env_table: List[Dict[str, Any]] = []
        for t_key in CONTINUOUS_TARGET_NAMES:
            c_item = dec["continuous"][t_key]
            lbl_zh, unit = TARGET_META_ZH[t_key]
            val_mean = float(c_item["mean"]) if c_item["mean"] is not None else None
            ci_lo, ci_hi = c_item["uncertainty_interval"]
            if t_key == "confinement_height_um" and abs(d_ratio - 1.0) > 0.05:
                # Rescale via dimensionless steric clearance kappa_H = (H - d_cell)/d_cell
                raw_h = float(c_item["raw_estimate"])
                val_mean = raw_h * d_ratio
                chw = float(c_item.get("conformal_halfwidth_90", c_item["std"] * 1.645)) * d_ratio
                ci_lo = max(0.5 * d_cell, val_mean - chw)
                ci_hi = val_mean + chw

            obs_idx = float(c_item["identifiability_index"])
            in_sc = bool(c_item["in_scope"])
            status_code = str(c_item.get("scope_status", "certified_in_scope"))
            if in_sc:
                note_zh = "物理可辨识（已通过门控认证）"
                if t_key == "confinement_height_um" and (val_mean or 0.0) >= 2.6 * d_cell:
                    note_zh = f"体相无挤压饱和区 (H ≥ {2.6 * d_cell:.0f} µm，上下壁面无显著阻尼)"
            else:
                if t_key == "temperature_c":
                    v_shift = dec.get("unanchored_vigor_shift_index")
                    vs_txt = f"活力偏移指数 Δν = {v_shift:+.2f}" if v_shift is not None else "慢速简并态"
                    note_zh = f"未提供同批室温对照，拒绝盲猜温度（改报 {vs_txt}）"
                elif t_key == "chamber_major_um":
                    note_zh = "开放流道/无侧壁边界，流向长度无界（自动弃权）"
                elif t_key == "chamber_minor_um":
                    note_zh = "未检测到侧壁碰撞约束（开放视野自动弃权）"
                else:
                    note_zh = f"超出物理可辨识域 ({status_code})"

            if t_key == "flow_shear_s_inv":
                if val_mean is not None:
                    val_mean = max(0.0, val_mean)
                ci_lo = max(0.0, float(ci_lo))
                ci_hi = max(ci_lo, float(ci_hi))
            elif t_key == "temperature_c":
                ci_lo = max(2.0, float(ci_lo))
                ci_hi = min(50.0, max(ci_lo, float(ci_hi)))
            elif t_key in ("chamber_major_um", "chamber_minor_um", "confinement_height_um"):
                ci_lo = max(4.0, float(ci_lo))
                ci_hi = max(ci_lo, float(ci_hi))

            env_table.append(
                {
                    "key": t_key,
                    "label_zh": lbl_zh,
                    "unit": unit,
                    "mean": round(val_mean, 2) if (val_mean is not None and in_sc) else None,
                    "raw_estimate": round(float(c_item["raw_estimate"]) * (d_ratio if t_key == "confinement_height_um" else 1.0), 2),
                    "ci90": [round(float(ci_lo), 2), round(float(ci_hi), 2)] if (ci_lo is not None and in_sc) else None,
                    "observability_score": round(obs_idx, 3),
                    "in_scope": in_sc,
                    "note_zh": note_zh,
                }
            )

        # Local Spatial Distribution & Anomaly Heatmap (G x G)
        g_n = max(3, min(8, int(grid_size)))
        sf = iface.infer_spatial_field(obs, grid_shape=(g_n, g_n), min_frames_per_patch=6)
        bounds = sf["grid_bounds_xy"].numpy().tolist()  # [xmin, ymin, xmax, ymax]
        cm_grid = sf["cont_mean_field"].numpy()  # [G_y, G_x, 5]
        cov_grid = sf["patch_coverage"].numpy()  # [G_y, G_x]
        flow_grid = sf["flow_prob_field"].numpy()  # [G_y, G_x]

        # Compute empirical local speed & stall fraction per spatial cell for direct anomaly detection
        x0, y0, x1, y1 = bounds
        gx_edges = np.linspace(x0, x1, g_n + 1)
        gy_edges = np.linspace(y0, y1, g_n + 1)
        loc_speed_grid = np.zeros((g_n, g_n), dtype=np.float64)
        loc_stall_grid = np.zeros((g_n, g_n), dtype=np.float64)

        pts_flat = obs_ctx.positions[eff_m].cpu().numpy()
        sp_flat = speeds_all
        stall_flat = p_out.mode_probs[..., 3][eff_m].cpu().numpy()
        if len(pts_flat) > 0:
            ix = np.clip(np.digitize(pts_flat[:, 0], gx_edges) - 1, 0, g_n - 1)
            iy = np.clip(np.digitize(pts_flat[:, 1], gy_edges) - 1, 0, g_n - 1)
            global_med_sp = max(float(np.median(sp_flat)), 5.0)
            for r_i in range(g_n):
                for c_i in range(g_n):
                    cell_sel = (iy == r_i) & (ix == c_i)
                    if np.any(cell_sel):
                        loc_speed_grid[r_i, c_i] = float(np.mean(sp_flat[cell_sel]))
                        loc_stall_grid[r_i, c_i] = float(np.mean(stall_flat[cell_sel]))
                    else:
                        loc_speed_grid[r_i, c_i] = global_med_sp
                        loc_stall_grid[r_i, c_i] = 0.0

        anomalies: List[Dict[str, Any]] = []
        med_sp_fov = max(float(np.median(speeds_all)) if len(speeds_all) > 0 else 40.0, 5.0)
        for r_i in range(g_n):
            for c_i in range(g_n):
                if cov_grid[r_i, c_i] < 0.015:
                    continue
                cx = 0.5 * (gx_edges[c_i] + gx_edges[c_i + 1])
                cy = 0.5 * (gy_edges[r_i] + gy_edges[r_i + 1])
                st_val = float(loc_stall_grid[r_i, c_i])
                sp_val = float(loc_speed_grid[r_i, c_i])
                sh_val = max(0.0, float(cm_grid[r_i, c_i, 3]))
                h_val = float(cm_grid[r_i, c_i, 0]) * d_ratio
                if st_val >= 0.38 or sp_val <= 0.48 * med_sp_fov:
                    anomalies.append(
                        {
                            "grid_rc": [r_i, c_i],
                            "center_xy_um": [round(cx, 1), round(cy, 1)],
                            "type": "steric_or_adhesion_stall",
                            "severity": round(min(1.0, max(st_val, 1.0 - sp_val / med_sp_fov)), 2),
                            "description_zh": f"区域 ({cx:.0f}, {cy:.0f}) µm 检测到局部受阻降速/滞留异常（局部均速 {sp_val:.1f} µm/s，停滞概率 {st_val*100:.0f}%，等效净空 H≈{h_val:.1f} µm）",
                        }
                    )
                elif sh_val >= 1.6:
                    anomalies.append(
                        {
                            "grid_rc": [r_i, c_i],
                            "center_xy_um": [round(cx, 1), round(cy, 1)],
                            "type": "high_shear_zone",
                            "severity": round(min(1.0, sh_val / 3.5), 2),
                            "description_zh": f"区域 ({cx:.0f}, {cy:.0f}) µm 存在高剪切冲刷（局部 γ̇≈{sh_val:.2f} s⁻¹）",
                        }
                    )
        anomalies.sort(key=lambda a: a["severity"], reverse=True)

        cargo_info = CargoLoadMapper.map_load(
            cargo_load_pg=cargo_load_pg,
            cell_diam_um=d_cell,
            empirical_fit=(prof_meta.get("empirical_cargo_fit") if prof_meta else None),
            default_m50_pg=float(preset["cargo_m50_pg"]),
        )

        # Build Side-by-Side Original Video vs. AI 4-Mode Motion Comparison payload
        vt_meta = ingest_meta.get("video_tracking")
        raw_v_tracks = vt_meta.pop("_raw_frame_tracks", None) if isinstance(vt_meta, dict) else None
        fb_b64 = vt_meta.pop("_fallback_frames_b64", None) if isinstance(vt_meta, dict) else None
        fb_idx = vt_meta.pop("_fallback_frame_indices", None) if isinstance(vt_meta, dict) else None

        video_comparison: Dict[str, Any]
        if ingest_meta.get("is_video") and isinstance(vt_meta, dict) and raw_v_tracks is not None:
            video_comparison = self._score_video_frame_tracks(
                iface=iface,
                video_path=Path(ingest_meta["source_file"]),
                raw_tracks=raw_v_tracks,
                container_fps=float(vt_meta.get("container_fps", vt_meta["native_fps"])),
                physical_fps=float(vt_meta["native_fps"]),
                width_px=int(vt_meta["resolution_px"][0]),
                height_px=int(vt_meta["resolution_px"][1]),
                pixel_size_um=float(vt_meta.get("pixel_size_um", pixel_size_um)),
                num_frames=int(vt_meta["num_frames_processed"]),
                recommended_brightness_gain=float(vt_meta.get("recommended_brightness_gain", 1.0)),
                fallback_frames_b64=fb_b64,
                fallback_frame_indices=fb_idx,
            )
        elif video_file_path and Path(video_file_path).expanduser().exists():
            vp_comp = Path(video_file_path).expanduser().resolve()
            vt_comp = extract_tracks_from_video(
                video_path=vp_comp,
                output_csv_path=self.uploads_dir / f"{vp_comp.stem}_companion_tracks.csv",
                pixel_size_um=float(pixel_size_um),
                fps_override=(float(fps) if fps > 0 else None),
                cell_diam_um=float(d_cell),
            )
            video_comparison = self._score_video_frame_tracks(
                iface=iface,
                video_path=vp_comp,
                raw_tracks=vt_comp.raw_frame_tracks,
                container_fps=vt_comp.container_fps,
                physical_fps=vt_comp.native_fps,
                width_px=vt_comp.frame_width_px,
                height_px=vt_comp.frame_height_px,
                pixel_size_um=float(pixel_size_um),
                num_frames=vt_comp.num_frames_processed,
                recommended_brightness_gain=vt_comp.recommended_brightness_gain,
                fallback_frames_b64=vt_comp.fallback_frames_b64,
                fallback_frame_indices=vt_comp.fallback_frame_indices,
            )
        else:
            # Synchronized dual-canvas kinematic trajectory replay for CSV/XML files without raw video
            sp_np = (x_kin[..., 0] * 100.0).cpu().numpy()
            md_np = mp_np.argmax(axis=-1)
            replay_tracks: List[Dict[str, Any]] = []
            max_step_rep = 0
            for b_i in range(pos_np.shape[0]):
                for n_i in range(pos_np.shape[1]):
                    if not tmsk_np[b_i, n_i] or len(replay_tracks) >= 36:
                        continue
                    vi = np.where(msk_np[b_i, n_i])[0]
                    if len(vi) < 4:
                        continue
                    max_step_rep = max(max_step_rep, int(vi[-1]) + 1)
                    dom_m = int(mp_np[b_i, n_i, vi].mean(axis=0).argmax())
                    replay_tracks.append(
                        {
                            "id": len(replay_tracks) + 1,
                            "dominant_mode": dom_m,
                            "points": [
                                [
                                    int(k),
                                    round(float(pos_np[b_i, n_i, k, 0]), 2),
                                    round(float(pos_np[b_i, n_i, k, 1]), 2),
                                    round(float(sp_np[b_i, n_i, k]), 1),
                                    int(md_np[b_i, n_i, k]),
                                ]
                                for k in vi
                            ],
                        }
                    )
            video_comparison = {
                "has_original_video": False,
                "kinematic_replay": {
                    "bounds_xy_um": [round(float(b), 1) for b in bounds],
                    "num_steps": max(max_step_rep, 1),
                    "dt_s": 0.05,
                    "tracks": replay_tracks,
                },
            }

        result = {
            "ingest": ingest_meta,
            "species_preset": species_preset,
            "cell_diam_um": round(d_cell, 2),
            "cargo_mapping": cargo_info,
            "reference_anchor": anchor_summary,
            "video_comparison": video_comparison,
            "kinematics_summary": {
                "mean_speed_um_s": round(float(np.mean(speeds_all)) if len(speeds_all) > 0 else 0.0, 2),
                "std_speed_um_s": round(float(np.std(speeds_all)) if len(speeds_all) > 0 else 0.0, 2),
                "mean_angular_speed_rad_s": round(float(np.mean(omegas_all)) if len(omegas_all) > 0 else 0.0, 2),
                "mode_fractions": [
                    {
                        "key": MODE_LABELS_ZH[i][0],
                        "label_zh": MODE_LABELS_ZH[i][1],
                        "color": MODE_LABELS_ZH[i][2],
                        "fraction": round(float(mode_fracs[i]), 4),
                        "percent": round(float(mode_fracs[i]) * 100.0, 1),
                    }
                    for i in range(4)
                ],
                "phase_scatter": phase_points,
                "trajectories_2d": trajs_2d,
            },
            "environment_probing": env_table,
            "discrete_regimes": {
                k: {
                    "predicted_class": v["pred_label"],
                    "confidence": round(float(max(v["probs"].values())), 3),
                }
                for k, v in dec["discrete"].items()
            },
            "spatial_map": {
                "grid_size": g_n,
                "bounds_xy_um": [round(float(b), 1) for b in bounds],
                "local_speed_um_s": np.round(loc_speed_grid, 2).tolist(),
                "stall_fraction": np.round(loc_stall_grid, 3).tolist(),
                "height_um": np.round(cm_grid[..., 0] * d_ratio, 2).tolist(),
                "shear_s_inv": np.round(np.maximum(cm_grid[..., 3], 0.0), 3).tolist(),
                "flow_prob": np.round(flow_grid, 3).tolist(),
                "coverage": np.round(cov_grid, 3).tolist(),
                "anomalies": anomalies[:6],
            },
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
        self._record_event(
            "analyze_sample",
            f"样品分析: {Path(file_path).name}",
            {
                "file": Path(file_path).name,
                "mean_speed_um_s": result["kinematics_summary"]["mean_speed_um_s"],
                "n_anomalies": len(anomalies),
                "elapsed_ms": result["elapsed_ms"],
            },
        )
        return result

    def _build_chip_geometry(
        self,
        chip_template: str = "straight_stenosis",
        channel_height_um: float = 25.0,
        stenosis_height_um: Optional[float] = None,
        channel_width_um: float = 120.0,
        optical_mode: str = "none",  # "none" | "single_led" | "zone_relay" | "dual_angle"
    ) -> Tuple[Geometry2D, Dict[str, Any]]:
        """Build 2.5D CAD microfluidic chip geometry for delivery & parameter optimization."""
        h_main = max(6.0, float(channel_height_um))
        w_main = max(25.0, float(channel_width_um))

        if chip_template == "u_bend":
            inc_tx = optical_mode != "none"
            t_mode = "optical_switched_waypoints" if optical_mode in ("zone_relay", "dual_angle") else "optical_raycast"
            geom = make_u_bend_maze_geometry(include_taxis=inc_tx, taxis_mode=t_mode, channel_height_um=h_main)
        elif chip_template == "y_bifurcation":
            xs_y = np.linspace(0.0, 420.0, 96, dtype=np.float32)[None, :]
            ys_y = np.linspace(-130.0, 130.0, 72, dtype=np.float32)[:, None]
            h_bot = float(stenosis_height_um) if stenosis_height_um is not None else max(10.0, 0.45 * h_main)
            y_asym_h = np.where((xs_y > 0.36 * 420.0) & (ys_y < 0.0), h_bot, h_main).astype(np.float32)
            geom = make_y_bifurcation_geometry(
                include_taxis=(optical_mode != "none"),
                channel_height_um=y_asym_h,
                nx=96,
                ny=72,
            )
        elif chip_template == "micropillar_array":
            g1 = make_pillar_array_geometry(
                include_taxis=(optical_mode != "none"),
                taxis_mode="optical_raycast",
                channel_height_um=h_main,
            )
            if optical_mode in ("dual_angle", "zone_relay"):
                fl_np = g1.sdf_grid[0, 0].numpy() > 0.0
                b_tup = tuple(float(x) for x in g1.sdf_bounds_xy[0].tolist())
                ex_m = next(iter(g1.target_exit_masks.values()))[0, 0].numpy().astype(bool)
                t_dual = make_taxis_guidance_field(fl_np, ex_m, b_tup, mode="optical_raycast", source_xy=(436.0, 86.0)) + make_taxis_guidance_field(
                    fl_np, ex_m, b_tup, mode="optical_raycast", source_xy=(436.0, -86.0)
                )
                tn = torch.linalg.norm(t_dual, dim=1, keepdim=True).clamp(min=1e-6)
                geom = Geometry2D(
                    geom_type=g1.geom_type,
                    sdf_grid=g1.sdf_grid,
                    sdf_bounds_xy=g1.sdf_bounds_xy,
                    flow_field_grid=g1.flow_field_grid,
                    taxis_field_grid=torch.where(tn > 1.0, t_dual / tn, t_dual),
                    target_exit_masks=g1.target_exit_masks,
                    height_grid_um=g1.height_grid_um,
                )
            else:
                geom = g1
        else:
            # Straight or stepped-stenosis microchannel of custom width W and height H(x)
            length_um = 360.0
            nx, ny = 96, 64
            xs = np.linspace(0.0, length_um, nx, dtype=np.float32)[None, :]
            h_ridge = float(stenosis_height_um) if (stenosis_height_um is not None and stenosis_height_um > 0) else h_main
            h_grid = np.where((xs >= 0.35 * length_um) & (xs <= 0.68 * length_um), h_ridge, h_main)
            h_grid_2d = np.broadcast_to(h_grid, (ny, nx)).astype(np.float32).copy()
            geom = make_poiseuille_channel_geometry(
                length_um=length_um,
                width_um=w_main,
                include_taxis=(optical_mode != "none"),
                taxis_mode="optical_raycast",
                channel_height_um=h_grid_2d,
                nx=nx,
                ny=ny,
            )

        # Extract compact wall contour & bounds for frontend canvas rendering
        assert geom.sdf_grid is not None and geom.sdf_bounds_xy is not None
        sdf_np = geom.sdf_grid[0, 0].cpu().numpy()
        b_xy = geom.sdf_bounds_xy[0].cpu().numpy().tolist()
        geom_vis = {
            "chip_template": chip_template,
            "bounds_xy_um": [round(float(v), 1) for v in b_xy],
            "sdf_mask_downsampled": (sdf_np[::2, ::2] > 0.0).astype(int).tolist(),
        }
        return geom, geom_vis

    @torch.no_grad()
    def predict_cargo_delivery(
        self,
        species_preset: str = "chlamydomonas_wt",
        profile_id: Optional[str] = None,
        source_file_path: Optional[Path | str] = None,
        cell_diam_um: Optional[float] = None,
        base_speed_um_s: Optional[float] = None,
        injected_cell_count: int = 10000,
        max_cargo_load_pg: Optional[float] = None,
        num_load_points: int = 9,
        empirical_cargo_points: Optional[List[Tuple[float, float]]] = None,
        chip_template: str = "straight_stenosis",
        channel_height_um: float = 22.0,
        stenosis_height_um: Optional[float] = 15.0,
        channel_width_um: float = 120.0,
        flow_shear_s_inv: float = 0.0,
        temperature_c: float = 22.0,
        optical_mode: str = "single_led",
        viscosity_ratio: float = 1.0,
        horizon_s: float = 20.0,
        num_virtual_swimmers: int = 24,
    ) -> Dict[str, Any]:
        """
        Vectorized single-pass 20 s CAD rollout across K cargo load levels `m_cargo in [0, m_max]`.
        Computes the inverted-U material design trade-off curve:
            D_eff(m_cargo) = N_inj * m_cargo * P_arrival(m_cargo)
        in ~1 second on a pure-CPU laptop.
        """
        t0 = time.perf_counter()
        preset = SPECIES_PRESETS.get(species_preset, SPECIES_PRESETS["custom"])
        prof_meta: Optional[Dict[str, Any]] = None
        if profile_id and profile_id != "default_pretrained":
            pf = self.profiles_dir / f"{profile_id}.json"
            if pf.exists():
                prof_meta = json.loads(pf.read_text(encoding="utf-8"))

        d_cell = float(cell_diam_um) if (cell_diam_um is not None and cell_diam_um > 0) else float(
            prof_meta["cell_diam_um"] if (prof_meta and "cell_diam_um" in prof_meta) else preset["cell_diam_um"]
        )
        v0 = float(base_speed_um_s) if (base_speed_um_s is not None and base_speed_um_s > 0) else float(
            prof_meta["measured_base_speed_um_s"]
            if (prof_meta and "measured_base_speed_um_s" in prof_meta)
            else preset["base_speed_um_s"]
        )
        m_max = float(max_cargo_load_pg) if (max_cargo_load_pg is not None and max_cargo_load_pg > 0) else float(preset["max_cargo_pg"])

        emp_fit: Optional[Dict[str, Any]] = None
        if empirical_cargo_points and len(empirical_cargo_points) >= 2:
            emp_fit = CargoLoadMapper.fit_empirical(empirical_cargo_points, cell_diam_um=d_cell)
        elif prof_meta and prof_meta.get("empirical_cargo_fit"):
            emp_fit = prof_meta["empirical_cargo_fit"]

        iface = self._get_iface(profile_id)
        geom_1, geom_vis = self._build_chip_geometry(
            chip_template=chip_template,
            channel_height_um=channel_height_um,
            stenosis_height_um=stenosis_height_um,
            channel_width_um=channel_width_um,
            optical_mode=optical_mode,
        )

        K = max(5, min(15, int(num_load_points)))
        loads = np.linspace(0.0, m_max, K)
        mapped = [
            CargoLoadMapper.map_load(
                cargo_load_pg=float(ld),
                cell_diam_um=d_cell,
                empirical_fit=emp_fit,
                default_m50_pg=float(preset["cargo_m50_pg"]),
                viscosity_ratio=viscosity_ratio,
            )
            for ld in loads
        ]

        # Note: WorldModel internal WT reference is 10.0 um; scale effective cell diameter relative to 10 um
        # while rescaling channel height proportionally if needed, OR feed true d_eff directly into c_phys!
        # PhysicalDesignSpec.cell_diam_mean_um feeds compute_dimensionless_clearance_kappa_h(H, d_cell) directly!
        d_eff_t = torch.tensor([m["effective_diam_um"] for m in mapped], dtype=torch.float32)
        beta_v_t = torch.tensor([m["beta_v"] * (v0 / 95.0) for m in mapped], dtype=torch.float32)
        beta_w_t = torch.tensor([m["beta_omega"] for m in mapped], dtype=torch.float32)
        sed_t = torch.tensor([m["sedimentation_eta"] for m in mapped], dtype=torch.float32)
        occ_t = torch.tensor([m["eyespot_occlusion_eta"] for m in mapped], dtype=torch.float32)
        chir_t = torch.tensor([m["chiral_bias_rad_s"] for m in mapped], dtype=torch.float32)

        geom_b = _repeat_geometry_for_batch(geom_1, K)
        assert geom_b is not None
        ps_b = PhysicalDesignSpec(
            height_um=torch.full((K,), float(channel_height_um), dtype=torch.float32),
            height_grid_um=geom_b.height_grid_um,
            temperature_c=torch.full((K,), float(temperature_c), dtype=torch.float32),
            flow_shear_s_inv=torch.full((K,), float(flow_shear_s_inv), dtype=torch.float32),
            cell_diam_mean_um=d_eff_t,
            cell_diam_std_um=float(preset["cell_diam_std_um"]),
            sedimentation_eta=sed_t,
            eyespot_occlusion_eta=occ_t,
        )

        z_batch_src: Optional[torch.Tensor] = None
        z_traits_src: Optional[torch.Tensor] = None
        if source_file_path:
            obs_src, _ = self.ingest_file(source_file_path, cell_diam_um=d_cell)
            _, p_src, _, obs_c = iface.model.probe_context(obs_src)
            zb_1, _, _, _ = iface.model.world_model.extract_source_benign_priors(
                positions_ctx=obs_c.positions[:1],
                mask_ctx=obs_c.mask[:1],
                z_trait=p_src.z_trait[:1],
                traj_mask=obs_c.traj_mask[:1],
                dt=iface.model.dt,
                z_env=p_src.z_env[:1],
            )
            z_batch_src = zb_1.expand(K, -1).clone()

        if z_batch_src is None:
            z_batch_src = torch.zeros((K, 4), dtype=torch.float32)

        h_steps = max(40, min(600, int(round(float(horizon_s) / 0.05))))
        M = max(12, min(48, int(num_virtual_swimmers)))
        carrier_u = float(flow_shear_s_inv) * float(channel_height_um) / 6.0 if flow_shear_s_inv > 0 else 0.0

        ro = iface.model.world_model.dream_from_design(
            geometry=geom_b,
            phys_spec=ps_b,
            z_batch=z_batch_src,
            z_trait_samples=z_traits_src,
            horizon_steps=h_steps,
            num_virtual_algae=M,
            dt=0.05,
            seed=42,
            inlet_spawn=True,
            carrier_flow_speed_um_s=carrier_u,
            cargo_speed_scale=beta_v_t,
            cargo_turn_scale=beta_w_t,
            cargo_chiral_bias_rad_s=chir_t,
        )

        # Compute per-load arrival, trapping, and effective delivered payload D_eff = N_inj * m * P_arr
        curve: List[Dict[str, Any]] = []
        n_inj = max(1, int(injected_cell_count))
        pos_all = ro.sampled_positions if ro.sampled_positions is not None else ro.pred_positions.unsqueeze(1)
        logits_all = ro.pred_mode_logits.unsqueeze(1) if ro.pred_mode_logits.ndim == 4 else ro.pred_mode_logits

        for k in range(K):
            g_1 = _repeat_geometry_for_batch(geom_1, 1)
            assert g_1 is not None
            mm = compute_maze_delivery_metrics(
                sampled_positions=pos_all[k : k + 1],
                geometry=g_1,
                sampled_mode_logits=logits_all[k : k + 1],
                dt=0.05,
            )
            p_arr = float(mm["overall_arrival_rate"])
            p_trap = float(mm.get("persistent_trapping_rate", mm["trapping_rate"]))
            p_avoid = float(mm.get("transient_avoidance_rate", 0.0))
            m_pg = float(loads[k])
            delivered_pg = n_inj * m_pg * p_arr
            curve.append(
                {
                    "cargo_load_pg": round(m_pg, 2),
                    "effective_diam_um": mapped[k]["effective_diam_um"],
                    "predicted_free_speed_um_s": round(v0 * mapped[k]["beta_v"], 1),
                    "speed_drop_pct": mapped[k]["speed_drop_pct"],
                    "sedimentation_eta": mapped[k]["sedimentation_eta"],
                    "arrival_rate_pct": round(p_arr * 100.0, 2),
                    "persistent_trap_pct": round(p_trap * 100.0, 2),
                    "transient_avoidance_pct": round(p_avoid * 100.0, 2),
                    "effective_delivery_pg": round(delivered_pg, 1),
                    "effective_delivery_ng": round(delivered_pg / 1000.0, 3),
                }
            )

        best_idx = int(np.argmax([c["effective_delivery_pg"] for c in curve]))
        peak = curve[best_idx]
        safe_loads = [
            c["cargo_load_pg"]
            for c in curve
            if c["effective_delivery_pg"] >= 0.82 * max(peak["effective_delivery_pg"], 1e-6)
            and c["persistent_trap_pct"] <= 35.0
        ]
        safe_window = [min(safe_loads), max(safe_loads)] if safe_loads else [peak["cargo_load_pg"], peak["cargo_load_pg"]]

        # Extract sample rollout polylines at unloaded (0), optimal (best_idx), and overloaded (K-1)
        rollout_previews: Dict[str, List[List[List[float]]]] = {}
        pred_pos_np = ro.pred_positions.cpu().numpy()  # [K, M, T, 2]
        step_vis = max(1, h_steps // 60)
        for tag, idx_k in (("unloaded", 0), ("optimal", best_idx), ("overloaded", K - 1)):
            rollout_previews[tag] = [
                [[round(float(pt[0]), 1), round(float(pt[1]), 1)] for pt in pred_pos_np[idx_k, m_i, ::step_vis]]
                for m_i in range(min(8, M))
            ]

        res = {
            "species_preset": species_preset,
            "base_cell_diam_um": round(d_cell, 2),
            "base_speed_um_s": round(v0, 1),
            "injected_cell_count": n_inj,
            "horizon_s": float(horizon_s),
            "calibration_mode": mapped[0]["calibration_mode"],
            "empirical_cargo_fit": emp_fit,
            "scientific_scope_notice": "仅预测微流控通道内的物理输运有效到达剂量 D_eff = N_inj · m_cargo · P_arr，不包含体内药物释放与细胞药代动力学。",
            "optimal_design": {
                "optimal_cargo_load_pg": peak["cargo_load_pg"],
                "safe_load_window_pg": safe_window,
                "max_effective_delivery_ng": peak["effective_delivery_ng"],
                "arrival_rate_at_optimum_pct": peak["arrival_rate_pct"],
                "persistent_trap_at_optimum_pct": peak["persistent_trap_pct"],
                "speed_drop_at_optimum_pct": peak["speed_drop_pct"],
            },
            "tradeoff_curve": curve,
            "geometry_preview": geom_vis,
            "rollout_trajectories": rollout_previews,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
        self._record_event(
            "predict_cargo_delivery",
            f"有效递送量预测 ({chip_template})",
            {
                "optimal_cargo_pg": peak["cargo_load_pg"],
                "max_delivery_ng": peak["effective_delivery_ng"],
                "arrival_pct": peak["arrival_rate_pct"],
                "elapsed_ms": res["elapsed_ms"],
            },
        )
        return res

    @torch.no_grad()
    def recommend_swimmer_params(
        self,
        target_height_um: float = 20.0,
        target_width_um: float = 100.0,
        target_shear_s_inv: float = 0.5,
        target_temperature_c: float = 22.0,
        chip_template: str = "straight_stenosis",
        optical_mode: str = "single_led",
        species_preset: str = "haematococcus_motile",
        viscosity_ratio: float = 1.0,
        injected_cell_count: int = 10000,
        diam_candidates_um: Optional[List[float]] = None,
        speed_candidates_um_s: Optional[List[float]] = None,
        cargo_candidates_pg: Optional[List[float]] = None,
    ) -> Dict[str, Any]:
        """
        Target-Environment Reverse Parameter Recommendation:
        Evaluates a 3D candidate grid `(cell_diam_um, base_speed_um_s, cargo_load_pg)` in ONE
        vectorized batch CPU rollout (~1.8 s), returning the Pareto frontier and plain-Chinese
        experimental material design prescriptions.
        """
        t0 = time.perf_counter()
        preset = SPECIES_PRESETS.get(species_preset, SPECIES_PRESETS["custom"])
        diams = [float(x) for x in (diam_candidates_um or preset["diam_sweep_um"])]
        speeds = [float(x) for x in (speed_candidates_um_s or preset["speed_sweep_um_s"])]
        m_max = float(preset["max_cargo_pg"])
        cargos = [float(x) for x in (cargo_candidates_pg or np.linspace(0.15 * m_max, 0.85 * m_max, 4).round(1).tolist())]

        iface = self._get_iface()
        geom_1, _ = self._build_chip_geometry(
            chip_template=chip_template,
            channel_height_um=max(float(target_height_um) * 1.35, float(target_height_um) + 6.0),
            stenosis_height_um=float(target_height_um),
            channel_width_um=float(target_width_um),
            optical_mode=optical_mode,
        )

        combos: List[Dict[str, Any]] = []
        for d_val in diams:
            for v_val in speeds:
                for m_val in cargos:
                    mp = CargoLoadMapper.map_load(
                        cargo_load_pg=m_val,
                        cell_diam_um=d_val,
                        default_m50_pg=float(preset["cargo_m50_pg"]) * ((d_val / float(preset["cell_diam_um"])) ** 1.5),
                        viscosity_ratio=viscosity_ratio,
                    )
                    combos.append({"d_cell": d_val, "v0": v_val, "m_cargo": m_val, "mapped": mp})

        B = len(combos)
        geom_b = _repeat_geometry_for_batch(geom_1, B)
        assert geom_b is not None

        ps_b = PhysicalDesignSpec(
            height_um=torch.full((B,), float(target_height_um), dtype=torch.float32),
            height_grid_um=geom_b.height_grid_um,
            temperature_c=torch.full((B,), float(target_temperature_c), dtype=torch.float32),
            flow_shear_s_inv=torch.full((B,), float(target_shear_s_inv), dtype=torch.float32),
            cell_diam_mean_um=torch.tensor([c["mapped"]["effective_diam_um"] for c in combos], dtype=torch.float32),
            cell_diam_std_um=0.8,
            sedimentation_eta=torch.tensor([c["mapped"]["sedimentation_eta"] for c in combos], dtype=torch.float32),
            eyespot_occlusion_eta=torch.tensor([c["mapped"]["eyespot_occlusion_eta"] for c in combos], dtype=torch.float32),
        )
        beta_v_t = torch.tensor([c["mapped"]["beta_v"] * (c["v0"] / 95.0) for c in combos], dtype=torch.float32)
        beta_w_t = torch.tensor([c["mapped"]["beta_omega"] for c in combos], dtype=torch.float32)
        carrier_u = float(target_shear_s_inv) * float(target_height_um) / 6.0 if target_shear_s_inv > 0 else 0.0

        ro = iface.model.world_model.dream_from_design(
            geometry=geom_b,
            phys_spec=ps_b,
            z_batch=torch.zeros((B, 4), dtype=torch.float32),
            horizon_steps=320,  # 16 s rapid screening horizon
            num_virtual_algae=16,
            dt=0.05,
            seed=42,
            inlet_spawn=True,
            carrier_flow_speed_um_s=carrier_u,
            cargo_speed_scale=beta_v_t,
            cargo_turn_scale=beta_w_t,
        )

        pos_all = ro.sampled_positions if ro.sampled_positions is not None else ro.pred_positions.unsqueeze(1)
        logits_all = ro.pred_mode_logits.unsqueeze(1) if ro.pred_mode_logits.ndim == 4 else ro.pred_mode_logits
        g_single = _repeat_geometry_for_batch(geom_1, 1)
        assert g_single is not None

        evaluated: List[Dict[str, Any]] = []
        for idx, c in enumerate(combos):
            mm = compute_maze_delivery_metrics(
                sampled_positions=pos_all[idx : idx + 1],
                geometry=g_single,
                sampled_mode_logits=logits_all[idx : idx + 1],
                dt=0.05,
            )
            p_arr = float(mm["overall_arrival_rate"])
            p_trap = float(mm.get("persistent_trapping_rate", mm["trapping_rate"]))
            deliv_ng = (injected_cell_count * c["m_cargo"] * p_arr) / 1000.0
            score = deliv_ng * (1.0 - 0.55 * p_trap)
            evaluated.append(
                {
                    "cell_diam_um": c["d_cell"],
                    "effective_diam_um": c["mapped"]["effective_diam_um"],
                    "base_speed_um_s": c["v0"],
                    "cargo_load_pg": c["m_cargo"],
                    "speed_drop_pct": c["mapped"]["speed_drop_pct"],
                    "arrival_rate_pct": round(p_arr * 100.0, 1),
                    "persistent_trap_pct": round(p_trap * 100.0, 1),
                    "effective_delivery_ng": round(deliv_ng, 3),
                    "composite_score": round(score, 4),
                }
            )

        evaluated.sort(key=lambda r: (r["composite_score"], r["arrival_rate_pct"]), reverse=True)
        top_rec = evaluated[0]

        # Pareto frontier on (effective_delivery_ng ↑, persistent_trap_pct ↓)
        pareto: List[Dict[str, Any]] = []
        for cand in evaluated:
            dominated = any(
                (other["effective_delivery_ng"] >= cand["effective_delivery_ng"] and other["persistent_trap_pct"] <= cand["persistent_trap_pct"])
                and (other["effective_delivery_ng"] > cand["effective_delivery_ng"] or other["persistent_trap_pct"] < cand["persistent_trap_pct"])
                for other in evaluated
            )
            if not dominated:
                pareto.append(cand)

        viable = [e for e in evaluated if e["arrival_rate_pct"] >= max(25.0, 0.6 * top_rec["arrival_rate_pct"]) and e["persistent_trap_pct"] <= 35.0]
        max_safe_diam = max((e["cell_diam_um"] for e in viable), default=min(diams))
        min_req_speed = min((e["base_speed_um_s"] for e in viable), default=max(speeds))

        # 2D heatmap slice (diam x cargo) at middle/recommended speed for UI plotting
        mid_speed = top_rec["base_speed_um_s"]
        heatmap_delivery = []
        for d_v in diams:
            row_vals = []
            for m_v in cargos:
                match = next(
                    (e for e in evaluated if abs(e["cell_diam_um"] - d_v) < 1e-3 and abs(e["base_speed_um_s"] - mid_speed) < 1e-3 and abs(e["cargo_load_pg"] - m_v) < 1e-3),
                    None,
                )
                row_vals.append(match["effective_delivery_ng"] if match else 0.0)
            heatmap_delivery.append(row_vals)

        visc_note = (
            f"（含等效介质黏度倍率 μ/μ_w = {viscosity_ratio:.1f}× 的定性阻力修正；如需黏弹性非牛顿精确建模请补充流变标定视频）"
            if abs(viscosity_ratio - 1.0) > 0.05
            else ""
        )
        advice_zh = (
            f"针对目标环境（最小高度 H = {target_height_um:.1f} µm, 宽度 W = {target_width_um:.0f} µm, 剪切率 γ̇ = {target_shear_s_inv:.2f} s⁻¹）{visc_note}："
            f"建议筛选微藻裸粒径 ≤ {max_safe_diam:.1f} µm（挂药后等效总粒径 < {0.82 * target_height_um:.1f} µm 以避免机械挤压卡死），"
            f"同批自由游动基准速度 ≥ {min_req_speed:.0f} µm/s；"
            f"推荐单藻负载量约 {top_rec['cargo_load_pg']:.1f} pg/cell（对应挂药降速约 {top_rec['speed_drop_pct']:.0f}%），"
            f"预计目标区到达率 {top_rec['arrival_rate_pct']:.1f}%、持久卡死率 {top_rec['persistent_trap_pct']:.1f}%、有效递送剂量 {top_rec['effective_delivery_ng']:.2f} ng。"
        )

        out = {
            "target_environment": {
                "height_um": target_height_um,
                "width_um": target_width_um,
                "shear_s_inv": target_shear_s_inv,
                "temperature_c": target_temperature_c,
                "chip_template": chip_template,
                "optical_mode": optical_mode,
                "viscosity_ratio_qualitative": viscosity_ratio,
            },
            "recommended_thresholds": {
                "max_safe_cell_diam_um": max_safe_diam,
                "min_required_base_speed_um_s": min_req_speed,
                "optimal_cargo_load_pg": top_rec["cargo_load_pg"],
                "max_tolerable_speed_drop_pct": top_rec["speed_drop_pct"],
                "expected_arrival_rate_pct": top_rec["arrival_rate_pct"],
                "expected_persistent_trap_pct": top_rec["persistent_trap_pct"],
                "expected_effective_delivery_ng": top_rec["effective_delivery_ng"],
            },
            "recommendation_text_zh": advice_zh,
            "top_candidates": evaluated[:8],
            "pareto_frontier": pareto[:10],
            "heatmap_2d": {
                "fixed_speed_um_s": mid_speed,
                "diam_axis_um": diams,
                "cargo_axis_pg": cargos,
                "effective_delivery_ng": heatmap_delivery,
            },
            "num_combinations_evaluated": B,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
        self._record_event(
            "recommend_params",
            f"反向推荐参数 (H={target_height_um}µm)",
            {
                "max_safe_diam_um": max_safe_diam,
                "optimal_cargo_pg": top_rec["cargo_load_pg"],
                "expected_delivery_ng": top_rec["effective_delivery_ng"],
                "elapsed_ms": out["elapsed_ms"],
            },
        )
        return out

    def batch_analyze_folder(
        self,
        folder_path: Path | str,
        control_file_name: Optional[str] = None,
        species_preset: str = "haematococcus_motile",
        profile_id: Optional[str] = None,
        fps: float = 20.0,
        pixel_size_um: float = 1.0,
        cell_diam_um: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Batch-process an entire folder of microscopy videos (.mp4/.avi/.tif) and trajectory
        files (.csv/.xml), writing a clean CSV summary table and Markdown report for wet-lab teams.
        """
        t0 = time.perf_counter()
        fdir = Path(folder_path).expanduser().resolve()
        if not fdir.exists() or not fdir.is_dir():
            raise FileNotFoundError(f"Folder does not exist: {fdir}")

        all_files = sorted(
            [
                p
                for p in fdir.iterdir()
                if p.is_file()
                and p.suffix.lower() in (VIDEO_EXTENSIONS | TRACK_EXTENSIONS)
                and not p.name.endswith("_extracted_tracks.csv")
                and not p.name.startswith("algaeprobe_batch_")
            ]
        )
        if not all_files:
            raise ValueError(f"No video or trajectory files (.mp4/.avi/.tif/.csv/.xml) found in {fdir}")

        ctrl_path: Optional[Path] = None
        if control_file_name:
            cand = fdir / control_file_name
            if cand.exists():
                ctrl_path = cand
        else:
            for p in all_files:
                low = p.stem.lower()
                if "control" in low or "ctrl" in low or "对照" in low:
                    ctrl_path = p
                    break

        rows: List[Dict[str, Any]] = []
        for fpath in all_files:
            is_ctrl = ctrl_path is not None and fpath.resolve() == ctrl_path.resolve()
            res = self.analyze_sample(
                file_path=fpath,
                control_file_path=(None if is_ctrl else ctrl_path),
                profile_id=profile_id,
                species_preset=species_preset,
                fps=fps,
                pixel_size_um=pixel_size_um,
                cell_diam_um=cell_diam_um,
            )
            env_map = {item["key"]: item for item in res["environment_probing"]}
            modes_map = {m["key"]: m["percent"] for m in res["kinematics_summary"]["mode_fractions"]}
            rows.append(
                {
                    "file_name": fpath.name,
                    "is_control": is_ctrl,
                    "num_segments": res["ingest"]["num_valid_segments"],
                    "mean_speed_um_s": res["kinematics_summary"]["mean_speed_um_s"],
                    "run_pct": modes_map.get("straight_run", 0.0),
                    "tumble_pct": modes_map.get("sharp_turn_tumble", 0.0),
                    "wall_glide_pct": modes_map.get("wall_gliding_scattering", 0.0),
                    "stall_pct": modes_map.get("obstructed_stall", 0.0),
                    "height_um": env_map["confinement_height_um"]["mean"],
                    "height_ci90": env_map["confinement_height_um"]["ci90"],
                    "width_um": env_map["chamber_minor_um"]["mean"],
                    "width_ci90": env_map["chamber_minor_um"]["ci90"],
                    "shear_s_inv": env_map["flow_shear_s_inv"]["mean"],
                    "temperature_c": env_map["temperature_c"]["mean"],
                    "n_spatial_anomalies": len(res["spatial_map"]["anomalies"]),
                    "top_anomaly": (
                        res["spatial_map"]["anomalies"][0]["description_zh"]
                        if res["spatial_map"]["anomalies"]
                        else "无显著局部异常"
                    ),
                }
            )

        out_csv = fdir / "algaeprobe_batch_summary.csv"
        out_md = fdir / "algaeprobe_batch_report.md"
        with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        md_lines = [
            f"# AlgaeProbe 微藻实验批量分析报告 (`{fdir.name}`)",
            "",
            f"- **处理文件数**: {len(rows)} · **微藻预设**: `{species_preset}` · **同批对照文件**: `{ctrl_path.name if ctrl_path else '未指定'}`",
            f"- **导出 CSV 汇总表**: `{out_csv}`",
            "",
            "| 文件名 | 轨迹段数 | 均速 (µm/s) | 直行 % | 停滞 % | 反演高度 H (µm) | 反演宽度 W (µm) | 剪切率 (s⁻¹) | 温度 (°C) | 局部异常诊断 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        for r in rows:
            h_txt = f"{r['height_um']} {r['height_ci90']}" if r["height_um"] is not None else "弃权"
            w_txt = f"{r['width_um']} {r['width_ci90']}" if r["width_um"] is not None else "开放无侧壁"
            t_txt = f"{r['temperature_c']}" if r["temperature_c"] is not None else "需同批对照"
            md_lines.append(
                f"| `{r['file_name']}` | {r['num_segments']} | {r['mean_speed_um_s']} | {r['run_pct']} | {r['stall_pct']} | {h_txt} | {w_txt} | {r['shear_s_inv']} | {t_txt} | {r['top_anomaly']} |"
            )
        out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

        batch_out = {
            "folder_path": str(fdir),
            "num_files_processed": len(rows),
            "control_file_used": str(ctrl_path) if ctrl_path else None,
            "summary_csv_path": str(out_csv),
            "report_markdown_path": str(out_md),
            "rows": rows,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
        self._record_event(
            "batch_folder",
            f"批量分析文件夹: {fdir.name} ({len(rows)} 个文件)",
            {
                "num_files": len(rows),
                "summary_csv": str(out_csv),
                "elapsed_ms": batch_out["elapsed_ms"],
            },
        )
        return batch_out
