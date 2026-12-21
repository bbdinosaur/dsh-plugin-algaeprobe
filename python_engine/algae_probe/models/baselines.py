"""Baseline models B1..B4, Confined-Ciliary-ABP (B3b), and MeanPool+Ebreak (A3b) for AlgaeProbe-WM."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import KFold, cross_val_predict

from algae_probe.contracts import (
    CONTINUOUS_TARGET_NAMES,
    DEFAULT_CELL_DIAM_UM,
    DEFAULT_ROOM_TEMP_C,
    DISCRETE_TASKS,
    UNCONFINED_HEIGHT_UM,
    Geometry2D,
    PerceptionOutput,
    PhysicalDesignSpec,
    ProbeOutput,
    RolloutOutput,
    TopDownObservationBatch,
    _resolve_grid_bounds,
    _sample_grid_field,
    query_local_height_um,
)
from algae_probe.data.kinematics import compute_kinematic_features
from algae_probe.data.schema import H_STEPS, OBS_STEPS
from algae_probe.models.algae_probe_wm import AlgaeProbeWM
from algae_probe.models.calibration import PostHocCalibrator, VALID_CAL_MODES
from algae_probe.models.probe import (
    CONT_STD_FLOOR,
    _masked_median_set,
    _masked_moments_and_max,
    compute_e_break,
    compute_se2_trajectory_descriptors,
)
from algae_probe.models.world_model import (
    _repeat_geometry_batch,
    apply_ciliary_wall_interaction,
    evaluate_carrier_flow_field_um_s,
    infer_spatial_grid_bounds,
    sample_initial_positions_in_geometry,
)


def _compute_spatial_density_and_rates(
    pred_pos: torch.Tensor,  # [B, N, H, 2]
    pred_mode_logits: torch.Tensor,  # [B, N, H, 4]
    traj_mask: torch.Tensor,  # [B, N]
    geometry: Optional[Geometry2D] = None,
    grid_size: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute spatial density [B, G, G], passage_rate [B, 1], trapping_rate [B, 1]."""
    B, N, H, _ = pred_pos.shape
    device = pred_pos.device
    dtype = pred_pos.dtype

    mode_probs = F.softmax(pred_mode_logits, dim=-1)
    q_start = max(0, int(0.75 * H))
    tail_stall = mode_probs[:, :, q_start:, 3].mean(dim=-1)  # [B, N]

    tail_k = min(10, H - 1)
    if tail_k > 0:
        tail_disp = torch.norm(pred_pos[:, :, -1, :] - pred_pos[:, :, -1 - tail_k, :], dim=-1)
    else:
        tail_disp = torch.zeros((B, N), device=device, dtype=dtype)

    trapped = ((tail_stall > 0.5) | (tail_disp < 5.0)) & traj_mask
    n_valid = traj_mask.to(dtype).sum(dim=1).clamp(min=1.0)
    trapping_rate = (trapped.to(dtype).sum(dim=1) / n_valid).unsqueeze(-1)

    if geometry is not None and geometry.target_exit_masks:
        flat_pts = pred_pos.reshape(B, N * H, 2)
        has_grid_b = (geometry.sdf_bounds_xy is not None) or (geometry.bounds_xy is not None)
        ex_bounds = (
            _resolve_grid_bounds(geometry, B, device, dtype)
            if has_grid_b
            else infer_spatial_grid_bounds(pred_pos, geometry=geometry)
        )
        reached = torch.zeros((B, N), device=device, dtype=torch.bool)
        for ex_t in geometry.target_exit_masks.values():
            ex_dev = ex_t.to(device=device, dtype=dtype)
            if ex_dev.shape[0] == 1 and B > 1:
                ex_dev = ex_dev.expand(B, *ex_dev.shape[1:])
            if ex_dev.ndim == 4:
                hits = (_sample_grid_field(ex_dev, flat_pts, ex_bounds)[..., 0].view(B, N, H) > 0.5).any(dim=-1)
                reached |= hits
            elif ex_dev.ndim == 2 and ex_dev.shape[1] == 4:
                bx0, by0, bx1, by1 = (
                    ex_dev[:, 0:1, None],
                    ex_dev[:, 1:2, None],
                    ex_dev[:, 2:3, None],
                    ex_dev[:, 3:4, None],
                )
                hits = (
                    (pred_pos[..., 0] >= bx0)
                    & (pred_pos[..., 0] <= bx1)
                    & (pred_pos[..., 1] >= by0)
                    & (pred_pos[..., 1] <= by1)
                ).any(dim=-1)
                reached |= hits
        passed = (~trapped) & traj_mask & reached
    elif geometry is not None and geometry.geom_type == "channel_walls" and geometry.bounds_xy is not None:
        bxy = geometry.bounds_xy.to(device=device, dtype=dtype)
        if bxy.shape[0] == 1 and B > 1:
            bxy = bxy.expand(B, 4)
        x_min = bxy[:, 0:1]
        x_max = bxy[:, 2:3]
        thresh_x = x_min + 0.75 * (x_max - x_min)
        passed = ((~trapped) & traj_mask & (pred_pos[:, :, :, 0].max(dim=-1).values >= thresh_x))
    else:
        if (
            geometry is not None
            and geometry.geom_type in ("circular_chamber", "elliptical_chamber")
            and geometry.center_axes is not None
        ):
            ca = geometry.center_axes.to(device=device, dtype=dtype)
            if ca.shape[0] == 1 and B > 1:
                ca = ca.expand(B, 4)
            l_ref = torch.minimum(ca[:, 2:3], ca[:, 3:4])
        elif geometry is not None and geometry.geom_type == "sdf_mask":
            b_sdf = infer_spatial_grid_bounds(pred_pos, geometry=geometry)
            l_ref = (0.25 * torch.minimum(b_sdf[:, 2:3] - b_sdf[:, 0:1], b_sdf[:, 3:4] - b_sdf[:, 1:2])).clamp(min=1.0)
        else:
            l_ref = torch.full((B, 1), 50.0, device=device, dtype=dtype)
        net_disp = torch.norm(pred_pos[:, :, -1, :] - pred_pos[:, :, 0, :], dim=-1)
        passed = (~trapped) & traj_mask & (net_disp >= 0.35 * l_ref)

    passage_rate = (passed.to(dtype).sum(dim=1) / n_valid).unsqueeze(-1)

    # 2D spatial occupancy histogram on [B, grid_size, grid_size]
    densities = torch.zeros((B, grid_size, grid_size), device=device, dtype=dtype)
    fixed_bounds = (
        infer_spatial_grid_bounds(pred_pos, geometry=geometry).detach().cpu().numpy()
        if geometry is not None and geometry.geom_type == "sdf_mask"
        else None
    )
    pos_np = pred_pos.detach().cpu().numpy()
    tm_np = traj_mask.detach().cpu().numpy()
    for b in range(B):
        pts = pos_np[b][tm_np[b]].reshape(-1, 2)
        if len(pts) == 0:
            densities[b] = 1.0 / float(grid_size * grid_size)
            continue
        if fixed_bounds is not None:
            lo = fixed_bounds[b, :2]
            hi = fixed_bounds[b, 2:]
        else:
            lo = pts.min(axis=0) - 1.0
            hi = pts.max(axis=0) + 1.0
        hist, _, _ = np.histogram2d(
            pts[:, 1], pts[:, 0], bins=grid_size, range=[[lo[1], hi[1]], [lo[0], hi[0]]]
        )
        s = float(hist.sum())
        if s > 0:
            hist = hist / s
        else:
            hist[:] = 1.0 / float(grid_size * grid_size)
        densities[b] = torch.from_numpy(hist).to(device=device, dtype=dtype)

    return densities, passage_rate, trapping_rate


def _get_last_valid_state(
    positions: torch.Tensor,  # [B, N, T, 2]
    times: torch.Tensor,  # [B, N, T]
    mask: torch.Tensor,  # [B, N, T]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return last valid position [B, N, 2], last disp [B, N, 2], heading theta [B, N], and dt [B, N]."""
    B, N, T, _ = positions.shape
    device, dtype = positions.device, positions.dtype
    t_idx = torch.arange(T, device=device).view(1, 1, T).expand(B, N, T)
    masked_idx = torch.where(mask, t_idx, torch.full_like(t_idx, -1))
    last_idx = masked_idx.max(dim=-1).values.clamp(min=0)  # [B, N]
    prev_idx = (last_idx - 1).clamp(min=0)

    b_idx = torch.arange(B, device=device).view(B, 1).expand(B, N)
    n_idx = torch.arange(N, device=device).view(1, N).expand(B, N)

    r_last = positions[b_idx, n_idx, last_idx]  # [B, N, 2]
    r_prev = positions[b_idx, n_idx, prev_idx]
    has_prev = mask[b_idx, n_idx, prev_idx] & (last_idx > 0)
    disp = torch.where(has_prev.unsqueeze(-1), r_last - r_prev, torch.zeros_like(r_last))
    theta_last = torch.atan2(disp[..., 1], disp[..., 0])
    dt_last = (times[b_idx, n_idx, last_idx] - times[b_idx, n_idx, prev_idx]).clamp(min=0.02)
    return r_last, disp, theta_last, dt_last


def _water_viscosity_mpa_s(temp_c: torch.Tensor) -> torch.Tensor:
    """Standard Kestin-Sokolov-Wakeham (IAPWS) pure liquid water dynamic viscosity mu_w(T) in mPa*s."""
    dt20 = 20.0 - temp_c.clamp(-5.0, 95.0)
    log10_ratio = (dt20 / (temp_c.clamp(-5.0, 95.0) + 96.0)) * (
        1.2378 - 1.303e-3 * dt20 + 3.06e-6 * (dt20 * dt20)
    )
    return 1.002 * torch.pow(10.0, log10_ratio)


def _faxen_midplane_mobility(height_um: torch.Tensor, d_cell_um: float = DEFAULT_CELL_DIAM_UM) -> torch.Tensor:
    """
    Parallel-wall Faxen hydrodynamic translational mobility ratio M_Faxen(d_cell / H) in (0, 1]
    (Happel & Brenner, Low Reynolds Number Hydrodynamics, Eq. 7-4.27).
    """
    lam = (float(d_cell_um) / height_um.clamp(min=float(d_cell_um))).clamp(0.0, 0.96)
    mob = 1.0 - 1.004 * lam + 0.418 * (lam ** 3) + 0.21 * (lam ** 4) - 0.169 * (lam ** 5)
    return mob.clamp(0.08, 1.0)


def _enforce_dual_axis_ordering_torch(
    c_mean: torch.Tensor,
    target_mean: Optional[torch.Tensor],
    target_std: Optional[torch.Tensor],
) -> torch.Tensor:
    """Enforce physical D_maj >= D_min via D_maj = D_min + softplus(raw_D_maj - D_min) in physical um."""
    if c_mean.shape[-1] < 3:
        return c_mean
    out = c_mean.clone()
    if target_mean is not None and target_std is not None:
        m_maj = target_mean[1].to(device=c_mean.device, dtype=c_mean.dtype)
        s_maj = target_std[1].to(device=c_mean.device, dtype=c_mean.dtype).clamp(min=1e-6)
        m_min = target_mean[2].to(device=c_mean.device, dtype=c_mean.dtype)
        s_min = target_std[2].to(device=c_mean.device, dtype=c_mean.dtype).clamp(min=1e-6)
        d_min_phys = c_mean[..., 2] * s_min + m_min
        d_maj_raw_phys = c_mean[..., 1] * s_maj + m_maj
        d_maj_phys = d_min_phys + F.softplus(d_maj_raw_phys - d_min_phys)
        out[..., 1] = (d_maj_phys - m_maj) / s_maj
    else:
        out[..., 1] = c_mean[..., 2] + F.softplus(c_mean[..., 1] - c_mean[..., 2])
    return out


def _enforce_dual_axis_ordering_numpy(
    c_mean: np.ndarray,
    target_mean: Optional[np.ndarray],
    target_std: Optional[np.ndarray],
) -> np.ndarray:
    """NumPy physical dual-axis ordering D_maj = D_min + softplus(raw_D_maj - D_min)."""
    if c_mean.shape[-1] < 3:
        return c_mean
    out = c_mean.copy()
    if target_mean is not None and target_std is not None:
        tm = np.asarray(target_mean, dtype=np.float64).reshape(-1)
        ts = np.clip(np.asarray(target_std, dtype=np.float64).reshape(-1), 1e-6, None)
        d_min_phys = c_mean[..., 2].astype(np.float64) * ts[2] + tm[2]
        d_maj_raw_phys = c_mean[..., 1].astype(np.float64) * ts[1] + tm[1]
        diff = d_maj_raw_phys - d_min_phys
        sp = np.where(diff > 30.0, diff, np.log1p(np.exp(np.clip(diff, -40.0, 30.0))))
        d_maj_phys = d_min_phys + sp
        out[..., 1] = ((d_maj_phys - tm[1]) / ts[1]).astype(c_mean.dtype)
    else:
        diff = (c_mean[..., 1] - c_mean[..., 2]).astype(np.float64)
        sp = np.where(diff > 30.0, diff, np.log1p(np.exp(np.clip(diff, -40.0, 30.0))))
        out[..., 1] = (c_mean[..., 2].astype(np.float64) + sp).astype(c_mean.dtype)
    return out


def _fit_abp_kinematics(
    pos: torch.Tensor,
    times: torch.Tensor,
    mask: torch.Tensor,
    min_dr: float = 0.05,
    max_dr: float = 10.0,
    geometry: Optional[Geometry2D] = None,
    phys_spec: Optional[PhysicalDesignSpec] = None,
    subtract_bulk_channel_flow: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """
    Fit per-trajectory propulsion speed v_i [B, N] and rotational diffusivity D_r,i [B, N]
    after subtracting carrier flow u_bar(x) * dt when `phys_spec` / `geometry` specifies flow.
    Also returns inferred fallback channel flow step `[B, 1, 2]` when `subtract_bulk_channel_flow=True`.
    """
    B, N, T, _ = pos.shape
    device, dtype = pos.device, pos.dtype
    fb_flow_step: Optional[torch.Tensor] = None
    if T > 1:
        dt_step = (times[:, :, 1:] - times[:, :, :-1]).clamp(min=1e-4)
        valid_step = mask[:, :, 1:] & mask[:, :, :-1]
        disp_lab = torch.where(
            valid_step.unsqueeze(-1),
            pos[:, :, 1:, :] - pos[:, :, :-1, :],
            torch.zeros_like(pos[:, :, 1:, :]),
        )
        dt_mean = float(dt_step[valid_step].mean().item()) if bool(valid_step.any().item()) else 0.05
        if (
            subtract_bulk_channel_flow
            and phys_spec is None
            and geometry is not None
            and geometry.flow_field_grid is None
            and geometry.geom_type in ("channel_walls", "mixed_analytical")
        ):
            cnt_b = valid_step.to(dtype).sum(dim=(1, 2)).clamp(min=1.0).unsqueeze(-1)
            bulk_b = disp_lab.sum(dim=(1, 2)) / cnt_b
            use_b = (torch.norm(bulk_b, dim=-1, keepdim=True) > 1.25).to(dtype)
            fb_flow_step = (use_b * bulk_b).unsqueeze(1)

        if phys_spec is not None or fb_flow_step is not None or (geometry is not None and geometry.flow_field_grid is not None):
            u_flat, _, _, _ = evaluate_carrier_flow_field_um_s(
                pos[:, :, :-1, :].reshape(B, N * (T - 1), 2),
                geometry=geometry,
                phys_spec=phys_spec,
                fallback_flow_step=fb_flow_step,
                dt=dt_mean,
            )
            u_step_2d = u_flat.view(B, N, T - 1, 2) * dt_step.unsqueeze(-1)
            w_f = valid_step.to(dtype)
            u_norm2 = ((u_step_2d * u_step_2d).sum(dim=-1) * w_f).sum(dim=-1)
            u_dot_d = ((u_step_2d * disp_lab).sum(dim=-1) * w_f).sum(dim=-1)
            has_strong_flow = u_norm2 > (2.5 * 2.5 * w_f.sum(dim=-1).clamp(min=1.0))
            alpha_z_est = torch.where(
                has_strong_flow,
                (u_dot_d / u_norm2.clamp(min=1e-6)).clamp(0.0, 1.5),
                torch.ones_like(u_norm2),
            )
            disp = disp_lab - alpha_z_est.view(B, N, 1, 1) * u_step_2d
        else:
            disp = disp_lab

        step_sp = torch.norm(disp, dim=-1) / dt_step
        w_sp = valid_step.to(dtype)
        v_i = (step_sp * w_sp).sum(dim=-1) / w_sp.sum(dim=-1).clamp(min=1.0)

        theta = torch.atan2(disp[..., 1], disp[..., 0])
        if T > 2:
            dth = torch.atan2(
                torch.sin(theta[:, :, 1:] - theta[:, :, :-1]),
                torch.cos(theta[:, :, 1:] - theta[:, :, :-1]),
            )
            valid_turn = valid_step[:, :, 1:] & valid_step[:, :, :-1]
            w_t = valid_turn.to(dtype)
            mean_dth2 = (dth.pow(2) * w_t).sum(dim=-1) / w_t.sum(dim=-1).clamp(min=1.0)
            mean_dt = (dt_step[:, :, 1:] * w_t).sum(dim=-1) / w_t.sum(dim=-1).clamp(min=1.0)
            dr_i = (mean_dth2 / (2.0 * mean_dt.clamp(min=1e-3))).clamp(min=min_dr, max=max_dr)
        else:
            dr_i = torch.full((B, N), 0.5, device=device, dtype=dtype)
    else:
        v_i = torch.zeros((B, N), device=device, dtype=dtype)
        dr_i = torch.full((B, N), 0.5, device=device, dtype=dtype)
    return v_i, dr_i, fb_flow_step


# =============================================================================
# B1: Classical Biophysical Handcrafted Tabular Baseline
# =============================================================================

HANDCRAFTED_FEATURE_NAMES: Tuple[str, ...] = (
    "speed_mean",
    "speed_std",
    "speed_q10",
    "speed_q50",
    "speed_q90",
    "speed_max",
    "abs_omega_mean",
    "abs_omega_std",
    "abs_omega_q50",
    "abs_omega_q90",
    "signed_omega_mean",
    "chirality_index",
    "persistence_lag1",
    "persistence_lag2",
    "persistence_lag4",
    "persistence_lag8",
    "tortuosity_1s_mean",
    "tortuosity_1s_std",
    "msd_slope_alpha",
    "stall_fraction",
    "sharp_turn_fraction",
    "fast_run_fraction",
    "net_disp_mean",
    "net_disp_std",
    "rg_mean",
    "rg_std",
    "span_major_mean",
    "span_minor_mean",
    "fov_speed_dispersion",
    "fov_omega_dispersion",
    "fov_persistence_dispersion",
    "acc_abs_mean",
    "acc_abs_q90",
)


class B1_Handcrafted_Tabular:
    """
    Baseline B1: Classical biophysical FOV summary extractor + tabular estimator
    (`hist_gbdt` or `mlp`). Strictly uses `obs.blind_copy().slice_time(0, obs_steps)`.
    Supports unified `PostHocCalibrator` with modes `none`, `val_temp_var`, `val_full_ood`.
    """

    def __init__(
        self,
        obs_steps: int = OBS_STEPS,
        backend: str = "hist_gbdt",
        max_iter: int = 200,
        learning_rate: float = 0.05,
        random_state: int = 42,
        cal_mode: str = "val_full_ood",
        n_ensemble: int = 4,
    ) -> None:
        if backend not in ("hist_gbdt", "mlp"):
            raise ValueError(f"Unsupported B1 backend '{backend}'; choose 'hist_gbdt' or 'mlp'.")
        if cal_mode not in VALID_CAL_MODES:
            raise ValueError(f"Unsupported cal_mode '{cal_mode}'; expected one of {VALID_CAL_MODES}.")
        self.obs_steps = obs_steps
        self.backend = backend
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.cal_mode = cal_mode
        self.n_ensemble = max(1, int(n_ensemble))
        self.calibrator: Optional[PostHocCalibrator] = None

        self.feature_mean: Optional[np.ndarray] = None
        self.feature_std: Optional[np.ndarray] = None
        self.target_mean: Optional[np.ndarray] = None
        self.target_std: Optional[np.ndarray] = None
        self.cont_models: Dict[int, Any] = {}
        self.cont_std_models: Dict[int, Any] = {}
        self.cont_fallback_mean: np.ndarray = np.zeros(len(CONTINUOUS_TARGET_NAMES), dtype=np.float32)
        self.cont_fallback_std: np.ndarray = np.ones(len(CONTINUOUS_TARGET_NAMES), dtype=np.float32)
        self.disc_models: Dict[str, Any] = {}
        self.disc_classes_present: Dict[str, np.ndarray] = {}
        self.mlp_model: Optional[_B1HeteroscedasticMLP] = None
        self.mlp_ensemble: List[_B1HeteroscedasticMLP] = []

    def set_target_scaler(self, target_mean: Any, target_std: Any) -> None:
        tm = np.asarray(target_mean, dtype=np.float32).reshape(-1)
        ts = np.clip(np.asarray(target_std, dtype=np.float32).reshape(-1), 1e-6, None)
        self.target_mean = tm
        self.target_std = ts
        for m_net in self.mlp_ensemble:
            m_net.set_target_scaler(tm, ts)
        if self.mlp_model is not None:
            self.mlp_model.set_target_scaler(tm, ts)

    def set_cal_mode(self, cal_mode: str) -> None:
        if cal_mode not in VALID_CAL_MODES:
            raise ValueError(f"Unsupported cal_mode '{cal_mode}'; expected one of {VALID_CAL_MODES}.")
        self.cal_mode = cal_mode
        if self.calibrator is not None:
            self.calibrator.set_mode(cal_mode)

    def load_calibrator(self, calibrator: PostHocCalibrator) -> None:
        self.calibrator = calibrator
        self.cal_mode = calibrator.cal_mode

    def load_calibrator_state_dict(self, state: Dict[str, Any]) -> None:
        cal = PostHocCalibrator()
        cal.load_state_dict(state)
        self.load_calibrator(cal)

    @staticmethod
    def extract_fov_features(
        obs: TopDownObservationBatch, obs_steps: int = OBS_STEPS
    ) -> np.ndarray:
        """
        Extract 33 translation-invariant classical biophysical summary features per FOV episode.
        Zero-leakage: operates strictly on `obs.blind_copy().slice_time(0, obs_steps)`.
        """
        blind = obs.blind_copy().slice_time(0, obs_steps)
        pos = blind.positions.detach().cpu().numpy().astype(np.float64)
        times = blind.times.detach().cpu().numpy().astype(np.float64)
        mask = blind.mask.detach().cpu().numpy().astype(bool)
        traj_mask = blind.traj_mask.detach().cpu().numpy().astype(bool)

        B, N, T, _ = pos.shape
        feats = np.zeros((B, len(HANDCRAFTED_FEATURE_NAMES)), dtype=np.float32)

        for b in range(B):
            all_speeds: List[np.ndarray] = []
            all_abs_omega: List[np.ndarray] = []
            all_signed_omega: List[np.ndarray] = []
            all_dtheta: List[np.ndarray] = []
            pers_lags: Dict[int, List[np.ndarray]] = {1: [], 2: [], 4: [], 8: []}
            all_tort: List[np.ndarray] = []
            traj_msd_slopes: List[float] = []
            traj_mean_speeds: List[float] = []
            traj_mean_omegas: List[float] = []
            traj_mean_pers1: List[float] = []
            traj_net_disp: List[float] = []
            traj_rg: List[float] = []
            traj_span_maj: List[float] = []
            traj_span_min: List[float] = []
            all_abs_acc: List[np.ndarray] = []

            for n in range(N):
                if not traj_mask[b, n]:
                    continue
                idx = np.where(mask[b, n])[0]
                if len(idx) < 2:
                    continue
                p = pos[b, n, idx]
                t = times[b, n, idx]

                p_c = p - p.mean(axis=0, keepdims=True)
                traj_rg.append(float(np.sqrt(np.mean(np.sum(p_c ** 2, axis=-1)))))
                traj_net_disp.append(float(np.linalg.norm(p[-1] - p[0])))
                if len(p_c) >= 3:
                    cov = np.cov(p_c.T)
                    eigvals = np.sort(np.linalg.eigvalsh(cov))[::-1]
                    traj_span_maj.append(float(2.0 * np.sqrt(max(eigvals[0], 0.0))))
                    traj_span_min.append(float(2.0 * np.sqrt(max(eigvals[1], 0.0))))

                dt = np.clip(np.diff(t), 1e-4, None)
                disp = np.diff(p, axis=0)
                step_len = np.linalg.norm(disp, axis=-1)
                sp = step_len / dt
                all_speeds.append(sp)
                traj_mean_speeds.append(float(np.mean(sp)))
                if len(sp) >= 2:
                    all_abs_acc.append(np.abs(np.diff(sp)) / dt[1:])

                theta = np.arctan2(disp[:, 1], disp[:, 0])
                if len(theta) >= 2:
                    dth = np.arctan2(
                        np.sin(theta[1:] - theta[:-1]), np.cos(theta[1:] - theta[:-1])
                    )
                    om = dth / dt[1:]
                    all_dtheta.append(np.abs(dth))
                    all_abs_omega.append(np.abs(om))
                    all_signed_omega.append(om)
                    traj_mean_omegas.append(float(np.mean(om)))

                for lag in (1, 2, 4, 8):
                    if len(theta) > lag:
                        p_lag = np.cos(theta[lag:] - theta[:-lag])
                        pers_lags[lag].append(p_lag)
                        if lag == 1:
                            traj_mean_pers1.append(float(np.mean(p_lag)))

                if len(p) > 5:
                    win = min(20, len(p) - 1)
                    csum = np.concatenate([[0.0], np.cumsum(step_len)])
                    path_w = csum[win:] - csum[:-win]
                    net_w = np.linalg.norm(p[win:] - p[:-win], axis=-1)
                    valid_w = path_w > 1e-4
                    if np.any(valid_w):
                        all_tort.append(np.clip(net_w[valid_w] / path_w[valid_w], 0.0, 1.0))

                max_lag = min(10, len(p) // 3)
                if max_lag >= 3:
                    lags = np.arange(1, max_lag + 1)
                    msds = np.array(
                        [np.mean(np.sum((p[l:] - p[:-l]) ** 2, axis=-1)) for l in lags],
                        dtype=np.float64,
                    )
                    valid_msd = msds > 1e-9
                    if np.sum(valid_msd) >= 2:
                        slope = np.polyfit(np.log(lags[valid_msd]), np.log(msds[valid_msd]), 1)[0]
                        traj_msd_slopes.append(float(np.clip(slope, 0.0, 2.5)))

            sp_cat = np.concatenate(all_speeds) if all_speeds else np.zeros(1)
            om_abs_cat = np.concatenate(all_abs_omega) if all_abs_omega else np.zeros(1)
            om_sig_cat = np.concatenate(all_signed_omega) if all_signed_omega else np.zeros(1)
            dth_cat = np.concatenate(all_dtheta) if all_dtheta else np.zeros(1)
            tort_cat = np.concatenate(all_tort) if all_tort else np.ones(1)
            acc_cat = np.concatenate(all_abs_acc) if all_abs_acc else np.zeros(1)

            mean_abs_om = float(np.mean(om_abs_cat))
            mean_sig_om = float(np.mean(om_sig_cat))

            row = np.array(
                [
                    float(np.mean(sp_cat)),
                    float(np.std(sp_cat)),
                    float(np.quantile(sp_cat, 0.10)),
                    float(np.quantile(sp_cat, 0.50)),
                    float(np.quantile(sp_cat, 0.90)),
                    float(np.max(sp_cat)),
                    mean_abs_om,
                    float(np.std(om_abs_cat)),
                    float(np.quantile(om_abs_cat, 0.50)),
                    float(np.quantile(om_abs_cat, 0.90)),
                    mean_sig_om,
                    abs(mean_sig_om) / (mean_abs_om + 1e-6),
                    float(np.mean(np.concatenate(pers_lags[1]))) if pers_lags[1] else 0.0,
                    float(np.mean(np.concatenate(pers_lags[2]))) if pers_lags[2] else 0.0,
                    float(np.mean(np.concatenate(pers_lags[4]))) if pers_lags[4] else 0.0,
                    float(np.mean(np.concatenate(pers_lags[8]))) if pers_lags[8] else 0.0,
                    float(np.mean(tort_cat)),
                    float(np.std(tort_cat)),
                    float(np.mean(traj_msd_slopes)) if traj_msd_slopes else 1.0,
                    float(np.mean(sp_cat < 15.0)),
                    float(np.mean(dth_cat > 0.5)),
                    float(np.mean(sp_cat > 50.0)),
                    float(np.mean(traj_net_disp)) if traj_net_disp else 0.0,
                    float(np.std(traj_net_disp)) if len(traj_net_disp) > 1 else 0.0,
                    float(np.mean(traj_rg)) if traj_rg else 0.0,
                    float(np.std(traj_rg)) if len(traj_rg) > 1 else 0.0,
                    float(np.mean(traj_span_maj)) if traj_span_maj else 0.0,
                    float(np.mean(traj_span_min)) if traj_span_min else 0.0,
                    float(np.std(traj_mean_speeds)) if len(traj_mean_speeds) > 1 else 0.0,
                    float(np.std(traj_mean_omegas)) if len(traj_mean_omegas) > 1 else 0.0,
                    float(np.std(traj_mean_pers1)) if len(traj_mean_pers1) > 1 else 0.0,
                    float(np.mean(acc_cat)),
                    float(np.quantile(acc_cat, 0.90)),
                ],
                dtype=np.float32,
            )
            feats[b] = np.nan_to_num(row, nan=0.0, posinf=0.0, neginf=0.0)
        return feats

    def fit_calibrator(
        self,
        X_train: np.ndarray,
        X_val: np.ndarray,
        cont_val: np.ndarray,
        cont_mask_val: np.ndarray,
        disc_val: Dict[str, np.ndarray],
        cluster_ids_val: Optional[List[str]] = None,
    ) -> PostHocCalibrator:
        """Fit shared validation PostHocCalibrator (including Recording-Cluster Split Conformal) on 33D features."""
        assert self.feature_mean is not None and self.feature_std is not None
        X_tr_n = (np.asarray(X_train, dtype=np.float32) - self.feature_mean) / self.feature_std
        X_va_n = (np.asarray(X_val, dtype=np.float32) - self.feature_mean) / self.feature_std
        cm_va, cs_va, dl_va, _ = self.predict_numpy(X_val, apply_calibration=False)
        cal = PostHocCalibrator(cal_mode=self.cal_mode).fit(
            z_tr=X_tr_n,
            z_va=X_va_n,
            cm_va=cm_va,
            cs_va=cs_va,
            ct_va=cont_val,
            cmask_va=cont_mask_val,
            dl_va=dl_va,
            dt_va=disc_val,
            cont_names=CONTINUOUS_TARGET_NAMES,
            disc_tasks=DISCRETE_TASKS,
            cluster_ids_va=cluster_ids_val,
        )
        self.calibrator = cal
        return cal

    def fit(
        self,
        X_train: np.ndarray,
        cont_targets: np.ndarray,
        cont_mask: np.ndarray,
        disc_targets: Dict[str, np.ndarray],
        X_val: Optional[np.ndarray] = None,
        epochs: int = 40,
        lr: float = 1e-3,
        batch_size: int = 64,
        device: str = "cpu",
        cont_val: Optional[np.ndarray] = None,
        cont_mask_val: Optional[np.ndarray] = None,
        disc_val: Optional[Dict[str, np.ndarray]] = None,
        cluster_ids_val: Optional[List[str]] = None,
    ) -> "B1_Handcrafted_Tabular":
        """Fit tabular predictors on extracted FOV features (M_ens=4 Heteroscedastic Deep Ensemble for MLP)."""
        X_tr = np.asarray(X_train, dtype=np.float32)
        self.feature_mean = X_tr.mean(axis=0, keepdims=True)
        self.feature_std = np.clip(X_tr.std(axis=0, keepdims=True), 1e-6, None)
        X_tr_n = (X_tr - self.feature_mean) / self.feature_std

        if self.backend == "mlp":
            widths = (128, 96, 160, 128)
            self.mlp_ensemble = []
            for m_idx in range(self.n_ensemble):
                torch.manual_seed(self.random_state + 1000 * m_idx)
                w_m = widths[m_idx % len(widths)]
                member = _B1HeteroscedasticMLP(in_dim=X_tr_n.shape[1], hidden=w_m).to(device)
                if self.target_mean is not None and self.target_std is not None:
                    member.set_target_scaler(self.target_mean, self.target_std)
                self._fit_single_mlp(
                    member,
                    X_tr_n,
                    cont_targets,
                    cont_mask,
                    disc_targets,
                    epochs=epochs,
                    lr=lr,
                    batch_size=batch_size,
                    device=device,
                    seed=self.random_state + 1000 * m_idx,
                )
                self.mlp_ensemble.append(member.cpu())
            self.mlp_model = self.mlp_ensemble[0]
            if X_val is not None and cont_val is not None and cont_mask_val is not None and disc_val is not None:
                self.fit_calibrator(X_tr, X_val, cont_val, cont_mask_val, disc_val, cluster_ids_val=cluster_ids_val)
            return self

        self.cont_models.clear()
        self.cont_std_models.clear()
        self.disc_models.clear()
        self.disc_classes_present.clear()

        for k in range(len(CONTINUOUS_TARGET_NAMES)):
            mk = cont_mask[:, k].astype(bool)
            if int(np.sum(mk)) < 5:
                continue
            yk = cont_targets[mk, k]
            self.cont_fallback_mean[k] = float(np.mean(yk))
            self.cont_fallback_std[k] = float(max(np.std(yk), 0.1))

            reg = HistGradientBoostingRegressor(
                max_iter=self.max_iter,
                learning_rate=self.learning_rate,
                random_state=self.random_state + k,
            )
            reg.fit(X_tr_n[mk], yk)
            self.cont_models[k] = reg

            n_k = int(np.sum(mk))
            if n_k >= 10:
                kf = KFold(n_splits=5, shuffle=True, random_state=self.random_state + k)
                oof_reg = HistGradientBoostingRegressor(
                    max_iter=self.max_iter,
                    learning_rate=self.learning_rate,
                    random_state=self.random_state + k,
                )
                preds_oof = cross_val_predict(oof_reg, X_tr_n[mk], yk, cv=kf)
            else:
                preds_oof = reg.predict(X_tr_n[mk])
            log_abs_err = np.log(np.clip(np.abs(yk - preds_oof), 1e-2, None))
            std_reg = HistGradientBoostingRegressor(
                max_iter=max(50, self.max_iter // 2),
                learning_rate=self.learning_rate,
                random_state=self.random_state + 100 + k,
            )
            std_reg.fit(X_tr_n[mk], log_abs_err)
            self.cont_std_models[k] = std_reg

        for task_name, classes in DISCRETE_TASKS.items():
            if task_name not in disc_targets:
                continue
            yt = disc_targets[task_name].astype(np.int64)
            mk = yt >= 0
            if int(np.sum(mk)) < 5:
                continue
            present = np.unique(yt[mk])
            self.disc_classes_present[task_name] = present
            if len(present) < 2:
                continue
            clf = HistGradientBoostingClassifier(
                max_iter=self.max_iter,
                learning_rate=self.learning_rate,
                random_state=self.random_state,
            )
            clf.fit(X_tr_n[mk], yt[mk])
            self.disc_models[task_name] = clf

        if X_val is not None and cont_val is not None and cont_mask_val is not None and disc_val is not None:
            self.fit_calibrator(X_tr, X_val, cont_val, cont_mask_val, disc_val, cluster_ids_val=cluster_ids_val)

        return self

    @staticmethod
    def _fit_single_mlp(
        mlp_net: "_B1HeteroscedasticMLP",
        X_tr_n: np.ndarray,
        cont_targets: np.ndarray,
        cont_mask: np.ndarray,
        disc_targets: Dict[str, np.ndarray],
        epochs: int,
        lr: float,
        batch_size: int,
        device: str,
        seed: int = 42,
    ) -> None:
        opt = torch.optim.AdamW(mlp_net.parameters(), lr=lr, weight_decay=1e-4)
        ds = torch.utils.data.TensorDataset(
            torch.from_numpy(X_tr_n),
            torch.from_numpy(cont_targets.astype(np.float32)),
            torch.from_numpy(cont_mask.astype(bool)),
            *[
                torch.from_numpy(disc_targets[t].astype(np.int64))
                for t in DISCRETE_TASKS.keys()
            ],
        )
        gen = torch.Generator()
        gen.manual_seed(int(seed))
        loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=True, generator=gen)
        task_names = list(DISCRETE_TASKS.keys())
        mlp_net.train()
        for _ in range(epochs):
            for batch in loader:
                xb = batch[0].to(device)
                cb = batch[1].to(device)
                cmb = batch[2].to(device)
                db = {task_names[i]: batch[3 + i].to(device) for i in range(len(task_names))}
                c_mean, c_std, d_logits = mlp_net(xb)
                loss = torch.tensor(0.0, device=device)
                if cmb.any():
                    var = c_std[cmb] ** 2
                    nll = 0.5 * (torch.log(2 * math.pi * var) + ((cb[cmb] - c_mean[cmb]) ** 2) / var)
                    l1 = F.smooth_l1_loss(c_mean[cmb], cb[cmb])
                    loss = loss + 0.5 * nll.mean() + 1.0 * l1
                for tname in task_names:
                    yt = db[tname]
                    m_t = yt >= 0
                    if m_t.any():
                        loss = loss + F.cross_entropy(d_logits[tname][m_t], yt[m_t])
                opt.zero_grad()
                loss.backward()
                opt.step()
        mlp_net.eval()

    def predict_numpy(
        self,
        X: np.ndarray,
        cal_mode: Optional[str] = None,
        apply_calibration: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray], np.ndarray]:
        assert self.feature_mean is not None and self.feature_std is not None
        X_n = (np.asarray(X, dtype=np.float32) - self.feature_mean) / self.feature_std
        B = X_n.shape[0]
        K = len(CONTINUOUS_TARGET_NAMES)

        members = self.mlp_ensemble if self.mlp_ensemble else ([self.mlp_model] if self.mlp_model is not None else [])
        if self.backend == "mlp" and members:
            dev = next(members[0].parameters()).device
            with torch.no_grad():
                xt = torch.from_numpy(X_n).to(dev)
                cm_list, cs_list = [], []
                dl_probs: Dict[str, List[torch.Tensor]] = {t: [] for t in DISCRETE_TASKS.keys()}
                for m_net in members:
                    m_dev = next(m_net.parameters()).device
                    cm_m, cs_m, dl_m = m_net(xt.to(m_dev))
                    cm_list.append(cm_m.cpu())
                    cs_list.append(cs_m.cpu())
                    for t, lg in dl_m.items():
                        dl_probs[t].append(F.softmax(lg, dim=-1).cpu())
                cm_stack = torch.stack(cm_list, dim=0)
                cs_stack = torch.stack(cs_list, dim=0)
                cm_ens = cm_stack.mean(dim=0)
                cs_ens = torch.sqrt((cs_stack ** 2).mean(dim=0) + ((cm_stack - cm_ens.unsqueeze(0)) ** 2).mean(dim=0) + 1e-8)
                cont_mean = cm_ens.cpu().numpy()
                cont_std = cs_ens.cpu().numpy()
                disc_logits = {
                    t: torch.log(torch.stack(plist, dim=0).mean(dim=0).clamp(min=1e-7)).cpu().numpy()
                    for t, plist in dl_probs.items()
                }
        else:
            cont_mean = np.broadcast_to(self.cont_fallback_mean[None, :], (B, K)).copy()
            cont_std = np.broadcast_to(self.cont_fallback_std[None, :], (B, K)).copy()

            for k, reg in self.cont_models.items():
                cont_mean[:, k] = reg.predict(X_n).astype(np.float32)
                if k in self.cont_std_models:
                    log_s = self.cont_std_models[k].predict(X_n)
                    cont_std[:, k] = np.clip(np.exp(log_s) * 1.2533, float(CONT_STD_FLOOR), 10.0).astype(np.float32)

            disc_logits = {}
            for task_name, classes in DISCRETE_TASKS.items():
                C = len(classes)
                # Strict unseen-class floor below np.log(1e-6) = -13.8155 so temperature scaling never inverts ranks
                logits = np.full((B, C), -1e4, dtype=np.float32)
                if task_name in self.disc_models:
                    clf = self.disc_models[task_name]
                    probs = np.clip(clf.predict_proba(X_n), 1e-6, 1.0)
                    log_p = np.log(probs).astype(np.float32)
                    for idx_c, cls_id in enumerate(clf.classes_):
                        logits[:, int(cls_id)] = log_p[:, idx_c]
                elif task_name in self.disc_classes_present and len(self.disc_classes_present[task_name]) == 1:
                    only_c = int(self.disc_classes_present[task_name][0])
                    logits[:, only_c] = 10.0
                else:
                    logits[:] = 0.0
                disc_logits[task_name] = logits

        cont_mean = _enforce_dual_axis_ordering_numpy(
            cont_mean, getattr(self, "target_mean", None), getattr(self, "target_std", None)
        )
        mode = self.cal_mode if cal_mode is None else cal_mode
        if apply_calibration and self.calibrator is not None and mode != "none":
            cm_t, cs_t, dl_t, _ = self.calibrator.apply(
                cont_mean=torch.from_numpy(cont_mean),
                cont_std=torch.from_numpy(cont_std),
                disc_logits={k: torch.from_numpy(v) for k, v in disc_logits.items()},
                z_rep=torch.from_numpy(X_n),
                cal_mode=mode,
            )
            cont_mean = _enforce_dual_axis_ordering_numpy(
                cm_t.numpy(), getattr(self, "target_mean", None), getattr(self, "target_std", None)
            )
            cont_std = cs_t.numpy()
            disc_logits = {k: v.numpy() for k, v in dl_t.items()}

        conf = np.clip(1.0 / (1.0 + np.mean(cont_std, axis=-1, keepdims=True)), 1e-4, 1.0).astype(
            np.float32
        )
        return cont_mean, cont_std, disc_logits, conf

    def predict(
        self,
        X: np.ndarray,
        cal_mode: Optional[str] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray], np.ndarray]:
        """Alias for `predict_numpy` applying `self.calibrator` unless `cal_mode == 'none'`."""
        return self.predict_numpy(X, cal_mode=cal_mode, apply_calibration=True)


class B1_Handcrafted_GBDT(B1_Handcrafted_Tabular):
    """Convenience HistGradientBoosting subclass of B1_Handcrafted_Tabular."""

    def __init__(
        self,
        obs_steps: int = OBS_STEPS,
        max_iter: int = 200,
        learning_rate: float = 0.05,
        random_state: int = 42,
        cal_mode: str = "val_full_ood",
    ) -> None:
        super().__init__(
            obs_steps=obs_steps,
            backend="hist_gbdt",
            max_iter=max_iter,
            learning_rate=learning_rate,
            random_state=random_state,
            cal_mode=cal_mode,
        )


class B1_Handcrafted_MLP(B1_Handcrafted_Tabular):
    """Convenience Heteroscedastic MLP subclass of B1_Handcrafted_Tabular."""

    def __init__(
        self,
        obs_steps: int = OBS_STEPS,
        max_iter: int = 200,
        learning_rate: float = 0.05,
        random_state: int = 42,
        cal_mode: str = "val_full_ood",
    ) -> None:
        super().__init__(
            obs_steps=obs_steps,
            backend="mlp",
            max_iter=max_iter,
            learning_rate=learning_rate,
            random_state=random_state,
            cal_mode=cal_mode,
        )


class _B1HeteroscedasticMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        n_cont = len(CONTINUOUS_TARGET_NAMES)
        self.cont_mean = nn.Linear(hidden, n_cont)
        self.cont_raw_std = nn.Linear(hidden, n_cont)
        self.disc_heads = nn.ModuleDict(
            {t: nn.Linear(hidden, len(c)) for t, c in DISCRETE_TASKS.items()}
        )
        self.register_buffer("target_mean_buf", torch.zeros(n_cont, dtype=torch.float32))
        self.register_buffer("target_std_buf", torch.ones(n_cont, dtype=torch.float32))
        self.register_buffer("has_target_scaler_buf", torch.tensor(False, dtype=torch.bool))

    def set_target_scaler(self, target_mean: Any, target_std: Any) -> None:
        tm = torch.as_tensor(target_mean, dtype=torch.float32, device=self.target_mean_buf.device).view(-1)
        ts = torch.as_tensor(target_std, dtype=torch.float32, device=self.target_std_buf.device).view(-1).clamp(min=1e-6)
        self.target_mean_buf.copy_(tm[: self.target_mean_buf.numel()])
        self.target_std_buf.copy_(ts[: self.target_std_buf.numel()])
        self.has_target_scaler_buf.fill_(True)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        h = self.backbone(x)
        c_mean = self.cont_mean(h)
        if bool(self.has_target_scaler_buf.item()):
            c_mean = _enforce_dual_axis_ordering_torch(c_mean, self.target_mean_buf, self.target_std_buf)
        else:
            c_mean = _enforce_dual_axis_ordering_torch(c_mean, None, None)
        c_std = F.softplus(self.cont_raw_std(h)) + float(CONT_STD_FLOOR)
        d_logits = {t: head(h) for t, head in self.disc_heads.items()}
        return c_mean, c_std, d_logits


class B1TabularProbeWrapper(nn.Module):
    """
    ProbeOutput-compatible wrapper around `B1_Handcrafted_Tabular` so B1 shares the
    exact same evaluation & post-hoc calibration pipeline as Module 2 / AlgaeProbe-WM.
    """

    def __init__(
        self,
        tabular_model: B1_Handcrafted_Tabular,
        d_env: int = 128,
        d_trait: int = 64,
    ) -> None:
        super().__init__()
        self.tabular_model = tabular_model
        self.mlp_model = tabular_model.mlp_model
        self.d_env = d_env
        self.d_trait = d_trait
        self._dummy_buf = nn.Parameter(torch.zeros(1), requires_grad=False)

    @property
    def calibrator(self) -> Optional[PostHocCalibrator]:
        return self.tabular_model.calibrator

    @calibrator.setter
    def calibrator(self, value: Optional[PostHocCalibrator]) -> None:
        self.tabular_model.calibrator = value

    @property
    def cal_mode(self) -> str:
        return self.tabular_model.cal_mode

    def set_cal_mode(self, cal_mode: str) -> None:
        self.tabular_model.set_cal_mode(cal_mode)

    def load_calibrator(self, calibrator: PostHocCalibrator) -> None:
        self.tabular_model.load_calibrator(calibrator)

    def load_calibrator_state_dict(self, state: Dict[str, Any]) -> None:
        self.tabular_model.load_calibrator_state_dict(state)

    def set_target_scaler(self, target_mean: Any, target_std: Any) -> None:
        if hasattr(self.tabular_model, "set_target_scaler"):
            self.tabular_model.set_target_scaler(target_mean, target_std)

    def forward_probe(
        self,
        obs: TopDownObservationBatch,
        obs_steps: int = OBS_STEPS,
        cal_mode: Optional[str] = None,
    ) -> ProbeOutput:
        obs.validate()
        B, N, _, _ = obs.positions.shape
        device = obs.positions.device
        dtype = obs.positions.dtype

        feats = B1_Handcrafted_Tabular.extract_fov_features(obs, obs_steps=obs_steps)
        _, raw_std_np, _, _ = self.tabular_model.predict_numpy(
            feats, cal_mode=cal_mode, apply_calibration=False
        )
        cont_mean_np, cont_std_np, disc_logits_np, conf_np = self.tabular_model.predict_numpy(
            feats, cal_mode=cal_mode, apply_calibration=True
        )
        raw_std_t = torch.from_numpy(raw_std_np).to(device=device, dtype=dtype)
        cont_std_t = torch.from_numpy(cont_std_np).to(device=device, dtype=dtype)
        assert self.tabular_model.feature_mean is not None and self.tabular_model.feature_std is not None
        x_n_t = torch.from_numpy((feats - self.tabular_model.feature_mean) / self.tabular_model.feature_std).to(
            device=device, dtype=dtype
        )
        eff_mode = self.cal_mode if cal_mode is None else cal_mode
        if self.calibrator is not None and eff_mode != "none":
            conf_hw90 = self.calibrator.compute_conformal_halfwidth_90(raw_std_t, x_n_t, cal_mode=eff_mode)
        else:
            conf_hw90 = 1.6448536 * cont_std_t

        z_env = torch.zeros((B, self.d_env), device=device, dtype=dtype)
        f_t = torch.from_numpy(feats).to(device=device, dtype=dtype)
        f_dim = min(f_t.shape[1], self.d_env)
        z_env[:, :f_dim] = f_t[:, :f_dim]

        return ProbeOutput(
            z_trait=torch.zeros((B, N, self.d_trait), device=device, dtype=dtype),
            u_env_local=torch.zeros((B, N, self.d_env), device=device, dtype=dtype),
            z_env=z_env,
            env_logvar=torch.zeros((B, self.d_env), device=device, dtype=dtype),
            cont_mean=torch.from_numpy(cont_mean_np).to(device=device, dtype=dtype),
            cont_std=cont_std_t,
            disc_logits={
                k: torch.from_numpy(v).to(device=device, dtype=dtype)
                for k, v in disc_logits_np.items()
            },
            probe_confidence=torch.from_numpy(conf_np).to(device=device, dtype=dtype),
            raw_cont_std=raw_std_t,
            conformal_halfwidth_90=conf_hw90,
        )

    def forward(
        self,
        obs: TopDownObservationBatch,
        obs_steps: int = OBS_STEPS,
        cal_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        return {"probe": self.forward_probe(obs, obs_steps=obs_steps, cal_mode=cal_mode)}


# =============================================================================
# B2: Single-Trajectory Temporal Transformer (No Set Attention, No Disentanglement)
# =============================================================================


class B2_SingleTraj_Transformer(nn.Module):
    """
    Baseline B2: Temporal Transformer encoder applied independently per trajectory.
    No cross-trajectory Set Attention and no trait-environment disentanglement;
    predicts environment per trajectory and averages across valid FOV trajectories.
    Supports unified `PostHocCalibrator` with modes `none`, `val_temp_var`, `val_full_ood`.
    """

    def __init__(
        self,
        in_dim: int = 16,
        d_model: int = 128,
        d_trait: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        max_len: int = OBS_STEPS,
        dropout: float = 0.1,
        cal_mode: str = "val_full_ood",
    ) -> None:
        super().__init__()
        if cal_mode not in VALID_CAL_MODES:
            raise ValueError(f"Unsupported cal_mode '{cal_mode}'; expected one of {VALID_CAL_MODES}.")
        self.d_model = d_model
        self.d_trait = d_trait
        self.obs_steps = max_len
        self.cal_mode = cal_mode
        self.calibrator: Optional[PostHocCalibrator] = None

        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer, num_layers=n_layers, enable_nested_tensor=False
        )
        self.traj_norm = nn.LayerNorm(d_model)

        # M_head = 4 diverse heteroscedastic continuous readout heads (strictly matched with AlgaeProbe-WM & H-MLP)
        n_cont = len(CONTINUOUS_TARGET_NAMES)
        self.cont_ensemble_heads = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "drop": nn.Dropout(max(dropout, 0.10)),
                        "mean": nn.Sequential(nn.Linear(d_model, w_m), nn.GELU(), nn.Linear(w_m, n_cont)),
                        "std": nn.Sequential(nn.Linear(d_model, w_m), nn.GELU(), nn.Linear(w_m, n_cont)),
                    }
                )
                for w_m in (d_model, max(32, int(d_model * 0.75)), int(d_model * 1.25), d_model)
            ]
        )
        self.cont_mean_head = self.cont_ensemble_heads[0]["mean"]
        self.cont_std_head = self.cont_ensemble_heads[0]["std"]
        self.last_head_means: Optional[torch.Tensor] = None
        self.last_head_stds: Optional[torch.Tensor] = None
        self.disc_heads = nn.ModuleDict(
            {
                t: nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, len(c)))
                for t, c in DISCRETE_TASKS.items()
            }
        )
        self.conf_head = nn.Linear(d_model, 1)
        self.register_buffer("target_mean_buf", torch.zeros(n_cont, dtype=torch.float32))
        self.register_buffer("target_std_buf", torch.ones(n_cont, dtype=torch.float32))
        self.register_buffer("has_target_scaler_buf", torch.tensor(False, dtype=torch.bool))

    def set_target_scaler(self, target_mean: Any, target_std: Any) -> None:
        tm = torch.as_tensor(target_mean, dtype=torch.float32, device=self.target_mean_buf.device).view(-1)
        ts = torch.as_tensor(target_std, dtype=torch.float32, device=self.target_std_buf.device).view(-1).clamp(min=1e-6)
        self.target_mean_buf.copy_(tm[: self.target_mean_buf.numel()])
        self.target_std_buf.copy_(ts[: self.target_std_buf.numel()])
        self.has_target_scaler_buf.fill_(True)

    def set_cal_mode(self, cal_mode: str) -> None:
        if cal_mode not in VALID_CAL_MODES:
            raise ValueError(f"Unsupported cal_mode '{cal_mode}'; expected one of {VALID_CAL_MODES}.")
        self.cal_mode = cal_mode
        if self.calibrator is not None:
            self.calibrator.set_mode(cal_mode)

    def load_calibrator(self, calibrator: PostHocCalibrator) -> None:
        self.calibrator = calibrator
        self.cal_mode = calibrator.cal_mode

    def load_calibrator_state_dict(self, state: Dict[str, Any]) -> None:
        cal = PostHocCalibrator()
        cal.load_state_dict(state)
        self.load_calibrator(cal)

    def calibrator_state_dict(self) -> Optional[Dict[str, Any]]:
        return self.calibrator.state_dict() if self.calibrator is not None else None

    def forward_probe(
        self,
        obs: TopDownObservationBatch,
        obs_steps: int = OBS_STEPS,
        cal_mode: Optional[str] = None,
    ) -> ProbeOutput:
        obs.validate()
        ctx = obs.blind_copy().slice_time(0, obs_steps)
        x_kin = compute_kinematic_features(ctx)  # [B, N, T_ctx, 16]
        B, N, T, _ = x_kin.shape
        device, dtype = x_kin.device, x_kin.dtype

        m = (ctx.mask & ctx.traj_mask.unsqueeze(-1)).reshape(B * N, T)
        has_valid = m.any(dim=-1, keepdim=True)
        safe_m = m.clone()
        safe_m[:, 0] = safe_m[:, 0] | (~has_valid[:, 0])

        h = self.in_proj(x_kin.reshape(B * N, T, -1))
        if T <= self.pos_emb.shape[1]:
            h = h + self.pos_emb[:, :T, :]
        else:
            pos_interp = F.interpolate(
                self.pos_emb.transpose(1, 2), size=T, mode="linear", align_corners=False
            ).transpose(1, 2)
            h = h + pos_interp

        h = self.encoder(h, src_key_padding_mask=~safe_m)
        m_f = m.to(dtype).unsqueeze(-1)
        h_traj = (h * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)
        h_traj = self.traj_norm(h_traj) * has_valid.to(dtype)
        u_env_local = h_traj.reshape(B, N, self.d_model)

        tmask_f = ctx.traj_mask.to(dtype).unsqueeze(-1)  # [B, N, 1]
        denom = tmask_f.sum(dim=1).clamp(min=1.0)  # [B, 1]

        head_means_b = []
        head_stds_b = []
        has_sc = bool(self.has_target_scaler_buf.item())
        for hm_dict in self.cont_ensemble_heads:
            u_in = hm_dict["drop"](u_env_local)
            cm_m = (hm_dict["mean"](u_in) * tmask_f).sum(dim=1) / denom
            cm_m = _enforce_dual_axis_ordering_torch(
                cm_m,
                self.target_mean_buf if has_sc else None,
                self.target_std_buf if has_sc else None,
            )
            cs_m = ((F.softplus(hm_dict["std"](u_env_local)) + float(CONT_STD_FLOOR)) * tmask_f).sum(dim=1) / denom
            head_means_b.append(cm_m)
            head_stds_b.append(cs_m)
        hm_stack = torch.stack(head_means_b, dim=0)  # [4, B, K]
        hs_stack = torch.stack(head_stds_b, dim=0)
        if self.training:
            self.last_head_means = hm_stack
            self.last_head_stds = hs_stack
        else:
            self.last_head_means = None
            self.last_head_stds = None

        raw_cont_mean = hm_stack.mean(dim=0)
        raw_cont_std = torch.sqrt(
            (hs_stack ** 2).mean(dim=0) + ((hm_stack - raw_cont_mean.unsqueeze(0)) ** 2).mean(dim=0) + 1e-8
        )
        cont_mean = raw_cont_mean
        cont_std = raw_cont_std

        disc_logits = {
            t: (head(u_env_local) * tmask_f).sum(dim=1) / denom
            for t, head in self.disc_heads.items()
        }
        z_env = (u_env_local * tmask_f).sum(dim=1) / denom
        probe_confidence = torch.sigmoid(
            (self.conf_head(u_env_local) * tmask_f).sum(dim=1) / denom
        ).clamp(min=1e-6, max=1.0)

        mode = self.cal_mode if cal_mode is None else cal_mode
        if not self.training and self.calibrator is not None and mode != "none":
            cont_mean, cont_std, disc_logits, _ = self.calibrator.apply(
                cont_mean=cont_mean,
                cont_std=cont_std,
                disc_logits=disc_logits,
                z_rep=z_env,
                cal_mode=mode,
            )
            conf_hw90 = self.calibrator.compute_conformal_halfwidth_90(raw_cont_std, z_env, cal_mode=mode)
        else:
            conf_hw90 = 1.6448536 * cont_std

        return ProbeOutput(
            z_trait=torch.zeros((B, N, self.d_trait), device=device, dtype=dtype),
            u_env_local=u_env_local,
            z_env=z_env,
            env_logvar=torch.zeros((B, self.d_model), device=device, dtype=dtype),
            cont_mean=cont_mean,
            cont_std=cont_std,
            disc_logits=disc_logits,
            probe_confidence=probe_confidence,
            raw_cont_mean=raw_cont_mean,
            raw_cont_std=raw_cont_std,
            conformal_halfwidth_90=conf_hw90,
        )

    def forward(
        self,
        obs: TopDownObservationBatch,
        obs_steps: int = OBS_STEPS,
        cal_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        return {"probe": self.forward_probe(obs, obs_steps=obs_steps, cal_mode=cal_mode)}


# =============================================================================
# A3b: Mean Pool + E_break Heuristic Filter Baseline (Zero Set Attention / PMA)
# =============================================================================


class A3b_MeanPool_EbreakFilter(nn.Module):
    """
    Outlier-filtering ablation baseline (`Mean Pool + E_break Filter`):
    replaces learned Set Attention + PMA entirely with uniform mean pooling over
    trajectories passing the deterministic `compute_e_break < ebreak_threshold` filter
    (falling back to uniform over all valid trajectories if every track is flagged).
    """

    def __init__(
        self,
        base_model: Optional[AlgaeProbeWM] = None,
        ebreak_threshold: float = 1.5,
    ) -> None:
        super().__init__()
        self.base_model = base_model if base_model is not None else AlgaeProbeWM(use_set_attention=False)
        self.ebreak_threshold = float(ebreak_threshold)
        self.obs_steps = self.base_model.obs_steps
        self.dt = self.base_model.dt
        self.last_traj_weights: Optional[torch.Tensor] = None

    @property
    def probe(self):
        return self.base_model.probe

    @property
    def perception(self):
        return self.base_model.perception

    @property
    def cal_mode(self) -> str:
        return self.base_model.probe.cal_mode

    @property
    def calibrator(self) -> PostHocCalibrator:
        return self.base_model.probe.export_calibrator()

    def set_cal_mode(self, cal_mode: str) -> None:
        self.base_model.probe.set_cal_mode(cal_mode)

    def load_calibrator(self, calibrator: PostHocCalibrator) -> None:
        self.base_model.probe.load_from_calibrator(calibrator)

    def probe_context(
        self,
        obs: TopDownObservationBatch,
        obs_steps: Optional[int] = None,
    ) -> Tuple[PerceptionOutput, ProbeOutput, torch.Tensor, TopDownObservationBatch]:
        obs.validate()
        t_ctx = min(obs.positions.shape[2], self.obs_steps if obs_steps is None else obs_steps)
        obs_ctx = obs.slice_time(0, t_ctx)
        obs_probe = obs_ctx if self.base_model.known_wall_probing else obs_ctx.blind_copy()

        x_kin_ctx = compute_kinematic_features(obs_probe, canonical_dt=self.dt)
        effective_mask = obs_probe.mask & obs_probe.traj_mask.unsqueeze(-1)
        perception = self.base_model.perception(x_kin_ctx, effective_mask)

        probe_mod = self.base_model.probe
        se2_desc = compute_se2_trajectory_descriptors(
            obs_probe, mask=obs_probe.mask, traj_mask=obs_probe.traj_mask, out_dtype=x_kin_ctx.dtype
        )
        e_break = compute_e_break(
            obs_blind=obs_probe,
            mask=obs_probe.mask,
            traj_mask=obs_probe.traj_mask,
            se2_desc=se2_desc,
        ).to(x_kin_ctx.dtype)
        inlier_m = obs_probe.traj_mask & (e_break < self.ebreak_threshold)
        has_inlier = inlier_m.any(dim=-1, keepdim=True)
        keep_mask = torch.where(has_inlier, inlier_m, obs_probe.traj_mask)
        n_keep = keep_mask.to(x_kin_ctx.dtype).sum(dim=1, keepdim=True).clamp(min=1.0)
        w_traj = keep_mask.to(x_kin_ctx.dtype) / n_keep

        probe_out = probe_mod.forward(
            perception=perception,
            mask=obs_probe.mask,
            traj_mask=obs_probe.traj_mask,
            x_kin=x_kin_ctx,
            obs_blind=obs_probe,
            external_traj_weights=w_traj,
            force_mean_pool=True,
        )
        self.last_traj_weights = w_traj.detach()
        probe_mod.last_traj_weights = w_traj.detach()
        return perception, probe_out, x_kin_ctx, obs_ctx

    def forward_probe(
        self,
        obs: TopDownObservationBatch,
        obs_steps: Optional[int] = None,
    ) -> ProbeOutput:
        _, probe_out, _, _ = self.probe_context(obs, obs_steps=obs_steps)
        return probe_out

    def forward(
        self,
        obs: TopDownObservationBatch,
        obs_steps: Optional[int] = None,
    ) -> Dict[str, Any]:
        perc_out, probe_out, x_kin_ctx, obs_ctx = self.probe_context(obs, obs_steps=obs_steps)
        return {
            "perception": perc_out,
            "probe": probe_out,
            "x_kin_ctx": x_kin_ctx,
            "obs_steps": obs_ctx.positions.shape[2],
        }


# =============================================================================
# B3: Classical Ideal Active Brownian Particle (ABP) Predictor
# =============================================================================


class B3_Ideal_ABP_Predictor(nn.Module):
    """
    Baseline B3: Classical Active Brownian Particle / persistent random walk.
    Fits per-trajectory mean speed `v` and rotational diffusivity `D_r` strictly
    from observed frames `[:obs_steps]`, then rolls forward `H` steps without learned
    behavioral modes, wall-scattering dynamics, or trait/environment conditioning.
    """

    def __init__(
        self,
        obs_steps: int = OBS_STEPS,
        default_dt: float = 0.05,
        stochastic: bool = True,
        min_dr: float = 0.05,
        max_dr: float = 10.0,
        num_samples: int = 16,
    ) -> None:
        super().__init__()
        self.obs_steps = obs_steps
        self.default_dt = default_dt
        self.stochastic = stochastic
        self.min_dr = min_dr
        self.max_dr = max_dr
        self.num_samples = num_samples
        self._dummy = nn.Parameter(torch.zeros(1), requires_grad=False)

    @torch.no_grad()
    def rollout(
        self,
        obs: TopDownObservationBatch,
        obs_steps: Optional[int] = None,
        horizon_steps: int = H_STEPS,
        geometry: Optional[Geometry2D] = None,
    ) -> RolloutOutput:
        obs.validate()
        steps = obs_steps if obs_steps is not None else self.obs_steps
        ctx = obs.blind_copy().slice_time(0, steps)
        pos = ctx.positions
        times = ctx.times
        mask = ctx.mask
        traj_mask = ctx.traj_mask
        B, N, T, _ = pos.shape
        device, dtype = pos.device, pos.dtype

        v_i, dr_i, _ = _fit_abp_kinematics(pos, times, mask, min_dr=self.min_dr, max_dr=self.max_dr)
        r_0, _, theta_0, dt_last = _get_last_valid_state(pos, times, mask)
        dt_roll = torch.where(dt_last > 0.01, dt_last, torch.full_like(dt_last, self.default_dt))

        pred_mode_logits = torch.zeros((B, N, horizon_steps, 4), device=device, dtype=dtype)
        pred_mode_logits[..., 0] = 1.0

        K = max(1, int(self.num_samples)) if self.stochastic else 1
        r_cur = r_0.unsqueeze(1).expand(B, K, N, 2).clone()
        theta_cur = theta_0.unsqueeze(1).expand(B, K, N).clone()
        v_k = v_i.unsqueeze(1).expand(B, K, N)
        dr_k = dr_i.unsqueeze(1).expand(B, K, N)
        dt_k = dt_roll.unsqueeze(1).expand(B, K, N)

        sampled_positions = torch.zeros((B, K, N, horizon_steps, 2), device=device, dtype=dtype)
        sampled_disp = torch.zeros((B, K, N, horizon_steps, 2), device=device, dtype=dtype)
        pred_disp_std = torch.zeros((B, N, horizon_steps, 2), device=device, dtype=dtype)

        gen = torch.Generator(device=device)
        gen.manual_seed(2026)

        sigma_theta = torch.sqrt(2.0 * dr_k * dt_k)
        for h in range(horizon_steps):
            if self.stochastic:
                noise_th = torch.randn(theta_cur.shape, device=device, dtype=dtype, generator=gen)
                theta_cur = theta_cur + sigma_theta * noise_th
                step_vec = torch.stack([torch.cos(theta_cur), torch.sin(theta_cur)], dim=-1)
                disp_h = (v_k * dt_k).unsqueeze(-1) * step_vec
            else:
                decay = torch.exp(-dr_k * ((h + 1) * dt_k))
                step_vec = torch.stack([torch.cos(theta_cur), torch.sin(theta_cur)], dim=-1)
                disp_h = (v_k * dt_k * decay).unsqueeze(-1) * step_vec

            r_cur = r_cur + disp_h
            sampled_disp[:, :, :, h, :] = disp_h
            sampled_positions[:, :, :, h, :] = r_cur

            step_sigma = (v_i * dt_roll).unsqueeze(-1) * torch.sqrt(
                (1.0 - torch.exp(-2.0 * dr_i * ((h + 1) * dt_roll))).clamp(min=1e-4)
            ).unsqueeze(-1)
            pred_disp_std[:, :, h, :] = step_sigma.clamp(min=0.1)

        pred_positions = sampled_positions.mean(dim=1)
        pred_disp_mean = sampled_disp.mean(dim=1)

        flat_pos = sampled_positions.reshape(B, K * N, horizon_steps, 2)
        flat_logits = pred_mode_logits.unsqueeze(1).expand(B, K, N, horizon_steps, 4).reshape(B, K * N, horizon_steps, 4)
        flat_tmask = traj_mask.unsqueeze(1).expand(B, K, N).reshape(B, K * N)
        dens, pass_r, trap_r = _compute_spatial_density_and_rates(
            flat_pos, flat_logits, flat_tmask, geometry=geometry
        )
        return RolloutOutput(
            pred_positions=pred_positions,
            pred_disp_mean=pred_disp_mean,
            pred_disp_std=pred_disp_std,
            pred_mode_logits=pred_mode_logits,
            spatial_density=dens,
            passage_rate=pass_r,
            trapping_rate=trap_r,
            sampled_positions=sampled_positions,
        )

    def forward(
        self,
        obs: TopDownObservationBatch,
        obs_steps: Optional[int] = None,
        horizon_steps: int = H_STEPS,
        geometry: Optional[Geometry2D] = None,
    ) -> Dict[str, Any]:
        return {
            "rollout": self.rollout(
                obs, obs_steps=obs_steps, horizon_steps=horizon_steps, geometry=geometry
            )
        }


# =============================================================================
# B3b: Confined Ciliary Active Brownian Particle (ABP) Baseline
# =============================================================================


class B3b_Confined_Ciliary_ABP(B3_Ideal_ABP_Predictor):
    """
    Baseline B3b: Confined-Ciliary Active Brownian Particle predictor.

    Extends `B3_Ideal_ABP_Predictor` with the exact same biophysical steric exclusion
    (`r_steric`) and non-specular ciliary wall-scattering layer (`ciliary_scatter_deg`,
    `wall_glide_prob`, K_sub >= 4 sub-stepping via shared `apply_ciliary_wall_interaction`)
    across all analytical geometries and `sdf_mask` grids, plus `dream_from_context`
    for apples-to-apples Counterfactual Cross-Condition Dreaming.
    """

    def __init__(
        self,
        obs_steps: int = OBS_STEPS,
        default_dt: float = 0.05,
        stochastic: bool = True,
        min_dr: float = 0.05,
        max_dr: float = 10.0,
        num_samples: int = 16,
        r_steric: float = 3.8,
        ciliary_scatter_deg: float = 16.5,
        wall_glide_prob: float = 0.45,
        jeffery_alpha: float = 0.35,
        use_analytical_fluid_scaling: bool = False,
    ) -> None:
        super().__init__(
            obs_steps=obs_steps,
            default_dt=default_dt,
            stochastic=stochastic,
            min_dr=min_dr,
            max_dr=max_dr,
            num_samples=num_samples,
        )
        self.r_steric = float(r_steric)
        self.ciliary_scatter_deg = float(ciliary_scatter_deg)
        self.wall_glide_prob = float(wall_glide_prob)
        self.jeffery_alpha = float(jeffery_alpha)
        self.use_analytical_fluid_scaling = bool(use_analytical_fluid_scaling)

    @torch.no_grad()
    def rollout(
        self,
        obs: TopDownObservationBatch,
        obs_steps: Optional[int] = None,
        horizon_steps: int = H_STEPS,
        geometry: Optional[Geometry2D] = None,
    ) -> RolloutOutput:
        obs.validate()
        steps = obs_steps if obs_steps is not None else self.obs_steps
        ctx = obs.blind_copy().slice_time(0, steps)
        pos = ctx.positions
        times = ctx.times
        mask = ctx.mask
        traj_mask = ctx.traj_mask
        B, N, T, _ = pos.shape
        device, dtype = pos.device, pos.dtype

        v_i, dr_i, fb_flow_step = _fit_abp_kinematics(
            pos,
            times,
            mask,
            min_dr=self.min_dr,
            max_dr=self.max_dr,
            geometry=geometry,
            subtract_bulk_channel_flow=True,
        )
        r_0, disp_last, theta_0, dt_last = _get_last_valid_state(pos, times, mask)
        dt_roll = torch.where(dt_last > 0.01, dt_last, torch.full_like(dt_last, self.default_dt))
        dt_mean = float(dt_roll.mean().item()) if dt_roll.numel() > 0 else self.default_dt
        if fb_flow_step is not None or (geometry is not None and geometry.flow_field_grid is not None):
            u_flat_ctx, _, _, _ = evaluate_carrier_flow_field_um_s(
                pos[:, :, :-1, :].reshape(B, N * max(T - 1, 1), 2),
                geometry=geometry,
                fallback_flow_step=fb_flow_step,
                dt=dt_mean,
            )
            if T > 1:
                dt_st = (times[:, :, 1:] - times[:, :, :-1]).clamp(min=1e-4)
                vst = (mask[:, :, 1:] & mask[:, :, :-1]).to(dtype)
                dlab = torch.where(vst.unsqueeze(-1) > 0.5, pos[:, :, 1:] - pos[:, :, :-1], torch.zeros_like(pos[:, :, 1:]))
                ust = u_flat_ctx.view(B, N, T - 1, 2) * dt_st.unsqueeze(-1)
                un2 = ((ust * ust).sum(dim=-1) * vst).sum(dim=-1)
                ud = ((ust * dlab).sum(dim=-1) * vst).sum(dim=-1)
                alpha_z_i = torch.where(
                    un2 > (2.5 * 2.5 * vst.sum(dim=-1).clamp(min=1.0)),
                    (ud / un2.clamp(min=1e-6)).clamp(0.0, 1.5),
                    torch.ones((B, N), device=device, dtype=dtype),
                )
            else:
                alpha_z_i = torch.ones((B, N), device=device, dtype=dtype)
            u_l, _, _, _ = evaluate_carrier_flow_field_um_s(
                r_0, geometry=geometry, fallback_flow_step=fb_flow_step, dt=dt_mean
            )
            disp_prop_last = disp_last - (alpha_z_i.unsqueeze(-1) * u_l) * dt_roll.unsqueeze(-1)
            theta_0 = torch.atan2(disp_prop_last[..., 1], disp_prop_last[..., 0])
        else:
            alpha_z_i = torch.ones((B, N), device=device, dtype=dtype)

        pred_mode_logits = torch.zeros((B, N, horizon_steps, 4), device=device, dtype=dtype)
        pred_mode_logits[..., 0] = 1.0

        K = max(1, int(self.num_samples)) if self.stochastic else 1
        r_cur = r_0.unsqueeze(1).expand(B, K, N, 2).reshape(B * K, N, 2).clone()
        theta_cur = theta_0.unsqueeze(1).expand(B, K, N).reshape(B * K, N).clone()
        v_k = v_i.unsqueeze(1).expand(B, K, N).reshape(B * K, N)
        dr_k = dr_i.unsqueeze(1).expand(B, K, N).reshape(B * K, N)
        dt_k = dt_roll.unsqueeze(1).expand(B, K, N).reshape(B * K, N)
        alpha_z_k = alpha_z_i.unsqueeze(1).expand(B, K, N).reshape(B * K, N).unsqueeze(-1)
        geom_k = _repeat_geometry_batch(geometry, B * K)
        fb_k = (
            fb_flow_step.unsqueeze(1).expand(B, K, 1, 2).reshape(B * K, 1, 2)
            if fb_flow_step is not None
            else None
        )

        sampled_positions = torch.zeros((B * K, N, horizon_steps, 2), device=device, dtype=dtype)
        sampled_disp = torch.zeros((B * K, N, horizon_steps, 2), device=device, dtype=dtype)
        pred_disp_std = torch.zeros((B, N, horizon_steps, 2), device=device, dtype=dtype)

        gen = torch.Generator(device=device)
        gen.manual_seed(2026)

        sigma_theta = torch.sqrt(2.0 * dr_k * dt_k)
        for h in range(horizon_steps):
            u_vel, omega_z, strain_2d, _ = evaluate_carrier_flow_field_um_s(
                r_cur, geometry=geom_k, fallback_flow_step=fb_k, dt=dt_mean
            )
            flow_adv = (alpha_z_k * u_vel) * dt_k.unsqueeze(-1)
            ex = torch.cos(theta_cur)
            ey = torch.sin(theta_cur)
            az_s = alpha_z_k.squeeze(-1)
            dth_jeff = (
                0.5 * (az_s * omega_z)
                + self.jeffery_alpha * (-ex * ey * (az_s * strain_2d[..., 0]) + (ex * ex - ey * ey) * (az_s * strain_2d[..., 1]))
            ) * dt_k

            if self.stochastic:
                noise_th = torch.randn(theta_cur.shape, device=device, dtype=dtype, generator=gen)
                theta_cand = theta_cur + dth_jeff + sigma_theta * noise_th
                step_vec = torch.stack([torch.cos(theta_cand), torch.sin(theta_cand)], dim=-1)
                disp_raw = (v_k * dt_k).unsqueeze(-1) * step_vec
            else:
                decay = torch.exp(-dr_k * ((h + 1) * dt_k))
                theta_cand = theta_cur + dth_jeff
                step_vec = torch.stack([torch.cos(theta_cand), torch.sin(theta_cand)], dim=-1)
                disp_raw = (v_k * dt_k * decay).unsqueeze(-1) * step_vec

            disp_h, theta_next = apply_ciliary_wall_interaction(
                pos_t=r_cur,
                disp_raw=disp_raw,
                geometry=geom_k,
                r_steric=self.r_steric,
                ciliary_scatter_deg=self.ciliary_scatter_deg,
                wall_glide_prob=self.wall_glide_prob,
                dt=dt_mean,
                stochastic=self.stochastic,
                training_relaxed=False,
                generator=gen,
                theta_in=theta_cand,
                flow_adv=flow_adv,
            )
            r_cur = r_cur + disp_h
            theta_cur = theta_next
            sampled_disp[:, :, h, :] = disp_h
            sampled_positions[:, :, h, :] = r_cur

            step_sigma = (v_i * dt_roll).unsqueeze(-1) * torch.sqrt(
                (1.0 - torch.exp(-2.0 * dr_i * ((h + 1) * dt_roll))).clamp(min=1e-4)
            ).unsqueeze(-1)
            pred_disp_std[:, :, h, :] = step_sigma.clamp(min=0.1)

        sampled_positions_v = sampled_positions.view(B, K, N, horizon_steps, 2)
        sampled_disp_v = sampled_disp.view(B, K, N, horizon_steps, 2)
        pred_positions = sampled_positions_v.mean(dim=1)
        pred_disp_mean = sampled_disp_v.mean(dim=1)

        flat_pos = sampled_positions_v.reshape(B, K * N, horizon_steps, 2)
        flat_logits = pred_mode_logits.unsqueeze(1).expand(B, K, N, horizon_steps, 4).reshape(B, K * N, horizon_steps, 4)
        flat_tmask = traj_mask.unsqueeze(1).expand(B, K, N).reshape(B, K * N)
        dens, pass_r, trap_r = _compute_spatial_density_and_rates(
            flat_pos, flat_logits, flat_tmask, geometry=geometry
        )
        return RolloutOutput(
            pred_positions=pred_positions,
            pred_disp_mean=pred_disp_mean,
            pred_disp_std=pred_disp_std,
            pred_mode_logits=pred_mode_logits,
            spatial_density=dens,
            passage_rate=pass_r,
            trapping_rate=trap_r,
            sampled_positions=sampled_positions_v,
        )

    @torch.no_grad()
    def dream_from_context(
        self,
        positions_ctx: Union[TopDownObservationBatch, torch.Tensor],
        mask_ctx: Optional[torch.Tensor] = None,
        geometry: Optional[Geometry2D] = None,
        horizon_steps: int = H_STEPS,
        num_samples: Optional[int] = None,
        dt: Optional[float] = None,
        seed: Optional[int] = 42,
        *,
        num_virtual_algae: Optional[int] = None,
        traj_mask: Optional[torch.Tensor] = None,
        times_ctx: Optional[torch.Tensor] = None,
        obs_steps: Optional[int] = None,
        source_geometry: Optional[Geometry2D] = None,
        source_phys_spec: Optional[PhysicalDesignSpec] = None,
        target_phys_spec: Optional[PhysicalDesignSpec] = None,
    ) -> RolloutOutput:
        """
        Zero-Target-Video Counterfactual cross-condition dreaming in target `geometry` + `target_phys_spec`:
          - Tier (a) (`use_analytical_fluid_scaling=False`): subtracts source `A`'s carrier flow to extract
            propulsion-frame `(v_prop, D_r)` and rolls out under target `B`'s true carrier flow + `Geometry_B`
            + planar Jeffery torque (zero empirical speed from target `B`).
          - Tier (b) (`use_analytical_fluid_scaling=True`): adds continuum fluid-mechanics scaling via
            pure-water viscosity ratio `mu_w(T_A) / mu_w(T_B)` and parallel-wall Faxen lubrication
            mobility ratio `M_Faxen(H_B(x)) / M_Faxen(H_A)`.
        """
        steps = obs_steps if obs_steps is not None else self.obs_steps
        dt_val = float(self.default_dt if dt is None else dt)

        src_geom_eff = source_geometry
        if isinstance(positions_ctx, TopDownObservationBatch):
            positions_ctx.validate()
            if src_geom_eff is None:
                src_geom_eff = positions_ctx.geometry
            ctx = positions_ctx.blind_copy().slice_time(0, steps)
            pos = ctx.positions
            mask = ctx.mask
            times = ctx.times
            tmask = ctx.traj_mask if traj_mask is None else traj_mask
            default_m = 64
        else:
            pos = positions_ctx
            if pos.shape[2] > steps:
                pos = pos[:, :, :steps, :]
            B_p, N_p, T_p, _ = pos.shape
            if mask_ctx is None:
                mask = torch.ones((B_p, N_p, T_p), device=pos.device, dtype=torch.bool)
            else:
                mask = mask_ctx[:, :, :T_p].to(device=pos.device, dtype=torch.bool)
            if times_ctx is None:
                times = (
                    torch.arange(T_p, device=pos.device, dtype=pos.dtype)
                    .mul(dt_val)
                    .view(1, 1, T_p)
                    .expand(B_p, N_p, T_p)
                )
            else:
                times = times_ctx[:, :, :T_p].to(device=pos.device, dtype=pos.dtype)
            tmask = (
                mask.any(dim=-1)
                if traj_mask is None
                else traj_mask.to(device=pos.device, dtype=torch.bool)
            )
            default_m = 16

        if num_virtual_algae is not None:
            M = int(num_virtual_algae)
        elif num_samples is not None:
            M = int(num_samples)
        else:
            M = default_m

        B, N, _, _ = pos.shape
        device, dtype = pos.device, pos.dtype

        gen: Optional[torch.Generator] = None
        if seed is not None:
            gen = torch.Generator(device=device)
            gen.manual_seed(int(seed))

        v_i, dr_i, _ = _fit_abp_kinematics(
            pos,
            times,
            mask,
            min_dr=self.min_dr,
            max_dr=self.max_dr,
            geometry=src_geom_eff,
            phys_spec=source_phys_spec,
            subtract_bulk_channel_flow=True,
        )

        # Sample M virtual algae (v_m, dr_m) from valid context trajectories
        v_list, dr_list = [], []
        for b in range(B):
            valid_b = tmask[b] & mask[b].any(dim=-1)
            if valid_b.any():
                v_src = v_i[b][valid_b]
                dr_src = dr_i[b][valid_b]
            else:
                v_src = v_i[b]
                dr_src = dr_i[b]
            k_src = v_src.shape[0]
            if k_src == 0:
                v_list.append(torch.zeros((M,), device=device, dtype=dtype))
                dr_list.append(torch.full((M,), 0.5, device=device, dtype=dtype))
            else:
                idx = torch.randint(0, k_src, (M,), device=device, generator=gen)
                v_list.append(v_src[idx])
                dr_list.append(dr_src[idx])
        v_m = torch.stack(v_list, dim=0)  # [B, M]
        dr_m = torch.stack(dr_list, dim=0)  # [B, M]

        # Precompute source A continuum viscosity & Faxen mobility when Tier (b) fluid scaling is enabled
        if self.use_analytical_fluid_scaling:
            t_a = (
                source_phys_spec.temperature_c.to(device=device, dtype=dtype).view(-1, 1)
                if (source_phys_spec is not None and source_phys_spec.temperature_c is not None)
                else torch.full((B, 1), float(DEFAULT_ROOM_TEMP_C), device=device, dtype=dtype)
            )
            if t_a.shape[0] == 1 and B > 1:
                t_a = t_a.expand(B, 1)
            t_b = (
                target_phys_spec.temperature_c.to(device=device, dtype=dtype).view(-1, 1)
                if (target_phys_spec is not None and target_phys_spec.temperature_c is not None)
                else torch.full((B, 1), float(DEFAULT_ROOM_TEMP_C), device=device, dtype=dtype)
            )
            if t_b.shape[0] == 1 and B > 1:
                t_b = t_b.expand(B, 1)
            visc_ratio = (_water_viscosity_mpa_s(t_a) / _water_viscosity_mpa_s(t_b).clamp(min=1e-4)).clamp(0.25, 4.0)
            h_a = (
                source_phys_spec.height_um.to(device=device, dtype=dtype).view(-1, 1)
                if (source_phys_spec is not None and source_phys_spec.height_um is not None)
                else torch.full((B, 1), float(UNCONFINED_HEIGHT_UM), device=device, dtype=dtype)
            )
            if h_a.shape[0] == 1 and B > 1:
                h_a = h_a.expand(B, 1)
            mob_a = _faxen_midplane_mobility(h_a)  # [B, 1]
        else:
            visc_ratio = torch.ones((B, 1), device=device, dtype=dtype)
            mob_a = torch.ones((B, 1), device=device, dtype=dtype)

        pos_0 = sample_initial_positions_in_geometry(
            geometry=geometry,
            batch_size=B,
            num_particles=M,
            device=device,
            dtype=dtype,
            generator=gen,
        )
        theta_0 = (torch.rand((B, M), device=device, dtype=dtype, generator=gen) * 2.0 - 1.0) * math.pi
        zeta_z = torch.rand((B, M, 1), device=device, dtype=dtype, generator=gen) * 2.0 - 1.0
        alpha_z_m = (1.5 * (1.0 - zeta_z * zeta_z)).clamp(0.0, 1.5)

        r_cur = pos_0.clone()
        theta_cur = theta_0.clone()
        pred_positions = torch.zeros((B, M, horizon_steps, 2), device=device, dtype=dtype)
        pred_disp_mean = torch.zeros((B, M, horizon_steps, 2), device=device, dtype=dtype)
        pred_disp_std = torch.zeros((B, M, horizon_steps, 2), device=device, dtype=dtype)
        pred_mode_logits = torch.zeros((B, M, horizon_steps, 4), device=device, dtype=dtype)
        pred_mode_logits[..., 0] = 1.0

        dr_m_eff = (dr_m * visc_ratio).clamp(min=self.min_dr, max=self.max_dr)
        sigma_theta = torch.sqrt(2.0 * dr_m_eff * dt_val)
        az_s_m = alpha_z_m.squeeze(-1)
        for h in range(horizon_steps):
            u_vel_b, omega_z_b, strain_2d_b, _ = evaluate_carrier_flow_field_um_s(
                r_cur, geometry=geometry, phys_spec=target_phys_spec, dt=dt_val
            )
            flow_adv_b = (alpha_z_m * u_vel_b) * dt_val
            ex = torch.cos(theta_cur)
            ey = torch.sin(theta_cur)
            dth_jeff_b = (
                0.5 * (az_s_m * omega_z_b)
                + self.jeffery_alpha * (-ex * ey * (az_s_m * strain_2d_b[..., 0]) + (ex * ex - ey * ey) * (az_s_m * strain_2d_b[..., 1]))
            ) * dt_val

            if self.use_analytical_fluid_scaling:
                h_loc_b = query_local_height_um(
                    r_cur, geometry=geometry, phys_spec=target_phys_spec, default_height_um=UNCONFINED_HEIGHT_UM
                ).squeeze(-1)
                mob_b = _faxen_midplane_mobility(h_loc_b)
                v_step_m = v_m * visc_ratio * (mob_b / mob_a.clamp(min=1e-4)).clamp(0.10, 4.0)
            else:
                v_step_m = v_m

            if self.stochastic:
                noise_th = torch.randn(theta_cur.shape, device=device, dtype=dtype, generator=gen)
                theta_cand = theta_cur + dth_jeff_b + sigma_theta * noise_th
                step_vec = torch.stack([torch.cos(theta_cand), torch.sin(theta_cand)], dim=-1)
                disp_raw = (v_step_m * dt_val).unsqueeze(-1) * step_vec
            else:
                decay = torch.exp(-dr_m_eff * ((h + 1) * dt_val))
                theta_cand = theta_cur + dth_jeff_b
                step_vec = torch.stack([torch.cos(theta_cand), torch.sin(theta_cand)], dim=-1)
                disp_raw = (v_step_m * dt_val * decay).unsqueeze(-1) * step_vec

            disp_h, theta_next = apply_ciliary_wall_interaction(
                pos_t=r_cur,
                disp_raw=disp_raw,
                geometry=geometry,
                r_steric=self.r_steric,
                ciliary_scatter_deg=self.ciliary_scatter_deg,
                wall_glide_prob=self.wall_glide_prob,
                dt=dt_val,
                stochastic=self.stochastic,
                training_relaxed=False,
                generator=gen,
                theta_in=theta_cand,
                flow_adv=flow_adv_b,
            )
            r_cur = r_cur + disp_h
            theta_cur = theta_next
            pred_disp_mean[:, :, h, :] = disp_h
            pred_positions[:, :, h, :] = r_cur
            step_sigma = (v_step_m * dt_val).unsqueeze(-1) * torch.sqrt(
                (1.0 - torch.exp(-2.0 * dr_m_eff * ((h + 1) * dt_val))).clamp(min=1e-4)
            ).unsqueeze(-1)
            pred_disp_std[:, :, h, :] = step_sigma.clamp(min=0.1)

        sampled_positions = pred_positions.unsqueeze(1)
        valid_m = torch.ones((B, M), device=device, dtype=torch.bool)
        dens, pass_r, trap_r = _compute_spatial_density_and_rates(
            pred_positions, pred_mode_logits, valid_m, geometry=geometry
        )
        return RolloutOutput(
            pred_positions=pred_positions,
            pred_disp_mean=pred_disp_mean,
            pred_disp_std=pred_disp_std,
            pred_mode_logits=pred_mode_logits,
            spatial_density=dens,
            passage_rate=pass_r,
            trapping_rate=trap_r,
            sampled_positions=sampled_positions,
        )


class B3c_Confined_ABP_Lubrication_MuT(B3b_Confined_Ciliary_ABP):
    """
    Baseline B3c (Tier-2 Mechanistic Counterfactual Baseline):
    Confined-Ciliary-ABP + Analytical Parallel-Wall Faxen Hydrodynamic Lubrication M_Faxen(H)
    + Pure-Water IAPWS Viscosity Scaling mu_w(T_A) / mu_w(T_B).
    """

    def __init__(self, **kwargs: Any) -> None:
        kwargs["use_analytical_fluid_scaling"] = True
        super().__init__(**kwargs)


# =============================================================================
# B4: Unconditioned Autoregressive GRU Trajectory Predictor
# =============================================================================


class B4_Unconditioned_TrajPredictor(nn.Module):
    """
    Baseline B4: Autoregressive GRU trajectory predictor conditioned ONLY on
    local kinematic history (no probed `z_env`, no `z_trait`, no `Geometry2D`).
    """

    def __init__(
        self,
        in_dim: int = 16,
        hidden_dim: int = 128,
        obs_steps: int = OBS_STEPS,
        default_dt: float = 0.05,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.obs_steps = obs_steps
        self.default_dt = default_dt

        self.ctx_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.ctx_gru = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=True)

        self.step_in_proj = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.GELU(),
        )
        self.roll_gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.disp_mean_head = nn.Linear(hidden_dim, 2)
        self.disp_raw_std_head = nn.Linear(hidden_dim, 2)
        self.mode_head = nn.Linear(hidden_dim, 4)

    def rollout(
        self,
        obs: TopDownObservationBatch,
        obs_steps: Optional[int] = None,
        horizon_steps: int = H_STEPS,
        geometry: Optional[Geometry2D] = None,
    ) -> RolloutOutput:
        obs.validate()
        steps = obs_steps if obs_steps is not None else self.obs_steps
        ctx = obs.blind_copy().slice_time(0, steps)
        x_kin = compute_kinematic_features(ctx)  # [B, N, T_ctx, 16]
        B, N, T, _ = x_kin.shape
        device, dtype = x_kin.device, x_kin.dtype

        h_in = self.ctx_proj(x_kin.reshape(B * N, T, self.in_dim))
        out_seq, _ = self.ctx_gru(h_in)  # [B*N, T, D]
        m_flat = ctx.mask.reshape(B * N, T)
        t_idx = torch.arange(T, device=device).unsqueeze(0).expand(B * N, T)
        last_idx = torch.where(m_flat, t_idx, torch.full_like(t_idx, -1)).max(dim=-1).values.clamp(min=0)
        h_state = out_seq[torch.arange(B * N, device=device), last_idx]  # [B*N, D]

        r_cur, disp_last, theta_last, _ = _get_last_valid_state(ctx.positions, ctx.times, ctx.mask)
        disp_last_f = disp_last.reshape(B * N, 2)
        d_norm0 = disp_last_f / torch.norm(disp_last_f, dim=-1, keepdim=True).clamp(min=1e-4)
        prev_feat = torch.cat([disp_last_f / 10.0, d_norm0], dim=-1)  # [B*N, 4]

        pred_positions = torch.zeros((B, N, horizon_steps, 2), device=device, dtype=dtype)
        pred_disp_mean = torch.zeros((B, N, horizon_steps, 2), device=device, dtype=dtype)
        pred_disp_std = torch.zeros((B, N, horizon_steps, 2), device=device, dtype=dtype)
        pred_mode_logits = torch.zeros((B, N, horizon_steps, 4), device=device, dtype=dtype)

        r_flat = r_cur.reshape(B * N, 2)
        for h in range(horizon_steps):
            step_emb = self.step_in_proj(prev_feat)
            h_state = self.roll_gru(step_emb, h_state)
            d_mean = self.disp_mean_head(h_state)  # [B*N, 2] in um
            d_std = F.softplus(self.disp_raw_std_head(h_state)) + 1e-3
            m_logits = self.mode_head(h_state)

            r_flat = r_flat + d_mean
            pred_disp_mean[:, :, h, :] = d_mean.reshape(B, N, 2)
            pred_disp_std[:, :, h, :] = d_std.reshape(B, N, 2)
            pred_mode_logits[:, :, h, :] = m_logits.reshape(B, N, 4)
            pred_positions[:, :, h, :] = r_flat.reshape(B, N, 2)

            d_norm = d_mean / torch.norm(d_mean, dim=-1, keepdim=True).clamp(min=1e-4)
            prev_feat = torch.cat([d_mean / 10.0, d_norm], dim=-1)

        dens, pass_r, trap_r = _compute_spatial_density_and_rates(
            pred_positions, pred_mode_logits, ctx.traj_mask, geometry=geometry
        )
        return RolloutOutput(
            pred_positions=pred_positions,
            pred_disp_mean=pred_disp_mean,
            pred_disp_std=pred_disp_std,
            pred_mode_logits=pred_mode_logits,
            spatial_density=dens,
            passage_rate=pass_r,
            trapping_rate=trap_r,
        )

    def forward(
        self,
        obs: TopDownObservationBatch,
        obs_steps: Optional[int] = None,
        horizon_steps: int = H_STEPS,
        geometry: Optional[Geometry2D] = None,
    ) -> Dict[str, Any]:
        return {
            "rollout": self.rollout(
                obs, obs_steps=obs_steps, horizon_steps=horizon_steps, geometry=geometry
            )
        }
