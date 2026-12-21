"""Module 2: In-Context Dual-Axis Trait-Environment Disentangled Probe."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from algae_probe.contracts import (
    CONTINUOUS_TARGET_NAMES,
    DISCRETE_TASKS,
    Geometry2D,
    PerceptionOutput,
    ProbeOutput,
    SpatialFieldProbeOutput,
    TopDownObservationBatch,
    query_sdf_and_normal,
)
from algae_probe.data.kinematics import compute_kinematic_features
from algae_probe.models.calibration import (
    CONFORMAL_TR_OOD_ALPHA,
    MAX_TARGET_PROTOTYPES,
    PostHocCalibrator,
    VALID_CAL_MODES,
)

SE2_DESC_DIM = 28
CLOUD_DESC_DIM = 8
TRAIT_RAW_DIM = 8
KNOWN_GEOM_DESC_DIM = 8
NUM_CONT_ENS_HEADS = 4
CONT_STD_FLOOR = 0.10


def _masked_moments_and_max(
    x: torch.Tensor,
    mask: torch.Tensor,
    dim: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute numerically safe (masked_mean, masked_std, masked_max) along `dim`.
    Handles all-False masks and single-element masks without NaNs.
    """
    m_f = mask.to(x.dtype).unsqueeze(-1)
    count = m_f.sum(dim=dim)
    has_valid = count > 0.5
    denom = count.clamp(min=1.0)

    mean = (x * m_f).sum(dim=dim) / denom
    diff_sq = ((x - mean.unsqueeze(dim)) ** 2) * m_f
    var = diff_sq.sum(dim=dim) / denom
    std = torch.sqrt(var + 1e-6) * (count > 1.5).to(x.dtype)

    m_exp = mask.unsqueeze(-1).expand_as(x)
    x_for_max = x.masked_fill(~m_exp, -1e4)
    mx = torch.where(has_valid, x_for_max.max(dim=dim).values, torch.zeros_like(mean))
    return mean, std, mx


def _masked_quantiles_time(
    x: torch.Tensor,
    mask: torch.Tensor,
    quantiles: Tuple[float, ...] = (0.25, 0.50, 0.75),
) -> Tuple[torch.Tensor, ...]:
    """
    Compute exact masked quantiles along time dim=2 on [B, N, T, D].
    Uses finite sentinel fill in fp32 so all-False trajectories yield exact 0.0 without NaN/Inf.
    """
    B, N, T, D = x.shape
    x_fp32 = x.float()
    m_exp = mask.unsqueeze(-1).expand(B, N, T, D)
    count = mask.sum(dim=2, keepdim=True)  # [B, N, 1]
    has_valid = (count > 0).expand(B, N, D)

    valid_max = x_fp32.masked_fill(~m_exp, -1e4).max(dim=2, keepdim=True).values
    sentinel = valid_max + 10.0
    x_filled = torch.where(m_exp, x_fp32, sentinel)
    x_sorted, _ = torch.sort(x_filled, dim=2)

    outs = []
    for q in quantiles:
        idx = torch.round(q * (count - 1).clamp(min=0).float()).long().clamp(0, max(T - 1, 0))
        idx_exp = idx.unsqueeze(-1).expand(B, N, 1, D)
        q_val = x_sorted.gather(dim=2, index=idx_exp).squeeze(2)
        q_val = torch.where(has_valid, q_val, torch.zeros_like(q_val))
        outs.append(q_val.to(x.dtype))
    return tuple(outs)


def _masked_median_set(x: torch.Tensor, traj_mask: torch.Tensor) -> torch.Tensor:
    """
    Exact permutation-invariant coordinate-wise masked median across N trajectories [B, N, D] -> [B, D].
    Provides a 50%-breakdown robust consensus anchor against dead-cell / tracking-glitch outliers.
    """
    B, N, D = x.shape
    x_fp32 = x.float()
    m_exp = traj_mask.unsqueeze(-1).expand(B, N, D)
    count = traj_mask.sum(dim=1, keepdim=True)  # [B, 1]
    has_valid = (count > 0).expand(B, D)

    valid_max = x_fp32.masked_fill(~m_exp, -1e4).max(dim=1, keepdim=True).values
    sentinel = valid_max + 100.0
    x_filled = torch.where(m_exp, x_fp32, sentinel)
    x_sorted, _ = torch.sort(x_filled, dim=1)

    lo_idx = ((count - 1).clamp(min=0) // 2).long().clamp(0, max(N - 1, 0))
    hi_idx = (count.clamp(min=1) // 2).minimum((count - 1).clamp(min=0)).long().clamp(0, max(N - 1, 0))
    lo_val = x_sorted.gather(dim=1, index=lo_idx.unsqueeze(-1).expand(B, 1, D)).squeeze(1)
    hi_val = x_sorted.gather(dim=1, index=hi_idx.unsqueeze(-1).expand(B, 1, D)).squeeze(1)
    med = 0.5 * (lo_val + hi_val)
    med = torch.where(has_valid, med, torch.zeros_like(med))
    return med.to(x.dtype)


def _masked_quantile_set(x: torch.Tensor, traj_mask: torch.Tensor, q: float = 0.85) -> torch.Tensor:
    """Exact permutation-invariant coordinate-wise masked quantile across N trajectories [B, N, D] -> [B, D]."""
    B, N, D = x.shape
    x_fp32 = x.float()
    m_exp = traj_mask.unsqueeze(-1).expand(B, N, D)
    count = traj_mask.sum(dim=1, keepdim=True)  # [B, 1]
    has_valid = (count > 0).expand(B, D)

    valid_max = x_fp32.masked_fill(~m_exp, -1e4).max(dim=1, keepdim=True).values
    sentinel = valid_max + 100.0
    x_filled = torch.where(m_exp, x_fp32, sentinel)
    x_sorted, _ = torch.sort(x_filled, dim=1)

    max_idx = (count - 1).clamp(min=0)
    pos = q * max_idx.float()
    lo_idx = torch.floor(pos).long().clamp(0, max(N - 1, 0))
    hi_idx = torch.ceil(pos).long().minimum(max_idx.long()).clamp(0, max(N - 1, 0))
    frac = pos - lo_idx.float()

    lo_val = x_sorted.gather(dim=1, index=lo_idx.unsqueeze(-1).expand(B, 1, D)).squeeze(1)
    hi_val = x_sorted.gather(dim=1, index=hi_idx.unsqueeze(-1).expand(B, 1, D)).squeeze(1)
    q_val = lo_val + frac * (hi_val - lo_val)
    q_val = torch.where(has_valid, q_val, torch.zeros_like(q_val))
    return q_val.to(x.dtype)


def compute_se2_trajectory_descriptors(
    obs_blind: Optional[TopDownObservationBatch],
    mask: torch.Tensor,
    traj_mask: torch.Tensor,
    out_dtype: torch.dtype = torch.float32,
    beta_v: Optional[torch.Tensor] = None,
    beta_omega: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Compute 28 strictly SE(2)-invariant (translation- & rotation-invariant), blind-geometry
    multi-horizon excursion, speed, rotational/chiral, persistence, and Z-dropout descriptors
    per trajectory in float64.

    When `beta_v` and `beta_omega` are supplied (anisotropic cargo/batch calibration), ONLY
    propulsion speed and rotational rate descriptors are renormalized, while spatial excursion
    spans (`rg`, `span_maj`, `span_min`, `rmsd_lags`) remain invariant in physical micrometers.
    """
    B, N, T = mask.shape
    device = mask.device
    if obs_blind is None or T < 2:
        return torch.zeros((B, N, SE2_DESC_DIM), device=device, dtype=out_dtype)

    pos = obs_blind.positions[:, :, :T, :].to(torch.float64)
    times = obs_blind.times[:, :, :T].to(torch.float64)
    eff_m = mask & traj_mask.unsqueeze(-1)
    step_m = eff_m[:, :, 1:] & eff_m[:, :, :-1]

    bv = (
        beta_v.to(device=device, dtype=torch.float64).clamp(0.10, 4.0).view(-1, 1)
        if beta_v is not None
        else None
    )
    bw = (
        beta_omega.to(device=device, dtype=torch.float64).clamp(0.10, 4.0).view(-1, 1)
        if beta_omega is not None
        else None
    )

    dr = torch.where(
        step_m.unsqueeze(-1),
        pos[:, :, 1:, :] - pos[:, :, :-1, :],
        torch.zeros((B, N, T - 1, 2), device=device, dtype=torch.float64),
    )
    dt = torch.where(
        step_m,
        (times[:, :, 1:] - times[:, :, :-1]).clamp(min=1e-4),
        torch.full((B, N, T - 1), 0.05, device=device, dtype=torch.float64),
    )

    # Strictly translation-invariant relative path r_rel_0 = (0, 0)
    rel_pos = torch.cat(
        [torch.zeros((B, N, 1, 2), device=device, dtype=torch.float64), torch.cumsum(dr, dim=2)],
        dim=2,
    )
    cnt = eff_m.to(torch.float64).sum(dim=2).clamp(min=1.0)  # [B, N]
    mean_p = (rel_pos * eff_m.unsqueeze(-1).to(torch.float64)).sum(dim=2) / cnt.unsqueeze(-1)
    p_c = (rel_pos - mean_p.unsqueeze(2)) * eff_m.unsqueeze(-1).to(torch.float64)

    # Closed-form SE(2)-invariant 2x2 covariance eigenvalues (principal excursion spans)
    cxx = (p_c[..., 0] ** 2).sum(dim=2) / cnt
    cyy = (p_c[..., 1] ** 2).sum(dim=2) / cnt
    cxy = (p_c[..., 0] * p_c[..., 1]).sum(dim=2) / cnt
    tr = (cxx + cyy).clamp(min=0.0)
    diff_c = cxx - cyy
    disc = torch.sqrt(diff_c * diff_c + 4.0 * cxy * cxy + 1e-16)
    lam1 = (0.5 * (tr + disc)).clamp(min=0.0)
    lam2 = (0.5 * (tr - disc)).clamp(min=0.0)

    rg = torch.sqrt(tr + 1e-12)
    span_maj = 2.0 * torch.sqrt(lam1 + 1e-12)
    span_min = 2.0 * torch.sqrt(lam2 + 1e-12)
    aniso = span_min / (span_maj + 1.0)

    net_vec = dr.sum(dim=2)
    net_disp = torch.sqrt((net_vec * net_vec).sum(dim=-1) + 1e-12)
    step_len = torch.sqrt((dr * dr).sum(dim=-1) + 1e-16) * step_m.to(torch.float64)
    total_path = step_len.sum(dim=2)
    global_straight = torch.where(
        total_path > 1e-2,
        (net_disp / total_path.clamp(min=1e-4)).clamp(0.0, 1.0),
        torch.zeros_like(total_path),
    )

    # Geometry-preserving rate-space cargo renormalization (Pillar 3.1):
    # Under physical cargo or viscous damping (beta_omega <= 1.25 * beta_v), turning radius R_c = v/|omega|
    # does not contract, so swimmers span the true physical chamber bounds (g_iso -> 0, zero spatial distortion).
    # Only when turning radius contracts sharply (beta_omega / beta_v > 1.35, e.g. fixed-step-angle trajectory
    # contraction) does relative excursion r(t) - r(0) scale down.
    if bv is not None:
        bw_eff = bw if bw is not None else bv
        curv_shrink = bw_eff / bv.clamp(min=0.05)
        g_iso = torch.sigmoid((curv_shrink - 1.35) / 0.05)
        spatial_gain = bv.pow(-g_iso)
        rg = rg * spatial_gain
        span_maj = span_maj * spatial_gain
        span_min = span_min * spatial_gain
        net_disp = net_disp * spatial_gain
    else:
        spatial_gain = None

    # Multi-lag RMSD at lags (2, 5, 10, 20) steps & diffusive scaling exponent alpha
    rmsd_lags = []
    msd_vals = {}
    for lag in (2, 5, 10, 20):
        if T > lag:
            m_lag = eff_m[:, :, lag:] & eff_m[:, :, :-lag]
            d_lag = rel_pos[:, :, lag:, :] - rel_pos[:, :, :-lag, :]
            sq_lag = ((d_lag * d_lag).sum(dim=-1)) * m_lag.to(torch.float64)
            c_lag = m_lag.to(torch.float64).sum(dim=2)
            msd_l = torch.where(c_lag > 0.5, sq_lag.sum(dim=2) / c_lag.clamp(min=1.0), torch.zeros_like(c_lag))
        else:
            msd_l = torch.zeros((B, N), device=device, dtype=torch.float64)
        msd_vals[lag] = msd_l
        rmsd_val = torch.sqrt(msd_l + 1e-12)
        if bv is not None:
            lag_gain = (1.0 / bv) if lag == 2 else (spatial_gain if spatial_gain is not None else 1.0)
            rmsd_val = rmsd_val * lag_gain
        rmsd_lags.append(rmsd_val / 100.0)

    has_msd = (msd_vals[2] > 1e-4) & (msd_vals[10] > 1e-4)
    alpha_msd = torch.where(
        has_msd,
        ((torch.log(msd_vals[10].clamp(min=1e-6)) - torch.log(msd_vals[2].clamp(min=1e-6))) / math.log(5.0)).clamp(0.0, 2.5),
        torch.zeros_like(rg),
    )

    # Step speed moments & quantiles (renormalized by beta_v when calibrating cargo drag)
    speed = torch.where(step_m, step_len / dt, torch.zeros_like(step_len))
    if bv is not None:
        speed = speed / bv.unsqueeze(-1)
    step_cnt = step_m.to(torch.float64).sum(dim=2).clamp(min=1.0)
    sp_mean = (speed * step_m.to(torch.float64)).sum(dim=2) / step_cnt
    sp_var = (((speed - sp_mean.unsqueeze(-1)) ** 2) * step_m.to(torch.float64)).sum(dim=2) / step_cnt
    sp_std = torch.sqrt(sp_var + 1e-8) * (step_cnt > 1.5).to(torch.float64)

    sp_q10, sp_q50, sp_q90 = _masked_quantiles_time(
        speed.unsqueeze(-1).to(torch.float32), step_m, quantiles=(0.10, 0.50, 0.90)
    )

    # Rotational & multi-lag directional persistence descriptors (crucial for thermal/light/chiral regimes)
    floor_um = 0.25 * (torch.minimum(bv, torch.ones_like(bv)).unsqueeze(-1) if bv is not None else 1.0)
    full_um = 0.56 * (torch.minimum(bv, torch.ones_like(bv)).unsqueeze(-1) if bv is not None else 1.0)
    moving = step_m & (step_len > floor_um)
    cos_h = torch.where(moving, dr[..., 0] / step_len.clamp(min=1e-8), torch.zeros_like(step_len))
    sin_h = torch.where(moving, dr[..., 1] / step_len.clamp(min=1e-8), torch.zeros_like(step_len))

    if T >= 3:
        turn_m = moving[:, :, 1:] & moving[:, :, :-1]
        min_sl = torch.minimum(step_len[:, :, 1:], step_len[:, :, :-1])
        t_gate = ((min_sl - floor_um) / (full_um - floor_um + 1e-8)).clamp(0.0, 1.0)
        cross = sin_h[:, :, 1:] * cos_h[:, :, :-1] - cos_h[:, :, 1:] * sin_h[:, :, :-1]
        dot = cos_h[:, :, 1:] * cos_h[:, :, :-1] + sin_h[:, :, 1:] * sin_h[:, :, :-1]
        dth = torch.atan2(cross, dot) * t_gate
        om = torch.where(turn_m, dth / dt[:, :, 1:], torch.zeros_like(dth))
        if bw is not None:
            om = om / bw.unsqueeze(-1)
        abs_om = om.abs()
        turn_cnt = turn_m.to(torch.float64).sum(dim=2).clamp(min=1.0)
        om_abs_mean = (abs_om * turn_m.to(torch.float64)).sum(dim=2) / turn_cnt
        om_abs_var = (((abs_om - om_abs_mean.unsqueeze(-1)) ** 2) * turn_m.to(torch.float64)).sum(dim=2) / turn_cnt
        om_abs_std = torch.sqrt(om_abs_var + 1e-8) * (turn_cnt > 1.5).to(torch.float64)
        om_sig_mean = (om * turn_m.to(torch.float64)).sum(dim=2) / turn_cnt
        om_q50, om_q90 = _masked_quantiles_time(
            abs_om.unsqueeze(-1).to(torch.float32), turn_m, quantiles=(0.50, 0.90)
        )
        om_q50_f = om_q50.squeeze(-1).to(torch.float64)
        om_q90_f = om_q90.squeeze(-1).to(torch.float64)
    else:
        om_abs_mean = torch.zeros_like(sp_mean)
        om_abs_std = torch.zeros_like(sp_mean)
        om_sig_mean = torch.zeros_like(sp_mean)
        om_q50_f = torch.zeros_like(sp_mean)
        om_q90_f = torch.zeros_like(sp_mean)

    chiral_idx = om_sig_mean.abs() / (om_abs_mean + 0.25)

    pers_means = []
    for lag in (1, 2, 4):
        if T - 1 > lag:
            lm = moving[:, :, lag:] & moving[:, :, :-lag]
            dk = (cos_h[:, :, lag:] * cos_h[:, :, :-lag] + sin_h[:, :, lag:] * sin_h[:, :, :-lag]).clamp(-1.0, 1.0)
            if bw is not None:
                ak = (torch.acos(dk.clamp(-1.0 + 1e-7, 1.0 - 1e-7)) / bw.unsqueeze(-1)).clamp(0.0, math.pi)
                dk = torch.cos(ak)
            lc = lm.to(torch.float64).sum(dim=2)
            pm = torch.where(lc > 0.5, (dk * lm.to(torch.float64)).sum(dim=2) / lc.clamp(min=1.0), torch.zeros_like(lc))
        else:
            pm = torch.zeros_like(sp_mean)
        pers_means.append(pm)

    # Z-defocus gap transition rate & log active duration (informs reliability on fragmented tracklets)
    mask_changes = (eff_m[:, :, 1:] != eff_m[:, :, :-1]).to(torch.float64).sum(dim=2)
    gap_rate = (mask_changes / float(max(T - 1, 1))).clamp(0.0, 1.0)

    desc = torch.stack(
        [
            rg / 100.0,
            span_maj / 100.0,
            span_min / 100.0,
            torch.log1p(span_maj / 20.0),
            torch.log1p(span_min / 20.0),
            aniso,
            net_disp / 100.0,
            global_straight,
            rmsd_lags[0],
            rmsd_lags[1],
            rmsd_lags[2],
            rmsd_lags[3],
            alpha_msd / 2.0,
            sp_mean / 100.0,
            sp_std / 100.0,
            sp_q10.squeeze(-1).to(torch.float64) / 100.0,
            sp_q50.squeeze(-1).to(torch.float64) / 100.0,
            sp_q90.squeeze(-1).to(torch.float64) / 100.0,
            om_abs_mean / 10.0,
            om_abs_std / 10.0,
            om_q50_f / 10.0,
            om_q90_f / 10.0,
            om_sig_mean / 10.0,
            chiral_idx,
            pers_means[0],
            pers_means[1],
            pers_means[2],
            gap_rate,
        ],
        dim=-1,
    )
    valid_f = (traj_mask & eff_m.any(dim=-1)).unsqueeze(-1).to(torch.float64)
    return (desc * valid_f).to(out_dtype)


def compute_weighted_se2_cloud_descriptors(
    obs_blind: Optional[TopDownObservationBatch],
    mask: torch.Tensor,
    traj_mask: torch.Tensor,
    w_traj: torch.Tensor,
    out_dtype: torch.dtype = torch.float32,
    beta_v: Optional[torch.Tensor] = None,
    beta_omega: Optional[torch.Tensor] = None,
    se2_desc: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Compute 8 strictly SE(2)-invariant (translation- & rotation-invariant), permutation-invariant,
    blind-geometry collective FOV cloud descriptors in float64 using trajectory reliability weights `w_traj`.

    By Proposition 1 (Elliptical Second-Moment Identifiability), for swimmers occupying an elliptical
    microchamber of diameters (D_maj, D_min) = (2 R_x, 2 R_y), the eigenvalues (lambda_1, lambda_2)
    of the reliability-weighted spatial covariance satisfy 4*sqrt(lambda_1) = D_maj and 4*sqrt(lambda_2) = D_min,
    while subtracting the float64 weighted centroid guarantees exact invariance to (+10000, -10000) shifts.
    """
    B, N, T = mask.shape
    device = mask.device
    if obs_blind is None or T < 1:
        return torch.zeros((B, CLOUD_DESC_DIM), device=device, dtype=out_dtype)

    pos = obs_blind.positions[:, :, :T, :].to(torch.float64)
    eff_m = mask & traj_mask.unsqueeze(-1)
    if beta_v is not None and T > 1:
        bv_c = beta_v.to(device=device, dtype=torch.float64).clamp(0.10, 4.0).view(-1, 1, 1, 1)
        bw_c = (
            beta_omega.to(device=device, dtype=torch.float64).clamp(0.10, 4.0).view(-1, 1, 1, 1)
            if beta_omega is not None
            else bv_c
        )
        g_iso_c = torch.sigmoid(((bw_c / bv_c.clamp(min=0.05)) - 1.35) / 0.05)
        r0 = pos[:, :, 0:1, :]
        pos = r0 + bv_c.pow(-g_iso_c) * (pos - r0)
    m_f = eff_m.to(torch.float64)
    t_cnt = m_f.sum(dim=2, keepdim=True).clamp(min=1.0)

    w64 = (w_traj.to(torch.float64) * traj_mask.to(torch.float64)).clamp(min=0.0)
    w_frame = (w64.unsqueeze(-1) / t_cnt) * m_f  # [B, N, T]
    w_tot = w_frame.sum(dim=(1, 2), keepdim=True).clamp(min=1e-12)
    w_norm = w_frame / w_tot  # [B, N, T] summing to 1.0 on non-empty batches

    # Exact float64 translation-invariant centering around reliability-weighted FOV centroid
    centroid = (pos * w_norm.unsqueeze(-1)).sum(dim=(1, 2), keepdim=True)  # [B, 1, 1, 2]
    dp = (pos - centroid) * m_f.unsqueeze(-1)

    cxx = (w_norm * (dp[..., 0] ** 2)).sum(dim=(1, 2))
    cyy = (w_norm * (dp[..., 1] ** 2)).sum(dim=(1, 2))
    cxy = (w_norm * dp[..., 0] * dp[..., 1]).sum(dim=(1, 2))

    tr = (cxx + cyy).clamp(min=0.0)
    diff = cxx - cyy
    disc = torch.sqrt(diff * diff + 4.0 * cxy * cxy + 1e-16)
    lam1 = (0.5 * (tr + disc)).clamp(min=0.0)
    lam2 = (0.5 * (tr - disc)).clamp(min=0.0)

    d_maj_est = 4.0 * torch.sqrt(lam1 + 1e-12)
    d_min_est = 4.0 * torch.sqrt(lam2 + 1e-12)
    cloud_rg = torch.sqrt(tr + 1e-12)
    aspect = d_min_est / (d_maj_est + 1.0)

    # Inter-trajectory centroid dispersion (distinguishes co-localized chamber vs single moving track)
    traj_cent = (pos * m_f.unsqueeze(-1)).sum(dim=2) / t_cnt  # [B, N, 2]
    tc_diff = traj_cent - centroid.squeeze(2)
    inter_rg = torch.sqrt((w64 * ((tc_diff * tc_diff).sum(dim=-1))).sum(dim=1) / w64.sum(dim=1).clamp(min=1e-12) + 1e-12)

    # Effective inverse-Herfindahl active inlier count N_eff = 1 / sum(w_n^2)
    w_sum1 = w64.sum(dim=1).clamp(min=1e-12)
    w_p = w64 / w_sum1.unsqueeze(-1)
    n_eff = 1.0 / (w_p * w_p).sum(dim=1).clamp(min=1.0 / float(max(N, 1)))

    has_any = eff_m.reshape(B, -1).any(dim=-1).to(torch.float64).unsqueeze(-1)
    cloud_desc = torch.stack(
        [
            d_maj_est / 100.0,
            d_min_est / 100.0,
            torch.log1p(d_maj_est / 20.0),
            torch.log1p(d_min_est / 20.0),
            aspect,
            cloud_rg / 100.0,
            inter_rg / 100.0,
            torch.log(n_eff.clamp(min=1.0)) / math.log(16.0),
        ],
        dim=-1,
    )
    return (cloud_desc * has_any).to(out_dtype)


def compute_local_switching_traits(
    obs_blind: Optional[TopDownObservationBatch],
    mode_probs: torch.Tensor,
    mask: torch.Tensor,
    traj_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Extract 8 strictly local (Delta t <= 0.4s), chamber-geometry-free temporal switching &
    propulsion phenotype descriptors per cell (omitting global excursion radius R_g completely
    so microchamber walls D cannot clip R_g and leak environment geometry into z_trait!):
      0: log1p(median_speed)
      1: speed_iqr / (median_speed + 1.0)  (propulsion burstiness)
      2: signed_omega_mean / 5.0           (3D helical chirality / handedness)
      3: log1p(median_abs_omega)           (intrinsic turning rate)
      4: abs_omega_q90 / (median_abs_omega + 0.5) (sharp-tumble tail burstiness)
      5: local_pers_lag2                   (0.10s directional persistence)
      6: mode_switch_tv_rate               (framewise behavioral state-switching hazard rate)
      7: tumble_vs_run_propensity          (pi_tumble / (pi_run + pi_tumble + 0.05))
    """
    B, N, T, _ = mode_probs.shape
    device = mode_probs.device
    eff_m = mask & traj_mask.unsqueeze(-1)

    # Switching transition rate & tumble propensity from Module 1 soft mode posteriors
    mp = mode_probs.float()
    m_f = eff_m.float()
    f_cnt = m_f.sum(dim=2).clamp(min=1.0)
    mean_modes = (mp * m_f.unsqueeze(-1)).sum(dim=2) / f_cnt.unsqueeze(-1)  # [B, N, 4]
    tumble_prop = mean_modes[..., 1] / (mean_modes[..., 0] + mean_modes[..., 1] + mean_modes[..., 2] + 0.05)

    if T >= 2:
        pm_pair = eff_m[:, :, 1:] & eff_m[:, :, :-1]
        tv_step = 0.5 * (mp[:, :, 1:, :] - mp[:, :, :-1, :]).abs().sum(dim=-1)
        p_cnt = pm_pair.float().sum(dim=2).clamp(min=1.0)
        switch_rate = (tv_step * pm_pair.float()).sum(dim=2) / p_cnt
    else:
        switch_rate = torch.zeros((B, N), device=device, dtype=torch.float32)

    if obs_blind is None or obs_blind.positions.shape[2] < 2 or T < 2:
        zeros = torch.zeros((B, N), device=device, dtype=torch.float32)
        raw8 = torch.stack(
            [zeros, zeros, zeros, zeros, zeros, zeros, switch_rate, tumble_prop], dim=-1
        )
        return raw8 * traj_mask.float().unsqueeze(-1)

    pos64 = obs_blind.positions[:, :, :T, :].to(torch.float64)
    tim64 = obs_blind.times[:, :, :T].to(torch.float64)
    sm64 = eff_m[:, :, 1:] & eff_m[:, :, :-1]
    dr64 = torch.where(
        sm64.unsqueeze(-1),
        pos64[:, :, 1:, :] - pos64[:, :, :-1, :],
        torch.zeros_like(pos64[:, :, 1:, :]),
    )
    dt64 = torch.where(
        sm64,
        (tim64[:, :, 1:] - tim64[:, :, :-1]).clamp(min=1e-4),
        torch.full_like(tim64[:, :, 1:], 0.05),
    )
    slen64 = torch.sqrt((dr64 * dr64).sum(dim=-1) + 1e-16) * sm64.to(torch.float64)
    sp = (slen64 / dt64).float()

    sp_q25, sp_q50, sp_q75 = _masked_quantiles_time(
        sp.unsqueeze(-1), sm64, quantiles=(0.25, 0.50, 0.75)
    )
    sp_med = sp_q50.squeeze(-1)
    sp_iqr_ratio = ((sp_q75.squeeze(-1) - sp_q25.squeeze(-1)).clamp(min=0.0) / (sp_med + 1.0)).clamp(0.0, 5.0)

    moving = sm64 & (slen64 > 0.12)
    cos_h = torch.where(moving, dr64[..., 0] / slen64.clamp(min=1e-8), torch.zeros_like(slen64))
    sin_h = torch.where(moving, dr64[..., 1] / slen64.clamp(min=1e-8), torch.zeros_like(slen64))

    if T >= 3:
        tm64 = moving[:, :, 1:] & moving[:, :, :-1]
        min_sl = torch.minimum(slen64[:, :, 1:], slen64[:, :, :-1])
        t_gate = ((min_sl - 0.12) / 0.18).clamp(0.0, 1.0)
        cross = sin_h[:, :, 1:] * cos_h[:, :, :-1] - cos_h[:, :, 1:] * sin_h[:, :, :-1]
        dot = cos_h[:, :, 1:] * cos_h[:, :, :-1] + sin_h[:, :, 1:] * sin_h[:, :, :-1]
        dth64 = torch.atan2(cross, dot) * t_gate
        om64 = torch.where(tm64, dth64 / dt64[:, :, 1:], torch.zeros_like(dth64))
        t_cnt = tm64.to(torch.float64).sum(dim=2).clamp(min=1.0)
        sig_om = ((om64 * tm64.to(torch.float64)).sum(dim=2) / t_cnt).float()
        abs_om = om64.abs().float()
        om_q50, om_q90 = _masked_quantiles_time(abs_om.unsqueeze(-1), tm64, quantiles=(0.50, 0.90))
        om_med = om_q50.squeeze(-1)
        om_burst = (om_q90.squeeze(-1) / (om_med + 0.5)).clamp(0.0, 6.0)
    else:
        sig_om = torch.zeros_like(sp_med)
        om_med = torch.zeros_like(sp_med)
        om_burst = torch.zeros_like(sp_med)

    if T >= 4:
        lm2 = moving[:, :, 2:] & moving[:, :, :-2]
        dk2 = (cos_h[:, :, 2:] * cos_h[:, :, :-2] + sin_h[:, :, 2:] * sin_h[:, :, :-2]).clamp(-1.0, 1.0)
        lc2 = lm2.to(torch.float64).sum(dim=2)
        pers2 = torch.where(lc2 > 0.5, (dk2 * lm2.to(torch.float64)).sum(dim=2) / lc2.clamp(min=1.0), torch.zeros_like(lc2)).float()
    else:
        pers2 = torch.zeros_like(sp_med)

    raw8 = torch.stack(
        [
            torch.log1p(sp_med.clamp(min=0.0)),
            sp_iqr_ratio,
            (sig_om / 5.0).clamp(-4.0, 4.0),
            torch.log1p(om_med.clamp(min=0.0)),
            om_burst,
            pers2,
            (switch_rate * 4.0).clamp(0.0, 4.0),
            tumble_prop.clamp(0.0, 1.0),
        ],
        dim=-1,
    )
    return raw8 * traj_mask.float().unsqueeze(-1)


def compute_e_break(
    obs_blind: Optional[TopDownObservationBatch],
    mask: torch.Tensor,
    traj_mask: torch.Tensor,
    se2_desc: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Legacy deterministic breakdown heuristic `E_break` [B, N].
    NOT used by `AlgaeProbe-WM` (which uses 100% learned Set Attention reliability gating);
    retained at module level exclusively so baseline `A3b_MeanPool_EbreakFilter` can be evaluated.
    """
    B, N = traj_mask.shape
    device = mask.device
    if obs_blind is None or obs_blind.positions.shape[2] < 3:
        return torch.zeros((B, N), device=device, dtype=torch.float32)

    T_cur = mask.shape[2]
    effective_mask = mask & traj_mask.unsqueeze(-1)
    n_valid = traj_mask.float().sum(dim=1, keepdim=True).clamp(min=1.0)

    p_b = obs_blind.positions[:, :, :T_cur, :].to(torch.float64)
    sm_b = effective_mask[:, :, 1:] & effective_mask[:, :, :-1]
    dr_b = torch.where(
        sm_b.unsqueeze(-1),
        p_b[:, :, 1:, :] - p_b[:, :, :-1, :],
        torch.zeros_like(p_b[:, :, 1:, :]),
    )
    slen_b = torch.sqrt((dr_b * dr_b).sum(dim=-1) + 1e-16) * sm_b.to(torch.float64)
    step_max = slen_b.max(dim=-1).values.float()
    step_med = _masked_quantiles_time(
        slen_b.float().unsqueeze(-1), sm_b, quantiles=(0.50,)
    )[0].squeeze(-1)
    jump_ratio = step_max / (step_med + 0.60)

    tm_b = sm_b[:, :, 1:] & sm_b[:, :, :-1]
    ac_num = ((dr_b[:, :, 1:, :] * dr_b[:, :, :-1, :]).sum(dim=-1) * tm_b.to(torch.float64)).sum(dim=-1)
    ac_den = ((dr_b[:, :, :-1, :] ** 2).sum(dim=-1) * tm_b.to(torch.float64)).sum(dim=-1).clamp(min=1e-8)
    lag1_ac = (ac_num / ac_den).float()

    if se2_desc is not None:
        rg_um = se2_desc[..., 0].float() * 100.0
    else:
        rel_p = torch.cumsum(dr_b, dim=2)
        cnt_s = sm_b.to(torch.float64).sum(dim=-1, keepdim=True).clamp(min=1.0)
        mean_p = (rel_p * sm_b.unsqueeze(-1).to(torch.float64)).sum(dim=2, keepdim=True) / cnt_s.unsqueeze(-1)
        pc = (rel_p - mean_p) * sm_b.unsqueeze(-1).to(torch.float64)
        rg_um = torch.sqrt((pc * pc).sum(dim=-1).sum(dim=-1) / cnt_s.squeeze(-1) + 1e-12).float()

    peer_smax = _masked_median_set(step_max.unsqueeze(-1), traj_mask)
    mad_smax = (
        _masked_median_set((step_max.unsqueeze(-1) - peer_smax.unsqueeze(1)).abs(), traj_mask) * 1.4826
        + 1.0
    )
    z_smax = (step_max - peer_smax) / mad_smax
    peer_ac = _masked_median_set(lag1_ac.unsqueeze(-1), traj_mask)
    peer_rg = _masked_median_set(rg_um.unsqueeze(-1), traj_mask)

    has_peers = (n_valid >= 4.0).float()
    jump_excess = F.relu(step_max - step_med - 24.0) / 8.0
    e_jump = (jump_excess ** 2) * (
        1.0 + 0.25 * F.relu(jump_ratio - 4.5) + 0.25 * has_peers * F.relu(z_smax - 3.5)
    )
    e_ac = 50.0 * (F.relu(-0.02 - lag1_ac) ** 2) * (peer_ac > 0.15).float() * has_peers
    e_dead = (
        25.0
        * (F.relu(0.15 - rg_um / (peer_rg + 1e-4)) ** 2)
        * (lag1_ac < 0.05).float()
        * (peer_rg > 2.0).float()
        * has_peers
    )
    return ((e_jump + e_ac + e_dead) * traj_mask.float()).to(torch.float32)


def compute_known_geometry_descriptors(
    obs_with_geom: Optional[TopDownObservationBatch],
    mask: torch.Tensor,
    traj_mask: torch.Tensor,
    out_dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Extract 8 SE(2)-invariant known-boundary descriptors `[B, 8]` and `has_known_contract` `[B, 1]`
    when 2D chip lateral boundary contract is explicitly supplied (`Geometry-Given Probing`, `obs.geometry is not None`).
    Explicitly distinguishes:
      - `is_open_lateral` (laterally unbounded slide/coverslip, e.g. vertical squeeze / open thermal slides)
      - `is_chan` (laterally bounded open straight channel of width W = d_min, streamwise unbounded)
      - `is_closed` (laterally closed circular/elliptical/polygon trap of axes D_maj >= D_min)
    Returns exact zeros whenever `obs_with_geom` or `obs_with_geom.geometry` is None (`Blind Probing`).
    """
    B, N, T = mask.shape
    device = mask.device
    zeros8 = torch.zeros((B, KNOWN_GEOM_DESC_DIM), device=device, dtype=out_dtype)
    zeros1 = torch.zeros((B, 1), device=device, dtype=out_dtype)
    if obs_with_geom is None or obs_with_geom.geometry is None:
        return zeros8, zeros1

    geom = obs_with_geom.geometry
    gtype = geom.geom_type
    has_known = torch.ones((B,), device=device, dtype=torch.float32)
    is_open_lat = torch.zeros((B,), device=device, dtype=torch.float32)
    is_chan = torch.zeros((B,), device=device, dtype=torch.float32)
    is_closed = torch.zeros((B,), device=device, dtype=torch.float32)
    d_maj = torch.zeros((B,), device=device, dtype=torch.float32)
    d_min = torch.zeros((B,), device=device, dtype=torch.float32)

    if gtype == "none":
        is_open_lat.fill_(1.0)
    elif gtype == "channel_walls" and geom.bounds_xy is not None:
        bxy = geom.bounds_xy.to(device=device, dtype=torch.float32)
        if bxy.shape[0] == 1 and B > 1:
            bxy = bxy.expand(B, 4)
        sy = (bxy[:, 3] - bxy[:, 1]).abs()
        d_min = sy
        d_maj = sy
        is_chan.fill_(1.0)
    elif gtype in ("circular_chamber", "elliptical_chamber") and geom.center_axes is not None:
        ca = geom.center_axes.to(device=device, dtype=torch.float32)
        if ca.shape[0] == 1 and B > 1:
            ca = ca.expand(B, 4)
        dx = 2.0 * ca[:, 2].abs()
        dy = 2.0 * ca[:, 3].abs()
        d_maj = torch.maximum(dx, dy)
        d_min = torch.minimum(dx, dy)
        is_closed.fill_(1.0)
    elif gtype == "mixed_analytical" and geom.geom_type_ids is not None:
        gids = geom.geom_type_ids.to(device=device, dtype=torch.long)
        if gids.shape[0] == 1 and B > 1:
            gids = gids.expand(B)
        is_open_lat = (gids == 0).float()
        is_chan = (gids == 1).float()
        is_closed = (gids >= 2).float()
        bxy = (
            geom.bounds_xy.to(device=device, dtype=torch.float32)
            if geom.bounds_xy is not None
            else torch.zeros((B, 4), device=device, dtype=torch.float32)
        )
        if bxy.shape[0] == 1 and B > 1:
            bxy = bxy.expand(B, 4)
        ca = (
            geom.center_axes.to(device=device, dtype=torch.float32)
            if geom.center_axes is not None
            else torch.zeros((B, 4), device=device, dtype=torch.float32)
        )
        if ca.shape[0] == 1 and B > 1:
            ca = ca.expand(B, 4)
        sy = (bxy[:, 3] - bxy[:, 1]).abs()
        dx = 2.0 * ca[:, 2].abs()
        dy = 2.0 * ca[:, 3].abs()
        d_maj = torch.where(gids == 1, sy, torch.maximum(dx, dy)) * (1.0 - is_open_lat)
        d_min = torch.where(gids == 1, sy, torch.minimum(dx, dy)) * (1.0 - is_open_lat)
    elif gtype == "sdf_mask" and (geom.sdf_bounds_xy is not None or geom.bounds_xy is not None):
        bxy = (geom.sdf_bounds_xy if geom.sdf_bounds_xy is not None else geom.bounds_xy).to(  # type: ignore[union-attr]
            device=device, dtype=torch.float32
        )
        if bxy.shape[0] == 1 and B > 1:
            bxy = bxy.expand(B, 4)
        sx = (bxy[:, 2] - bxy[:, 0]).abs()
        sy = (bxy[:, 3] - bxy[:, 1]).abs()
        d_maj = torch.maximum(sx, sy)
        d_min = torch.minimum(sx, sy)
        is_chan.fill_(1.0)
    elif gtype == "polygon" and geom.polygon_verts is not None:
        verts = geom.polygon_verts.to(device=device, dtype=torch.float32)
        if verts.shape[0] == 1 and B > 1:
            verts = verts.expand(B, -1, -1)
        pmask = (
            geom.polygon_mask.to(device=device, dtype=torch.bool)
            if geom.polygon_mask is not None
            else torch.ones(verts.shape[:2], device=device, dtype=torch.bool)
        )
        if pmask.shape[0] == 1 and B > 1:
            pmask = pmask.expand(B, -1)
        vmin = verts.masked_fill(~pmask.unsqueeze(-1), 1e9).min(dim=1).values
        vmax = verts.masked_fill(~pmask.unsqueeze(-1), -1e9).max(dim=1).values
        span = (vmax - vmin).clamp(min=0.0)
        d_maj = torch.maximum(span[:, 0], span[:, 1])
        d_min = torch.minimum(span[:, 0], span[:, 1])
        is_closed.fill_(1.0)
    else:
        return zeros8, zeros1

    has_walls = (1.0 - is_open_lat).clamp(0.0, 1.0)
    if bool((has_walls > 0.5).any().item()):
        eff_m = (mask & traj_mask.unsqueeze(-1)).reshape(B, N * T)
        pts = obs_with_geom.positions[:, :, :T, :].reshape(B, N * T, 2).float()
        sd, _ = query_sdf_and_normal(pts, geom)
        prox = torch.exp(-sd.squeeze(-1).clamp(min=0.0) / 15.0) * eff_m.float()
        mean_prox = (prox.sum(dim=1) / eff_m.float().sum(dim=1).clamp(min=1.0)) * has_walls
    else:
        mean_prox = torch.zeros((B,), device=device, dtype=torch.float32)

    feat8 = torch.stack(
        [
            has_known,
            is_open_lat,
            is_chan,
            is_closed,
            torch.log1p(d_maj / 20.0) * is_closed,
            torch.log1p(d_min / 20.0) * has_walls,
            (d_min / (d_maj + 1.0)) * is_closed,
            mean_prox,
        ],
        dim=-1,
    ) * has_known.unsqueeze(-1)
    return feat8.to(out_dtype), has_known.unsqueeze(-1).to(out_dtype)


class _HeteroscedasticContReadoutHead(nn.Module):
    """Single diverse heteroscedastic continuous readout member for epistemic ensemble probing."""

    def __init__(self, d_env: int, cont_dim: int, dropout: float = 0.12, hidden_mult: float = 1.0) -> None:
        super().__init__()
        d_h = max(32, int(round(d_env * hidden_mult)))
        self.feat_drop = nn.Dropout(max(dropout, 0.10))
        self.linear_skip = nn.Linear(d_env, cont_dim)
        nn.init.zeros_(self.linear_skip.weight)
        nn.init.zeros_(self.linear_skip.bias)
        self.mean_net = nn.Sequential(
            nn.Linear(d_env, d_h),
            nn.LayerNorm(d_h),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_h, cont_dim),
        )
        self.std_net = nn.Sequential(
            nn.Linear(d_env * 2 + 1, d_h),
            nn.LayerNorm(d_h),
            nn.GELU(),
            nn.Linear(d_h, cont_dim),
        )

    def forward(self, z_env: torch.Tensor, env_unc: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z_in = self.feat_drop(z_env)
        mu = self.mean_net(z_in) + 0.5 * self.linear_skip(z_env)
        sigma = F.softplus(self.std_net(env_unc)) + float(CONT_STD_FLOOR)
        return mu, sigma


class _MaskedMultiheadAttention(nn.Module):
    """Explicit masked multi-head attention safe against all-padded rows."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        B, L_q, D = query.shape
        L_k = key.shape[1]

        q = self.q_proj(query).view(B, L_q, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(key).view(B, L_k, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(value).view(B, L_k, self.n_heads, self.d_head).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)

        has_valid = key_valid_mask.any(dim=-1, keepdim=True)
        safe_mask = key_valid_mask.clone()
        safe_mask[:, 0] = safe_mask[:, 0] | (~has_valid[:, 0])

        scores = scores.masked_fill(~safe_mask[:, None, None, :], -1e4)
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(B, L_q, D)
        out = self.out_proj(out)
        out = out * has_valid.to(out.dtype).unsqueeze(-1)
        return out


class _SetAttentionBlock(nn.Module):
    """Permutation-invariant Set Transformer block (Pre-LN MHSA + compact FFN, no positional bias)."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = _MaskedMultiheadAttention(d_model, n_heads, dropout=dropout)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        d_ff = int(round(d_model * 1.5))
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.drop1(self.attn(h, h, h, valid_mask))
        x = x + self.ffn(self.norm2(x))
        x = x * valid_mask.to(x.dtype).unsqueeze(-1)
        return x


class _TemporalMaskedAttentivePooling(nn.Module):
    """Axis 1: Masked multi-head attentive + multi-stat + quantile pooling over variable-length tracklets."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.query = nn.Parameter(torch.randn(1, n_heads, 1, self.d_head) * 0.02)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.norm_attn = nn.LayerNorm(d_model)

        self.stat_fuse = nn.Sequential(
            nn.Linear(d_model * 7, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
        )
        self.moment_skip = nn.Linear(d_model * 2, d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, N, T, D = x.shape
        x_flat = x.reshape(B * N, T, D)
        m_flat = mask.reshape(B * N, T)

        has_valid = m_flat.any(dim=-1, keepdim=True)
        safe_mask = m_flat.clone()
        safe_mask[:, 0] = safe_mask[:, 0] | (~has_valid[:, 0])

        k = self.k_proj(x_flat).view(B * N, T, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x_flat).view(B * N, T, self.n_heads, self.d_head).transpose(1, 2)
        scores = torch.matmul(self.query, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        scores = scores.masked_fill(~safe_mask[:, None, None, :], -1e4)
        attn = self.dropout(F.softmax(scores, dim=-1))

        attn_pool = torch.matmul(attn, v).squeeze(2).reshape(B * N, D)
        attn_pool = self.norm_attn(self.out_proj(attn_pool)) * has_valid.to(x.dtype)
        attn_pool = attn_pool.reshape(B, N, D)

        t_mean, t_std, t_max = _masked_moments_and_max(x, mask, dim=2)
        q25, q50, q75 = _masked_quantiles_time(x, mask, quantiles=(0.25, 0.50, 0.75))
        multi_stat = torch.cat([attn_pool, t_mean, t_std, t_max, q25, q50, q75], dim=-1)
        valid_traj_f = mask.any(dim=-1, keepdim=True).to(x.dtype)
        h_traj = (self.stat_fuse(multi_stat) + 0.5 * self.moment_skip(torch.cat([t_mean, t_std], dim=-1))) * valid_traj_f
        return h_traj


class InContextDualAxisProbe(nn.Module):
    """
    Module 2: Zero-gradient-update In-Context Dual-Axis Trait-Environment Probe (V2).

    Key upgrades:
      1. Purely learned Consensus Set Attention + Reliability-Gated PMA (`use_ebreak_prior=False` by default,
         eliminating heuristic E_break rule soup) fused with reliability-weighted set distributional
         moments/quantiles and Proposition-1 collective SE(2) spatial cloud eigenvalues.
      2. 8D local temporal switching-dynamics phenotype bottleneck `z_trait in S^{D_trait-1}`:
         completely omits global R_g (eliminating chamber-wall geometry leakage into z_trait),
         uses within-FOV Blom rank-normal scores for N >= 2 and an environment-conditioned baseline
         normalizer for single-cell N = 1 inference.
      3. Classifier-free target-specific conformal manifold applicability gate `I_k(z_env)`
         computed directly from measured (+) vs unmeasured (-) training latent banks without
         relying on discrete classifier accuracy.
      4. Anisotropic translational-rotational cargo renormalization `(beta_v, beta_omega)`
         operating purely in kinematic rate space with zero spatial (x, y) geometry distortion.
      5. Zero-init low-rank latent adapter buffers/parameters for sample-efficient 20-50 track
         few-shot wet-lab biological media calibration.
    """

    def __init__(
        self,
        d_mot: int = 128,
        d_trait: int = 64,
        d_env: int = 128,
        n_heads: int = 4,
        n_set_layers: int = 2,
        dropout: float = 0.1,
        use_set_attention: bool = True,
        use_disentanglement: bool = True,
        cont_dim: int = len(CONTINUOUS_TARGET_NAMES),
        disc_tasks: Optional[Dict[str, Tuple[str, ...]]] = None,
        use_ebreak_prior: bool = False,
        learned_rel_scale: float = 6.0,
        cal_mode: str = "val_full_ood",
        adapter_rank: int = 8,
    ) -> None:
        super().__init__()
        self.d_mot = d_mot
        self.d_trait = d_trait
        self.d_env = d_env
        self.n_heads = n_heads
        self.n_set_layers = n_set_layers
        self.use_set_attention = use_set_attention
        self.use_disentanglement = use_disentanglement
        self.cont_dim = cont_dim
        self.disc_tasks = dict(disc_tasks) if disc_tasks is not None else dict(DISCRETE_TASKS)
        self.disc_task_order = tuple(self.disc_tasks.keys())
        self.use_ebreak_prior = bool(use_ebreak_prior)
        self.learned_rel_scale = float(learned_rel_scale)
        self.adapter_rank = int(adapter_rank)
        if cal_mode not in VALID_CAL_MODES:
            raise ValueError(f"Unsupported cal_mode '{cal_mode}'; expected one of {VALID_CAL_MODES}.")
        self.cal_mode = cal_mode

        # Axis 1: Temporal fusion + 28D SE(2) kinematic/rotational/persistence descriptor fusion
        self.frame_proj = nn.Sequential(
            nn.Linear(d_mot + 4, d_mot),
            nn.LayerNorm(d_mot),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.temporal_pool = _TemporalMaskedAttentivePooling(d_mot, n_heads, dropout=dropout)
        self.traj_desc_proj = nn.Sequential(
            nn.Linear(SE2_DESC_DIM, d_mot // 2),
            nn.LayerNorm(d_mot // 2),
            nn.GELU(),
        )
        self.mode_stat_fuse = nn.Sequential(
            nn.Linear(d_mot + 8 + d_mot // 2, d_mot),
            nn.LayerNorm(d_mot),
            nn.GELU(),
        )
        self.desc_skip = nn.Linear(SE2_DESC_DIM, d_mot)

        self.mlp_env = nn.Sequential(
            nn.Linear(d_mot, d_mot),
            nn.LayerNorm(d_mot),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_mot, d_env),
        )

        # 8D Geometry-Free Local Temporal Switching-Dynamics Phenotype Bottleneck
        self.register_buffer("running_trait_mean", torch.zeros(TRAIT_RAW_DIM, dtype=torch.float32))
        self.register_buffer("running_trait_std", torch.ones(TRAIT_RAW_DIM, dtype=torch.float32))
        self.single_cell_trait_prior = nn.Sequential(
            nn.Linear(d_env, d_env // 2),
            nn.LayerNorm(d_env // 2),
            nn.GELU(),
            nn.Linear(d_env // 2, TRAIT_RAW_DIM * 2),
        )
        nn.init.zeros_(self.single_cell_trait_prior[-1].weight)
        nn.init.zeros_(self.single_cell_trait_prior[-1].bias)

        self.mlp_trait = nn.Sequential(
            nn.Linear(TRAIT_RAW_DIM, d_mot // 2),
            nn.LayerNorm(d_mot // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_mot // 2, d_trait),
        )

        # Shared set-mean base projection
        self.mean_pool_proj = nn.Sequential(
            nn.Linear(d_env, d_env),
            nn.LayerNorm(d_env),
            nn.GELU(),
        )

        # Axis 2: Purely Learned Consensus Set Attention + Reliability-Weighted Sufficient Distribution Fusion
        if use_set_attention:
            d_set = min(48, d_env)
            set_heads = math.gcd(d_set, max(1, n_heads))
            set_drop = max(dropout, 0.12)
            self.d_set = d_set
            self.set_down = nn.Sequential(
                nn.Linear(d_env, d_set),
                nn.LayerNorm(d_set),
                nn.GELU(),
            )
            self.dev_down = nn.Sequential(
                nn.Linear(d_env, d_set),
                nn.LayerNorm(d_set),
                nn.GELU(),
            )
            self.set_blocks = nn.ModuleList(
                [_SetAttentionBlock(d_set, set_heads, dropout=set_drop) for _ in range(max(1, min(n_set_layers, 2)))]
            )
            # Inputs: set_tokens (d_set) + dev_low (d_set) + [delta_norm, mad_z, stall_diff, log_valid_frames] (4)
            self.reliability_gate = nn.Sequential(
                nn.Linear(d_set * 2 + 4, 24),
                nn.LayerNorm(24),
                nn.GELU(),
                nn.Linear(24, 1),
            )
            nn.init.zeros_(self.reliability_gate[-1].weight)
            nn.init.zeros_(self.reliability_gate[-1].bias)
            self.mad_penalty = nn.Parameter(torch.tensor(1.0))

            self.pma_seed = nn.Parameter(torch.randn(1, 2, d_set) * 0.02)
            self.pma_attn = _MaskedMultiheadAttention(d_set, set_heads, dropout=set_drop)
            self.pma_norm1 = nn.LayerNorm(d_set)
            self.pma_norm2 = nn.LayerNorm(d_set)
            self.pma_ffn = nn.Sequential(
                nn.Linear(d_set, d_set),
                nn.GELU(),
                nn.Linear(d_set, d_set),
            )
            # Rich distributional set context:
            # pma_vec (2*d_set) + weighted_desc_mean (28) + weighted_desc_std (28) + desc_iqr (28) + cloud_desc (8)
            d_dist_in = d_set * 2 + SE2_DESC_DIM * 3 + CLOUD_DESC_DIM
            self.set_context_proj = nn.Sequential(
                nn.Linear(d_dist_in, d_env),
                nn.LayerNorm(d_env),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_env, d_env),
                nn.LayerNorm(d_env),
                nn.GELU(),
            )
            self.set_res_scale = nn.Parameter(torch.tensor(0.65))

        # Optional zero-init Known-Wall fusion (`Geometry-Given Probing`; exact 0.0 when geometry is blind)
        self.known_geom_proj = nn.Sequential(
            nn.Linear(KNOWN_GEOM_DESC_DIM, d_env // 2),
            nn.LayerNorm(d_env // 2),
            nn.GELU(),
            nn.Linear(d_env // 2, d_env),
        )
        nn.init.zeros_(self.known_geom_proj[-1].weight)
        nn.init.zeros_(self.known_geom_proj[-1].bias)

        # Optional zero-init Same-Batch Room-Temperature Reference Anchor (`z_batch_query - z_batch_ref`)
        # Disentangles strain baseline vigor / cargo drag from acute thermal shifts (Item 3).
        self.ref_batch_proj = nn.Sequential(
            nn.Linear(8, d_env // 2),
            nn.LayerNorm(d_env // 2),
            nn.GELU(),
            nn.Linear(d_env // 2, d_env),
        )
        nn.init.zeros_(self.ref_batch_proj[-1].weight)
        nn.init.zeros_(self.ref_batch_proj[-1].bias)

        # Physical target scaler buffers for algebraic dual-axis ordering D_maj = D_min + softplus(Delta D) >= D_min
        default_tmean = torch.tensor([20.0, 260.0, 180.0, 1.0, 25.0], dtype=torch.float32)[:cont_dim]
        default_tstd = torch.tensor([10.0, 160.0, 110.0, 1.25, 8.0], dtype=torch.float32)[:cont_dim]
        self.register_buffer("target_mean_buf", default_tmean.clone())
        self.register_buffer("target_std_buf", default_tstd.clone())
        self.register_buffer("has_target_scaler_buf", torch.tensor(False, dtype=torch.bool))

        # Latent posterior heads
        self.env_mu_head = nn.Linear(d_env, d_env)
        self.env_logvar_head = nn.Linear(d_env, d_env)

        # Zero-overhead Low-Rank Few-Shot Media Adapter (exact identity at initialization: U=0, b=0, scale=1, shift=0)
        self.fs_adapter_U = nn.Parameter(torch.zeros((d_env, self.adapter_rank), dtype=torch.float32))
        self.fs_adapter_V = nn.Parameter(torch.randn((d_env, self.adapter_rank), dtype=torch.float32) * 0.05)
        self.fs_adapter_bias = nn.Parameter(torch.zeros(d_env, dtype=torch.float32))
        self.fs_cont_scale = nn.Parameter(torch.ones(cont_dim, dtype=torch.float32))
        self.fs_cont_shift = nn.Parameter(torch.zeros(cont_dim, dtype=torch.float32))

        # M_head = 4 diverse heteroscedastic continuous readout ensemble (matched with H-MLP & SingleTraj-TF)
        self.cont_ensemble_heads = nn.ModuleList(
            [
                _HeteroscedasticContReadoutHead(
                    d_env=d_env,
                    cont_dim=cont_dim,
                    dropout=max(dropout, 0.10),
                    hidden_mult=mult,
                )
                for mult in (1.0, 0.75, 1.25, 1.0)
            ]
        )
        # Aliases to Head 0 for API/test backward-compatibility
        self.cont_linear_skip = self.cont_ensemble_heads[0].linear_skip
        self.cont_mean_head = self.cont_ensemble_heads[0].mean_net
        self.cont_std_head = self.cont_ensemble_heads[0].std_net
        self.disc_heads = nn.ModuleDict(
            {
                task_name: nn.Sequential(
                    nn.Linear(d_env, d_env),
                    nn.LayerNorm(d_env),
                    nn.GELU(),
                    nn.Linear(d_env, len(class_names)),
                )
                for task_name, class_names in self.disc_tasks.items()
            }
        )
        self.conf_head = nn.Sequential(
            nn.Linear(d_env * 2 + 1, d_env // 2),
            nn.GELU(),
            nn.Linear(d_env // 2, 1),
        )

        # Validation-calibrated buffers & classifier-free per-target conformal manifold banks
        self.register_buffer("cal_cont_std_scale", torch.ones(cont_dim, dtype=torch.float32))
        self.register_buffer("cal_disc_temp", torch.ones(len(self.disc_task_order), dtype=torch.float32))
        self.register_buffer("cal_z_env_mean", torch.zeros(d_env, dtype=torch.float32))
        self.register_buffer("cal_z_env_std", torch.ones(d_env, dtype=torch.float32))
        self.register_buffer("cal_z_bank", torch.zeros((256, d_env), dtype=torch.float32))
        self.register_buffer("cal_bank_size", torch.tensor(0, dtype=torch.long))
        self.register_buffer("cal_d_ood_thresh", torch.tensor(0.20, dtype=torch.float32))
        self.register_buffer("cal_d_ood_thresh_tr", torch.tensor(0.20, dtype=torch.float32))
        self.register_buffer("cal_d_ood_far", torch.tensor(0.35, dtype=torch.float32))
        self.register_buffer("cal_ood_alpha", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("cal_ood_disc_beta", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("cal_conformal_q90", torch.full((cont_dim,), 1.6448536, dtype=torch.float32))
        self.register_buffer("cal_conformal_clusters", torch.zeros(cont_dim, dtype=torch.long))

        self.register_buffer(
            "cal_target_pos_banks", torch.zeros((cont_dim, MAX_TARGET_PROTOTYPES, d_env), dtype=torch.float32)
        )
        self.register_buffer("cal_target_pos_counts", torch.zeros(cont_dim, dtype=torch.long))
        self.register_buffer(
            "cal_target_neg_banks", torch.zeros((cont_dim, MAX_TARGET_PROTOTYPES, d_env), dtype=torch.float32)
        )
        self.register_buffer("cal_target_neg_counts", torch.zeros(cont_dim, dtype=torch.long))
        self.register_buffer("cal_target_d_thresh", torch.full((cont_dim,), 0.24, dtype=torch.float32))
        self.register_buffer("cal_target_d_thresh_tr", torch.full((cont_dim,), 0.20, dtype=torch.float32))

        n_disc = len(self.disc_task_order)
        self.register_buffer(
            "cal_disc_pos_banks", torch.zeros((n_disc, MAX_TARGET_PROTOTYPES, d_env), dtype=torch.float32)
        )
        self.register_buffer("cal_disc_pos_counts", torch.zeros(n_disc, dtype=torch.long))
        self.register_buffer("cal_disc_d_thresh", torch.full((n_disc,), 0.24, dtype=torch.float32))

        # Reference-anchored anisotropic batch calibration buffers (strictly fit on training data)
        self.register_buffer("cal_wt_baseline", torch.zeros(6, dtype=torch.float32))
        self.register_buffer("cal_has_wt_baseline", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("cal_batch_W", torch.zeros((6, 6), dtype=torch.float32))
        self.register_buffer("cal_has_batch_W", torch.tensor(False, dtype=torch.bool))

        self.last_traj_weights: Optional[torch.Tensor] = None
        self.last_single_trait_aux_loss: Optional[torch.Tensor] = None
        self.last_head_means: Optional[torch.Tensor] = None
        self.last_head_stds: Optional[torch.Tensor] = None

    def reset_few_shot_adapter(self) -> None:
        """Reset few-shot media adapter back to exact zero-shot identity."""
        with torch.no_grad():
            self.fs_adapter_U.zero_()
            self.fs_adapter_bias.zero_()
            self.fs_cont_scale.fill_(1.0)
            self.fs_cont_shift.zero_()

    def few_shot_parameters(self) -> list[nn.Parameter]:
        """Return compact regularized parameter list (4,508 probe + 282 WM = 4,790 params) for 8-48 track adaptation."""
        params = [
            self.fs_adapter_U,
            self.fs_adapter_V,
            self.fs_adapter_bias,
            self.fs_cont_scale,
            self.fs_cont_shift,
        ]
        for head in self.disc_heads.values():
            params.extend(list(head[-1].parameters()))
        return params

    def set_target_scaler(self, target_mean: torch.Tensor, target_std: torch.Tensor) -> None:
        """Bind physical target mean/std so dual-axis head enforces exact D_maj_phys >= D_min_phys."""
        with torch.no_grad():
            tm = target_mean.detach().to(device=self.target_mean_buf.device, dtype=torch.float32)[: self.cont_dim]
            ts = target_std.detach().to(device=self.target_std_buf.device, dtype=torch.float32).clamp(min=1e-6)[: self.cont_dim]
            self.target_mean_buf[: tm.numel()].copy_(tm)
            self.target_std_buf[: ts.numel()].copy_(ts)
            self.has_target_scaler_buf.fill_(True)

    def _enforce_dual_axis_ordering(self, mu_norm: torch.Tensor) -> torch.Tensor:
        """
        Algebraically enforce D_maj >= D_min via (D_min, D_min + softplus(D_maj_raw - D_min)) in physical um
        whenever target scalers are bound (eliminating open-channel major/minor axis inversions).
        """
        if self.cont_dim < 3 or not bool(self.has_target_scaler_buf.item()):
            return mu_norm
        tm = self.target_mean_buf.to(device=mu_norm.device, dtype=mu_norm.dtype)
        ts = self.target_std_buf.to(device=mu_norm.device, dtype=mu_norm.dtype).clamp(min=1e-6)
        d_min_phys = mu_norm[..., 2] * ts[2] + tm[2]
        d_maj_raw_phys = mu_norm[..., 1] * ts[1] + tm[1]
        d_maj_phys = d_min_phys + F.softplus(d_maj_raw_phys - d_min_phys)
        mu_maj_ord = (d_maj_phys - tm[1]) / ts[1]
        out = mu_norm.clone()
        out[..., 1] = mu_maj_ord
        return out

    def set_cal_mode(self, cal_mode: str) -> None:
        if cal_mode not in VALID_CAL_MODES:
            raise ValueError(f"Unsupported cal_mode '{cal_mode}'; expected one of {VALID_CAL_MODES}.")
        self.cal_mode = cal_mode

    def load_from_calibrator(self, calibrator: PostHocCalibrator) -> None:
        """Synchronize probe calibration and target-specific manifold buffers from a PostHocCalibrator."""
        device = self.cal_cont_std_scale.device
        self.set_cal_mode(calibrator.cal_mode)
        self.cal_cont_std_scale.copy_(calibrator.cont_std_scale.to(device=device, dtype=torch.float32))
        self.cal_disc_temp.copy_(calibrator.disc_temp.to(device=device, dtype=torch.float32))
        if calibrator.z_mean.numel() == self.d_env:
            self.cal_z_env_mean.copy_(calibrator.z_mean.to(device=device, dtype=torch.float32))
        if calibrator.z_std.numel() == self.d_env:
            self.cal_z_env_std.copy_(calibrator.z_std.to(device=device, dtype=torch.float32))
        self.cal_z_bank.zero_()
        n_b = min(int(calibrator.z_bank.shape[0]), int(self.cal_z_bank.shape[0]))
        if n_b > 0 and calibrator.z_bank.shape[-1] == self.d_env:
            self.cal_z_bank[:n_b].copy_(calibrator.z_bank[:n_b].to(device=device, dtype=torch.float32))
        self.cal_bank_size.fill_(n_b)
        self.cal_d_ood_thresh.fill_(float(calibrator.d_ood_thresh))
        self.cal_d_ood_thresh_tr.fill_(float(getattr(calibrator, "d_ood_thresh_tr", calibrator.d_ood_thresh)))
        self.cal_d_ood_far.fill_(float(calibrator.d_ood_far))
        self.cal_ood_alpha.fill_(float(calibrator.ood_alpha))
        self.cal_ood_disc_beta.fill_(float(calibrator.ood_disc_beta))
        if hasattr(calibrator, "conformal_q90") and calibrator.conformal_q90.numel() == self.cont_dim:
            self.cal_conformal_q90.copy_(calibrator.conformal_q90.to(device=device, dtype=torch.float32))
        if hasattr(calibrator, "conformal_cluster_counts") and calibrator.conformal_cluster_counts.numel() == self.cont_dim:
            self.cal_conformal_clusters.copy_(calibrator.conformal_cluster_counts.to(device=device, dtype=torch.long))

        if (
            calibrator.target_pos_banks.ndim == 3
            and calibrator.target_pos_banks.shape[0] == self.cont_dim
            and calibrator.target_pos_banks.shape[-1] == self.d_env
        ):
            k_cap = min(MAX_TARGET_PROTOTYPES, calibrator.target_pos_banks.shape[1])
            self.cal_target_pos_banks.zero_()
            self.cal_target_pos_banks[:, :k_cap, :].copy_(
                calibrator.target_pos_banks[:, :k_cap, :].to(device=device, dtype=torch.float32)
            )
            self.cal_target_pos_counts.copy_(
                calibrator.target_pos_counts.clamp(max=k_cap).to(device=device, dtype=torch.long)
            )
            self.cal_target_neg_banks.zero_()
            self.cal_target_neg_banks[:, :k_cap, :].copy_(
                calibrator.target_neg_banks[:, :k_cap, :].to(device=device, dtype=torch.float32)
            )
            self.cal_target_neg_counts.copy_(
                calibrator.target_neg_counts.clamp(max=k_cap).to(device=device, dtype=torch.long)
            )
            self.cal_target_d_thresh.copy_(calibrator.target_d_thresh.to(device=device, dtype=torch.float32))
            if hasattr(calibrator, "target_d_thresh_tr") and calibrator.target_d_thresh_tr.numel() == self.cont_dim:
                self.cal_target_d_thresh_tr.copy_(calibrator.target_d_thresh_tr.to(device=device, dtype=torch.float32))
            else:
                self.cal_target_d_thresh_tr.copy_(self.cal_target_d_thresh)

        n_disc = len(self.disc_task_order)
        if (
            calibrator.disc_pos_banks.ndim == 3
            and calibrator.disc_pos_banks.shape[0] == n_disc
            and calibrator.disc_pos_banks.shape[-1] == self.d_env
        ):
            k_cap = min(MAX_TARGET_PROTOTYPES, calibrator.disc_pos_banks.shape[1])
            self.cal_disc_pos_banks.zero_()
            self.cal_disc_pos_banks[:, :k_cap, :].copy_(
                calibrator.disc_pos_banks[:, :k_cap, :].to(device=device, dtype=torch.float32)
            )
            self.cal_disc_pos_counts.copy_(
                calibrator.disc_pos_counts.clamp(max=k_cap).to(device=device, dtype=torch.long)
            )
            self.cal_disc_d_thresh.copy_(calibrator.disc_d_thresh.to(device=device, dtype=torch.float32))

    def export_calibrator(self) -> PostHocCalibrator:
        n_b = int(self.cal_bank_size.item())
        return PostHocCalibrator(
            cont_names=CONTINUOUS_TARGET_NAMES[: self.cont_dim],
            disc_tasks=self.disc_tasks,
            cal_mode=self.cal_mode,
            cont_std_scale=self.cal_cont_std_scale.detach().cpu().clone(),
            disc_temp=self.cal_disc_temp.detach().cpu().clone(),
            z_mean=self.cal_z_env_mean.detach().cpu().clone(),
            z_std=self.cal_z_env_std.detach().cpu().clone(),
            z_bank=self.cal_z_bank[:n_b].detach().cpu().clone(),
            d_ood_thresh=float(self.cal_d_ood_thresh.item()),
            d_ood_thresh_tr=float(self.cal_d_ood_thresh_tr.item()),
            d_ood_far=float(self.cal_d_ood_far.item()),
            ood_alpha=float(self.cal_ood_alpha.item()),
            ood_disc_beta=float(self.cal_ood_disc_beta.item()),
            calibrated=(n_b >= 5),
            conformal_q90=self.cal_conformal_q90.detach().cpu().clone(),
            conformal_cluster_counts=self.cal_conformal_clusters.detach().cpu().clone(),
            target_pos_banks=self.cal_target_pos_banks.detach().cpu().clone(),
            target_pos_counts=self.cal_target_pos_counts.detach().cpu().clone(),
            target_neg_banks=self.cal_target_neg_banks.detach().cpu().clone(),
            target_neg_counts=self.cal_target_neg_counts.detach().cpu().clone(),
            target_d_thresh=self.cal_target_d_thresh.detach().cpu().clone(),
            target_d_thresh_tr=self.cal_target_d_thresh_tr.detach().cpu().clone(),
            disc_pos_banks=self.cal_disc_pos_banks.detach().cpu().clone(),
            disc_pos_counts=self.cal_disc_pos_counts.detach().cpu().clone(),
            disc_d_thresh=self.cal_disc_d_thresh.detach().cpu().clone(),
        )

    def _knn_dist_bank(self, z_flat: torch.Tensor, bank: torch.Tensor, count: int) -> torch.Tensor:
        """Standardized 5-NN distance [M] from z_flat [M, D_env] to bank[:count, D_env]."""
        z_scale = self.cal_z_env_std.to(device=z_flat.device, dtype=torch.float32).clamp(min=0.05)
        z_q = z_flat.float() / z_scale
        z_b = bank[:count].to(device=z_flat.device, dtype=torch.float32) / z_scale
        k = min(5, count)
        d_knn = torch.cdist(z_q, z_b).topk(k, largest=False, dim=-1).values.mean(dim=-1)
        return d_knn / math.sqrt(float(self.d_env))

    def compute_physical_observability(
        self,
        pre_ood_logits: Dict[str, torch.Tensor],
        v_med_um_s: Optional[torch.Tensor] = None,
        known_geom_desc: Optional[torch.Tensor] = None,
        has_batch_reference: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        First-Principles Physical Kinematic & Geometric Observability Criteria O_k(X):
          - Target 0 (`confinement_height_um` / clearance kappa_H): observable on all recordings as
            thin-gap steric squeeze vs unconfined clearance H >= 30 um.
          - Target 1 (`chamber_major_um`): observable ONLY in closed chambers (`circular_*`, `elliptical`),
            and strictly unobservable (`O_{D_maj} -> 0`) in open straight channels (`channel_flow`) and open slides!
          - Target 2 (`chamber_minor_um` / lateral width W): observable in both closed chambers AND open
            straight channels (`channel_flow`), abstaining on laterally open slides.
          - Target 3 (`flow_shear_s_inv`): observable from bulk advection / planar shear vorticity.
          - Target 4 (`temperature_c`): observable ONLY when a same-batch room-temperature reference
            `z_batch_ref` (`has_batch_reference=True`) anchors strain vigor / cargo drag AND swimmers are
            not mechanically wedged at H=10 um; without a reference control, `O_T = 0` (`obs_mask = False`)
            and Module 2 reports the Unanchored Motility Vigor Shift Index instead.
        """
        conf_names = self.disc_tasks.get("confinement_regime", DISCRETE_TASKS["confinement_regime"])
        p_conf = F.softmax(pre_ood_logits["confinement_regime"], dim=-1)

        def _prob(probs: torch.Tensor, names: Tuple[str, ...], key: str) -> torch.Tensor:
            if key in names:
                return probs[..., names.index(key)]
            return torch.zeros(probs.shape[:-1], device=probs.device, dtype=probs.dtype)

        p_h10 = _prob(p_conf, conf_names, "tight_H10")
        p_closed = (
            _prob(p_conf, conf_names, "circular_40_60")
            + _prob(p_conf, conf_names, "circular_120_200")
            + _prob(p_conf, conf_names, "elliptical")
        ).clamp(0.0, 1.0)
        p_chan = _prob(p_conf, conf_names, "channel_flow").clamp(0.0, 1.0)

        o_major = p_closed
        o_minor = (p_closed + p_chan).clamp(0.0, 1.0)

        if known_geom_desc is not None and known_geom_desc.shape[-1] >= 4:
            kg = known_geom_desc.to(device=p_conf.device, dtype=p_conf.dtype)
            while kg.ndim < p_conf.ndim:
                kg = kg.unsqueeze(1)
            hk = kg[..., 0]
            k_chan = kg[..., 2]
            k_closed = kg[..., 3]
            o_major = torch.where(hk > 0.5, k_closed, o_major)
            o_minor = torch.where(hk > 0.5, (k_closed + k_chan).clamp(0.0, 1.0), o_minor)

        o_height = torch.ones_like(o_major)
        o_shear = torch.ones_like(o_major)

        if not has_batch_reference:
            o_temp = torch.zeros_like(o_major)
        else:
            if v_med_um_s is not None:
                vm = v_med_um_s.to(device=p_conf.device, dtype=p_conf.dtype)
                while vm.ndim < o_major.ndim:
                    vm = vm.unsqueeze(-1)
                motile_gate = torch.sigmoid((vm - 8.0) / 2.0)
            else:
                motile_gate = torch.ones_like(o_major)
            o_temp = (motile_gate * (1.0 - p_h10)).clamp(0.0, 1.0)

        obs_score = torch.stack([o_height, o_major, o_minor, o_shear, o_temp], dim=-1)[..., : self.cont_dim]
        obs_mask = obs_score >= 0.35
        return obs_score, obs_mask

    def _apply_few_shot_latent_adapter(self, z_env: torch.Tensor) -> torch.Tensor:
        """Apply zero-init low-rank media calibration adapter (exact identity before adapt_few_shot)."""
        u = self.fs_adapter_U.to(dtype=z_env.dtype)
        v = self.fs_adapter_V.to(dtype=z_env.dtype)
        b = self.fs_adapter_bias.to(dtype=z_env.dtype)
        low_rank = torch.matmul(torch.matmul(z_env, v), u.T)
        return z_env + low_rank + b

    def _predict_ensemble_cont(
        self,
        z_env: torch.Tensor,
        env_unc: torch.Tensor,
        record_heads: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Evaluate M_head = 4 diverse heteroscedastic continuous readout heads (aleatoric + epistemic std)."""
        scale = self.fs_cont_scale.to(dtype=z_env.dtype)
        shift = self.fs_cont_shift.to(dtype=z_env.dtype)
        means = []
        stds = []
        for head in self.cont_ensemble_heads:
            mu_m, sig_m = head(z_env, env_unc)
            mu_s = self._enforce_dual_axis_ordering(mu_m * scale + shift)
            means.append(mu_s)
            stds.append(sig_m * scale.abs().clamp(min=0.1))
        h_means = torch.stack(means, dim=0)  # [M_head, *, cont_dim]
        h_stds = torch.stack(stds, dim=0)
        if record_heads:
            self.last_head_means = h_means
            self.last_head_stds = h_stds
        mean_ens = h_means.mean(dim=0)
        aleatoric_var = (h_stds * h_stds).mean(dim=0)
        epistemic_var = ((h_means - mean_ens.unsqueeze(0)) ** 2).mean(dim=0)
        total_std = torch.sqrt(aleatoric_var + epistemic_var + 1e-8)
        return mean_ens, total_std

    def forward(
        self,
        perception: PerceptionOutput,
        mask: torch.Tensor,
        traj_mask: torch.Tensor,
        x_kin: Optional[torch.Tensor] = None,
        obs_blind: Optional[TopDownObservationBatch] = None,
        beta_v: Optional[torch.Tensor] = None,
        beta_omega: Optional[torch.Tensor] = None,
        external_traj_weights: Optional[torch.Tensor] = None,
        force_mean_pool: bool = False,
        ref_z_batch: Optional[torch.Tensor] = None,
    ) -> ProbeOutput:
        """
        Pure forward-pass in-context probing (zero test-time gradient updates).
        """
        frame_in = torch.cat([perception.z_mot, perception.mode_probs], dim=-1)
        frame_feat = self.frame_proj(frame_in)

        effective_mask = mask & traj_mask.unsqueeze(-1)
        h_temp = self.temporal_pool(frame_feat, effective_mask)  # [B, N, D_mot]
        m_mean, m_std, _ = _masked_moments_and_max(perception.mode_probs, effective_mask, dim=2)
        se2_desc = compute_se2_trajectory_descriptors(
            obs_blind,
            mask=mask,
            traj_mask=traj_mask,
            out_dtype=h_temp.dtype,
            beta_v=beta_v,
            beta_omega=beta_omega,
        )  # [B, N, 28]
        desc_emb = self.traj_desc_proj(se2_desc)

        tmask_f = traj_mask.to(h_temp.dtype).unsqueeze(-1)
        h_traj = (
            self.mode_stat_fuse(torch.cat([h_temp, m_mean, m_std, desc_emb], dim=-1))
            + 0.40 * self.desc_skip(se2_desc)
        ) * tmask_f

        u_env_local = self.mlp_env(h_traj) * tmask_f  # [B, N, D_env]
        B, N, _ = u_env_local.shape
        n_valid = traj_mask.to(h_traj.dtype).sum(dim=1, keepdim=True).clamp(min=1.0)
        log_n_feat = (torch.log(n_valid) / math.log(16.0)).to(h_traj.dtype)  # [B, 1]

        rel_logits: Optional[torch.Tensor] = None
        if self.use_set_attention and not force_mean_pool:
            u_med = _masked_median_set(u_env_local, traj_mask)  # [B, D_env]
            delta_u = (u_env_local - u_med.unsqueeze(1)) * tmask_f
            delta_norm = torch.sqrt((delta_u * delta_u).mean(dim=-1, keepdim=True) + 1e-6)
            mad_norm = _masked_median_set(delta_norm, traj_mask).unsqueeze(1) * 1.4826 + 0.05
            mad_z = (delta_norm / mad_norm).clamp(0.0, 12.0)

            stall_diff = (m_mean[..., 3:4] - _masked_median_set(m_mean[..., 3:4], traj_mask).unsqueeze(1)).abs()
            valid_frames_n = effective_mask.to(h_traj.dtype).sum(dim=-1, keepdim=True).clamp(min=1.0)
            log_len_n = (torch.log(valid_frames_n / 20.0) / 2.0).clamp(-2.0, 2.0)

            dev_low = self.dev_down(delta_u)
            set_tokens = (self.set_down(u_env_local) + 0.25 * dev_low) * tmask_f
            for block in self.set_blocks:
                set_tokens = block(set_tokens, traj_mask)

            rel_in = torch.cat([set_tokens, dev_low, delta_norm, mad_z, stall_diff, log_len_n], dim=-1)
            rel_learned = self.learned_rel_scale * torch.tanh(self.reliability_gate(rel_in) / 3.0).squeeze(-1)
            if self.use_ebreak_prior:
                e_break = compute_e_break(
                    obs_blind=obs_blind, mask=mask, traj_mask=traj_mask, se2_desc=se2_desc
                ).to(h_traj.dtype)
                rel_scores = rel_learned - F.softplus(self.mad_penalty) * e_break.clamp(max=15.0)
            else:
                rel_scores = rel_learned
            rel_logits = rel_scores * tmask_f.squeeze(-1)

            if external_traj_weights is not None:
                w_traj = external_traj_weights.to(h_traj.dtype) * traj_mask.to(h_traj.dtype)
                w_traj = w_traj / w_traj.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            else:
                has_any = traj_mask.any(dim=-1, keepdim=True)
                safe_tmask = traj_mask.clone()
                safe_tmask[:, 0] = safe_tmask[:, 0] | (~has_any[:, 0])
                masked_scores = rel_scores.masked_fill(~safe_tmask, -1e4)
                w_traj = F.softmax(masked_scores, dim=-1) * traj_mask.to(h_traj.dtype)
                w_traj = w_traj / w_traj.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            self.last_traj_weights = w_traj.detach()

            u_weighted = (u_env_local * w_traj.unsqueeze(-1)).sum(dim=1)  # [B, D_env]

            # Multi-seed PMA weighted BEFORE post-attention FFN (preserving w_traj importance)
            seeds = self.pma_seed.expand(B, -1, -1)
            norm_tokens = self.pma_norm1(set_tokens) * tmask_f
            val_tokens = norm_tokens * (w_traj.unsqueeze(-1) * n_valid.unsqueeze(-1)).clamp(max=3.0)
            pooled = seeds + self.pma_attn(seeds, norm_tokens, val_tokens, traj_mask)
            pooled = pooled + self.pma_ffn(self.pma_norm2(pooled))
            pma_vec = pooled.reshape(B, -1)

            # Reliability-weighted Set Distributional Sufficient Statistics + SE(2) Cloud Eigenvalues
            inlier_q_mask = traj_mask & (w_traj >= (0.30 / n_valid))
            inlier_q_mask = torch.where(inlier_q_mask.any(dim=-1, keepdim=True), inlier_q_mask, traj_mask)
            n_inlier_q = inlier_q_mask.to(h_traj.dtype).sum(dim=1, keepdim=True).clamp(min=1.0)
            multi_cell_gate = (n_inlier_q > 1.5).to(h_traj.dtype)

            desc_wmean = (se2_desc * w_traj.unsqueeze(-1)).sum(dim=1)
            desc_wvar = (((se2_desc - desc_wmean.unsqueeze(1)) ** 2) * w_traj.unsqueeze(-1)).sum(dim=1)
            desc_wstd = torch.sqrt(desc_wvar + 1e-6) * multi_cell_gate
            desc_q85 = _masked_quantile_set(se2_desc, inlier_q_mask, q=0.85)
            desc_q15 = _masked_quantile_set(se2_desc, inlier_q_mask, q=0.15)
            desc_iqr = (desc_q85 - desc_q15).clamp(min=0.0, max=6.0) * multi_cell_gate

            cloud_desc = compute_weighted_se2_cloud_descriptors(
                obs_blind=obs_blind,
                mask=mask,
                traj_mask=traj_mask,
                w_traj=w_traj,
                out_dtype=h_traj.dtype,
                beta_v=beta_v,
                beta_omega=beta_omega,
                se2_desc=se2_desc,
            )

            h_base = self.mean_pool_proj(u_weighted)
            h_ctx_res = self.set_context_proj(
                torch.cat([pma_vec, desc_wmean, desc_wstd, desc_iqr, cloud_desc], dim=-1)
            )
            h_set = h_base + F.softplus(self.set_res_scale) * h_ctx_res
        else:
            if external_traj_weights is not None:
                w_traj = external_traj_weights.to(h_traj.dtype) * traj_mask.to(h_traj.dtype)
                w_traj = w_traj / w_traj.sum(dim=-1, keepdim=True).clamp(min=1e-6)
                u_mean = (u_env_local * w_traj.unsqueeze(-1)).sum(dim=1)
            else:
                u_mean, _, _ = _masked_moments_and_max(u_env_local, traj_mask, dim=1)
                w_traj = traj_mask.to(h_traj.dtype) / n_valid
            self.last_traj_weights = w_traj.detach()
            h_set = self.mean_pool_proj(u_mean)

        known_geom_desc, has_known_walls = compute_known_geometry_descriptors(
            obs_blind, mask=mask, traj_mask=traj_mask, out_dtype=h_set.dtype
        )
        h_set = h_set + self.known_geom_proj(known_geom_desc) * has_known_walls

        # Extract 4D batch chiral/vigor summary `z_batch = [delta_log_v, om_sig_step, om_abs_step, delta_log_turn]`
        v_med_um_s = (_masked_median_set(se2_desc[..., 16:17], traj_mask) * 100.0).squeeze(-1)  # [B]
        om_sig_s = (_masked_median_set(se2_desc[..., 22:23], traj_mask) * 10.0).squeeze(-1)  # [B] rad/s
        om_abs_s = (_masked_median_set(se2_desc[..., 18:19], traj_mask) * 10.0).squeeze(-1)  # [B] rad/s
        v_step_est = (v_med_um_s * 0.05).clamp(min=0.0)
        om_sig_step = (om_sig_s * 0.05).clamp(-1.4, 1.4)
        om_abs_step = (om_abs_s * 0.05).clamp(0.0, 1.4)
        om_res_step = torch.sqrt((om_abs_step * om_abs_step - om_sig_step * om_sig_step).clamp(min=0.0) + 1e-6)
        z_batch_est = torch.stack(
            [
                torch.log((v_step_est + 0.05) / (4.25 + 0.05)).clamp(-2.2, 1.0),
                om_sig_step,
                om_sig_step.abs(),
                torch.log((om_res_step + 0.02) / (0.20 + 0.02)).clamp(-1.8, 1.8),
            ],
            dim=-1,
        ).to(h_set.dtype)

        has_batch_ref = (ref_z_batch is not None) or (beta_v is not None)
        if ref_z_batch is not None:
            rzb = ref_z_batch.to(device=h_set.device, dtype=h_set.dtype)
            if rzb.shape[0] == 1 and B > 1:
                rzb = rzb.expand(B, -1)
            ref_in = torch.cat([z_batch_est - rzb, rzb], dim=-1)
            h_set = h_set + self.ref_batch_proj(ref_in)

        z_env_base = self.env_mu_head(h_set)
        z_env = self._apply_few_shot_latent_adapter(z_env_base)
        env_logvar = self.env_logvar_head(h_set).clamp(min=-10.0, max=6.0)
        z_batch_est = z_batch_est.to(z_env.dtype)
        vigor_shift_idx = (
            (z_batch_est[:, 0:1] - ref_z_batch.to(device=z_env.device, dtype=z_env.dtype)[:, 0:1])
            if ref_z_batch is not None
            else z_batch_est[:, 0:1]
        )

        # 8D Geometry-Free Local Temporal Switching-Dynamics Phenotype Bottleneck
        raw8 = compute_local_switching_traits(
            obs_blind=obs_blind,
            mode_probs=perception.mode_probs.detach(),
            mask=mask,
            traj_mask=traj_mask,
        )

        if self.training and bool(traj_mask.any().item()):
            with torch.no_grad():
                t_val = raw8[traj_mask]
                if t_val.shape[0] >= 4:
                    self.running_trait_mean.mul_(0.95).add_(0.05 * t_val.mean(dim=0))
                    self.running_trait_std.mul_(0.95).add_(0.05 * t_val.std(dim=0, unbiased=False).clamp(min=0.05))

        if self.use_disentanglement:
            # Non-Tautological Uncentered ZCA-Copula Randomized Rank-Normal PIT Bottleneck (Constraint 2b):
            # 1) Standardizes eval-time sub-rank jitter `u_jit` by within-FOV median/MAD so absolute regime
            #    speed cannot leak into the O(1/N) sub-rank remainder while preserving SE(2) & permutation equivariance.
            # 2) Uses uncentered within-FOV ZCA whitening + unit-sphere S^{63} projection without subtracting
            #    FOV means (sum_n z_rel_n != 0: zero algebraic zero-sum tautology, plus N=1 prior compatibility).
            with torch.amp.autocast("cuda", enabled=False):
                raw8_f = raw8.float()
                m_exp8 = traj_mask.unsqueeze(-1).expand(B, N, TRAIT_RAW_DIM)
                cnt8 = traj_mask.sum(dim=1, keepdim=True).unsqueeze(-1).float()  # [B, 1, 1]
                if self.training:
                    u_jit = torch.rand_like(raw8_f)
                    tie_eps = 1e-6 * torch.randn_like(raw8_f)
                else:
                    med8 = _masked_median_set(raw8_f, traj_mask).unsqueeze(1)
                    mad8 = _masked_median_set((raw8_f - med8).abs(), traj_mask).unsqueeze(1) * 1.4826 + 1e-3
                    z_loc8 = ((raw8_f - med8) / mad8).clamp(-6.0, 6.0) * m_exp8.float()
                    k_freq = torch.arange(1, TRAIT_RAW_DIM + 1, device=raw8_f.device, dtype=torch.float32).view(1, 1, -1)
                    h_base = 1.73 * z_loc8.sum(dim=-1, keepdim=True) + 2.39 * z_loc8 * k_freq + 0.53 * k_freq
                    u_jit = (0.5 + 0.45 * torch.sin(h_base)).clamp(1e-4, 1.0 - 1e-4)
                    tie_eps = torch.zeros_like(raw8_f)

                raw8_jit = raw8_f + tie_eps
                diff8 = raw8_jit.unsqueeze(2) - raw8_jit.unsqueeze(1)  # [B, N, N, 8]
                valid_j8 = m_exp8.unsqueeze(1)
                less8 = ((diff8 > 0.0) & valid_j8).float().sum(dim=2)
                eq8 = ((diff8 == 0.0) & valid_j8).float().sum(dim=2)
                strict_rank8 = 1.0 + less8 + 0.5 * (eq8 - 1.0).clamp(min=0.0)
                u_pit = ((strict_rank8 - 1.0 + u_jit) / cnt8.clamp(min=1.0)).clamp(1e-3, 1.0 - 1e-3)
                q_pit = math.sqrt(2.0) * torch.erfinv(2.0 * u_pit - 1.0) * m_exp8.float()

                # Uncentered within-FOV ZCA copula whitening: (1/N sum_n q_n q_n^T + lam I)^{-1/2} q_n
                cov_fov = torch.einsum("bnk,bnj->bkj", q_pit, q_pit) / cnt8.clamp(min=1.0)
                eye8 = torch.eye(TRAIT_RAW_DIM, device=raw8_f.device, dtype=torch.float32).unsqueeze(0)
                cov_reg = cov_fov + 0.08 * eye8
                evals_t, evecs_t = torch.linalg.eigh(cov_reg)
                inv_sqrt = evecs_t @ (evals_t.clamp(min=1e-3).rsqrt().unsqueeze(-1) * evecs_t.transpose(-1, -2))
                q_zca = torch.einsum("bnk,bkj->bnj", q_pit, inv_sqrt) * m_exp8.float()
                q_rms = torch.sqrt((q_zca * q_zca).sum(dim=1, keepdim=True) / cnt8.clamp(min=1.0) + 1e-6)
                q_fov = (q_zca / q_rms) * m_exp8.float()

            # Environment-conditioned baseline normalizer for N == 1 single-trajectory inference
            prior_params = self.single_cell_trait_prior(z_env.detach().float())  # [B, 16]
            d_mu, d_log_std = prior_params.chunk(2, dim=-1)
            rt_mean = self.running_trait_mean.detach().clone().view(1, 1, TRAIT_RAW_DIM)
            rt_std = self.running_trait_std.detach().clone().view(1, 1, TRAIT_RAW_DIM)
            mu_env = rt_mean + d_mu.unsqueeze(1)
            std_env = (rt_std * torch.exp(0.5 * torch.tanh(d_log_std).unsqueeze(1))).clamp(min=0.05)
            q_single = ((raw8 - mu_env) / std_env).clamp(-4.0, 4.0) * m_exp8.float()

            if self.training:
                multi_m = traj_mask & (n_valid.squeeze(-1) > 1.5).unsqueeze(-1)
                if multi_m.any():
                    self.last_single_trait_aux_loss = F.smooth_l1_loss(q_single[multi_m], q_fov[multi_m].detach())
                else:
                    self.last_single_trait_aux_loss = None
            else:
                self.last_single_trait_aux_loss = None

            use_rank = (n_valid > 1.5).float().unsqueeze(-1)
            trait_in = (use_rank * q_fov + (1.0 - use_rank) * q_single).to(h_traj.dtype) * tmask_f
        else:
            self.last_single_trait_aux_loss = None
            trait_in = raw8.to(h_traj.dtype) * tmask_f

        z_trait_raw = self.mlp_trait(trait_in)
        z_trait = F.normalize(z_trait_raw, p=2, dim=-1, eps=1e-6) * tmask_f

        env_unc = torch.cat([z_env, env_logvar, log_n_feat], dim=-1)
        raw_cont_mean, base_std = self._predict_ensemble_cont(
            z_env, env_unc, record_heads=bool(self.training)
        )
        if not self.training:
            self.last_head_means = None
            self.last_head_stds = None

        # 5-NN global distance for epistemic OOD variance & train-fixed conformal scale sigma_tr(x)
        n_bank = int(self.cal_bank_size.item())
        if not self.training and n_bank >= 5 and self.cal_mode != "none":
            d_knn = self._knn_dist_bank(z_env.detach(), self.cal_z_bank, n_bank).unsqueeze(-1).to(z_env.dtype)
            d_thresh = self.cal_d_ood_thresh.to(z_env.dtype)
            d_thresh_tr = self.cal_d_ood_thresh_tr.to(z_env.dtype)
            ood_excess = (
                F.relu(d_knn - d_thresh)
                if self.cal_mode == "val_full_ood"
                else torch.zeros((B, 1), device=z_env.device, dtype=z_env.dtype)
            )
            ood_excess_tr = (
                F.relu(d_knn - d_thresh_tr)
                if self.cal_mode == "val_full_ood"
                else torch.zeros((B, 1), device=z_env.device, dtype=z_env.dtype)
            )
        else:
            ood_excess = torch.zeros((B, 1), device=z_env.device, dtype=z_env.dtype)
            ood_excess_tr = torch.zeros((B, 1), device=z_env.device, dtype=z_env.dtype)

        if not self.training and self.cal_mode != "none":
            aleatoric_std = base_std * self.cal_cont_std_scale.to(base_std.dtype).unsqueeze(0)
            if self.cal_mode == "val_full_ood":
                cont_ood = ood_excess.expand(B, base_std.shape[-1]).clone()
                cont_ood_tr = ood_excess_tr.expand(B, base_std.shape[-1]).clone()
                for k_idx in range(base_std.shape[-1]):
                    n_k_pos = (
                        int(self.cal_target_pos_counts[k_idx].item())
                        if self.cal_target_pos_counts.numel() > k_idx
                        else 0
                    )
                    if n_k_pos >= 5:
                        d_k = self._knn_dist_bank(
                            z_env.detach(), self.cal_target_pos_banks[k_idx], n_k_pos
                        ).to(base_std.dtype)
                        k_thresh = self.cal_target_d_thresh[k_idx].to(base_std.dtype)
                        k_thresh_tr = self.cal_target_d_thresh_tr[k_idx].to(base_std.dtype)
                        cont_ood[:, k_idx] = torch.maximum(cont_ood[:, k_idx], F.relu(d_k - k_thresh))
                        cont_ood_tr[:, k_idx] = torch.maximum(cont_ood_tr[:, k_idx], F.relu(d_k - k_thresh_tr))
                epistemic_std = self.cal_ood_alpha.to(base_std.dtype) * cont_ood
            else:
                epistemic_std = torch.zeros_like(base_std)
                cont_ood_tr = torch.zeros_like(base_std)
            sigma_tr = torch.sqrt(
                base_std * base_std
                + (float(CONFORMAL_TR_OOD_ALPHA) * (cont_ood_tr + 0.65 * cont_ood_tr * cont_ood_tr)) ** 2
                + 1e-12
            )
            conformal_hw90 = self.cal_conformal_q90.to(base_std.dtype).unsqueeze(0) * sigma_tr
        else:
            aleatoric_std = base_std
            epistemic_std = torch.zeros_like(base_std)
            conformal_hw90 = 1.6448536 * base_std

        pre_ood_logits: Dict[str, torch.Tensor] = {}
        disc_logits: Dict[str, torch.Tensor] = {}
        for idx_t, (task_name, head) in enumerate(self.disc_heads.items()):
            raw_l = head(z_env)
            if not self.training and self.cal_mode != "none":
                temp_base = self.cal_disc_temp[idx_t].to(raw_l.dtype).clamp(min=0.2)
                pre_ood_l = raw_l / temp_base
                if self.cal_mode == "val_full_ood":
                    n_t_pos = int(self.cal_disc_pos_counts[idx_t].item()) if self.cal_disc_pos_counts.numel() > idx_t else 0
                    if n_t_pos >= 5:
                        d_t = self._knn_dist_bank(z_env.detach(), self.cal_disc_pos_banks[idx_t], n_t_pos).unsqueeze(-1).to(raw_l.dtype)
                        t_thresh = self.cal_disc_d_thresh[idx_t].to(raw_l.dtype)
                        task_ood = torch.maximum(ood_excess, F.relu(d_t - t_thresh))
                    else:
                        task_ood = ood_excess
                    beta_val = self.cal_ood_disc_beta.to(raw_l.dtype).clamp(min=4.0)
                    disc_logits[task_name] = pre_ood_l / (1.0 + beta_val * (task_ood + 1.5 * task_ood * task_ood))
                else:
                    disc_logits[task_name] = pre_ood_l
            else:
                pre_ood_l = raw_l
                disc_logits[task_name] = raw_l
            pre_ood_logits[task_name] = pre_ood_l

        obs_score, obs_mask = self.compute_physical_observability(
            pre_ood_logits=pre_ood_logits,
            v_med_um_s=v_med_um_s,
            known_geom_desc=known_geom_desc,
            has_batch_reference=has_batch_ref,
        )

        cont_mean = raw_cont_mean
        if not self.training:
            unobs_std = (1.0 - obs_score) * 2.0
            cont_std = torch.sqrt(
                aleatoric_std * aleatoric_std + epistemic_std * epistemic_std + unobs_std * unobs_std + 1e-12
            )
            conformal_hw90 = torch.sqrt(conformal_hw90 * conformal_hw90 + (1.6448536 * unobs_std) ** 2 + 1e-12)
        else:
            cont_std = base_std

        raw_conf = torch.sigmoid(self.conf_head(env_unc))
        if not self.training and self.cal_mode == "val_full_ood":
            raw_conf = raw_conf / torch.sqrt(1.0 + 4.0 * ood_excess)
        probe_confidence = raw_conf.clamp(min=1e-6, max=1.0)

        del x_kin
        return ProbeOutput(
            z_trait=z_trait,
            u_env_local=u_env_local,
            z_env=z_env,
            env_logvar=env_logvar,
            cont_mean=cont_mean,
            cont_std=cont_std,
            disc_logits=disc_logits,
            probe_confidence=probe_confidence,
            identifiability_index=obs_score,
            applicability_mask=obs_mask,
            raw_cont_mean=raw_cont_mean,
            raw_cont_std=base_std,
            rel_logits=rel_logits,
            z_batch=z_batch_est,
            conformal_halfwidth_90=conformal_hw90,
            observability_mask=obs_mask,
            vigor_shift_index=vigor_shift_idx,
            has_batch_reference=has_batch_ref,
        )

    @torch.no_grad()
    def extract_batch_anchor(self, obs_ref: TopDownObservationBatch) -> torch.Tensor:
        """
        Extract 6D batch kinematic baseline anchor [B, 6] from reference observation O_ref:
        (log v_bar, log sigma_v, log |omega_bar|, log R_g, pers_1, straightness)
        strictly on blind-geometry observables.
        """
        obs_b = obs_ref.blind_copy()
        B, N, T, _ = obs_b.positions.shape
        device = obs_b.positions.device
        eff_m = obs_b.mask & obs_b.traj_mask.unsqueeze(-1)
        if T < 2:
            return torch.zeros((B, 6), device=device, dtype=torch.float32)

        pos64 = obs_b.positions.to(torch.float64)
        tim64 = obs_b.times.to(torch.float64)
        sm64 = eff_m[:, :, 1:] & eff_m[:, :, :-1]
        dr64 = torch.where(
            sm64.unsqueeze(-1),
            pos64[:, :, 1:, :] - pos64[:, :, :-1, :],
            torch.zeros_like(pos64[:, :, 1:, :]),
        )
        dt64 = torch.where(
            sm64,
            (tim64[:, :, 1:] - tim64[:, :, :-1]).clamp(min=1e-4),
            torch.full_like(tim64[:, :, 1:], 0.05),
        )
        slen64 = torch.sqrt((dr64 * dr64).sum(dim=-1) + 1e-16) * sm64.to(torch.float64)
        cnt_s = sm64.to(torch.float64).sum(dim=-1).clamp(min=1.0)
        sp = slen64 / dt64
        raw_sp = (sp * sm64.to(torch.float64)).sum(dim=-1) / cnt_s
        sp_std = torch.sqrt((((sp - raw_sp.unsqueeze(-1)) ** 2) * sm64.to(torch.float64)).sum(dim=-1) / cnt_s + 1e-12)

        moving = sm64 & (slen64 > 1e-6)
        if T >= 3:
            cos_h = torch.where(moving, dr64[..., 0] / slen64.clamp(min=1e-8), torch.zeros_like(slen64))
            sin_h = torch.where(moving, dr64[..., 1] / slen64.clamp(min=1e-8), torch.zeros_like(slen64))
            tm64 = sm64[:, :, 1:] & sm64[:, :, :-1]
            cross = sin_h[:, :, 1:] * cos_h[:, :, :-1] - cos_h[:, :, 1:] * sin_h[:, :, :-1]
            dot = cos_h[:, :, 1:] * cos_h[:, :, :-1] + sin_h[:, :, 1:] * sin_h[:, :, :-1]
            dth64 = torch.atan2(cross, dot)
            min_step = torch.minimum(slen64[:, :, 1:], slen64[:, :, :-1])
            turn_gate = ((min_step - 0.25) / 0.31).clamp(0.0, 1.0)
            tm_cnt = tm64.to(torch.float64).sum(dim=-1).clamp(min=1.0)
            abs_om = ((dth64.abs() * turn_gate) / dt64[:, :, 1:]) * tm64.to(torch.float64)
            raw_abs_om = abs_om.sum(dim=-1) / tm_cnt
            pers1 = (torch.cos(dth64 * turn_gate) * tm64.to(torch.float64)).sum(dim=-1) / tm_cnt
        else:
            raw_abs_om = torch.zeros_like(raw_sp)
            pers1 = torch.zeros_like(raw_sp)

        rel_p64 = torch.cumsum(dr64, dim=2)
        mean_p64 = (rel_p64 * sm64.unsqueeze(-1).to(torch.float64)).sum(dim=2, keepdim=True) / cnt_s.view(B, N, 1, 1)
        pc64 = (rel_p64 - mean_p64) * sm64.unsqueeze(-1).to(torch.float64)
        raw_rg = torch.sqrt((pc64 * pc64).sum(dim=-1).sum(dim=-1) / cnt_s + 1e-12)

        net_disp = torch.sqrt((dr64.sum(dim=2) ** 2).sum(dim=-1) + 1e-12)
        total_path = slen64.sum(dim=2)
        straight = torch.where(
            total_path > 1e-2,
            (net_disp / total_path.clamp(min=1e-4)).clamp(0.0, 1.0),
            torch.zeros_like(total_path),
        )

        feats6 = torch.stack(
            [
                torch.log(raw_sp.clamp(min=1e-2)),
                torch.log(sp_std.clamp(min=1e-2)),
                torch.log(raw_abs_om.clamp(min=1e-3)),
                torch.log(raw_rg.clamp(min=1e-2)),
                pers1,
                straight,
            ],
            dim=-1,
        ).float()

        # Pure coordinate-wise set median (50%-breakdown robust without heuristic E_break filter)
        return _masked_median_set(feats6, obs_b.traj_mask)

    @torch.no_grad()
    def fit_wt_baseline_from_anchors(
        self,
        anchors_tr: torch.Tensor,
        batch_delta_pairs: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        ridge: float = 1e-2,
    ) -> None:
        """Store canonical WT baseline anchor (median over training standard motile wide-chamber anchors)."""
        if anchors_tr.numel() == 0:
            return
        device = self.cal_wt_baseline.device
        anc = anchors_tr.detach().float().to(device)
        self.cal_wt_baseline.copy_(anc.median(dim=0).values)
        self.cal_has_wt_baseline.fill_(True)

        if batch_delta_pairs is not None:
            x_d, y_d = batch_delta_pairs
            if x_d.shape[0] >= 4 and x_d.shape == y_d.shape and x_d.shape[-1] == 6:
                x_f = x_d.detach().float().to(device)
                y_f = y_d.detach().float().to(device)
                eye6 = torch.eye(6, device=device, dtype=torch.float32) * float(ridge)
                w_fit = torch.linalg.solve(x_f.T @ x_f + eye6, x_f.T @ y_f)
                self.cal_batch_W.copy_(w_fit)
                self.cal_has_batch_W.fill_(True)

    @torch.no_grad()
    def estimate_anisotropic_drag(
        self,
        obs_query: TopDownObservationBatch,
        obs_ref: TopDownObservationBatch,
        ref_baseline_obs: Optional[TopDownObservationBatch] = None,
        ref_expected_speed_um_s: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Estimate decoupled translational mobility ratio `beta_v` and rotational mobility ratio `beta_omega`
        from reference control `obs_ref` relative to baseline without rescaling spatial (x, y) coordinates!
        """
        device = obs_query.positions.device
        b_ref = self.extract_batch_anchor(obs_ref.to(device))  # [B_r, 6]
        b_ref_pool = b_ref.median(dim=0, keepdim=True).values if b_ref.shape[0] > 1 else b_ref

        if ref_baseline_obs is not None:
            b_base = self.extract_batch_anchor(ref_baseline_obs.to(device))
            b_base_pool = b_base.median(dim=0, keepdim=True).values if b_base.shape[0] > 1 else b_base
        elif bool(self.cal_has_wt_baseline.item()):
            b_base_pool = self.cal_wt_baseline.to(device=device, dtype=torch.float32).unsqueeze(0)
        else:
            b_base_pool = b_ref_pool

        if ref_expected_speed_um_s is not None:
            v_base = torch.full((1,), float(ref_expected_speed_um_s), device=device, dtype=torch.float32).clamp(min=1e-2)
        else:
            v_base = torch.exp(b_base_pool[:, 0]).clamp(min=1e-2)
        v_ref = torch.exp(b_ref_pool[:, 0]).clamp(min=1e-2)
        beta_v = (v_ref / v_base).clamp(0.20, 2.5)  # [1]

        om_base = torch.exp(b_base_pool[:, 2]).clamp(min=5e-2)
        om_ref = torch.exp(b_ref_pool[:, 2]).clamp(min=5e-2)
        beta_omega = (om_ref / om_base).clamp(0.15, 2.5)  # [1]

        if bool(self.cal_has_batch_W.item()):
            delta_b = b_ref_pool - b_base_pool
            corr_b = delta_b @ self.cal_batch_W.to(device=device, dtype=torch.float32)
            beta_v = (beta_v / torch.exp(corr_b[:, 0].clamp(-0.30, 0.30))).clamp(0.20, 2.5)
            beta_omega = (beta_omega / torch.exp(corr_b[:, 2].clamp(-0.30, 0.30))).clamp(0.15, 2.5)

        # Also extract signed chiral angular bias omega_chiral (rad/s) for asymmetric cargo / uniflagellate batches
        ref_b = obs_ref.blind_copy().to(device)
        se2_ref = compute_se2_trajectory_descriptors(ref_b, ref_b.mask, ref_b.traj_mask)
        om_chiral_ref = (_masked_median_set(se2_ref[..., 22:23], ref_b.traj_mask) * 10.0).median().view(1)
        if ref_baseline_obs is not None:
            base_b = ref_baseline_obs.blind_copy().to(device)
            se2_base = compute_se2_trajectory_descriptors(base_b, base_b.mask, base_b.traj_mask)
            om_chiral_base = (_masked_median_set(se2_base[..., 22:23], base_b.traj_mask) * 10.0).median().view(1)
        else:
            om_chiral_base = torch.zeros_like(om_chiral_ref)

        # Strictly reference-only drag estimation (never peeks at `obs_query` kinematics)
        return {
            "beta_drag": beta_v.detach(),
            "beta_v": beta_v.detach(),
            "beta_omega": beta_omega.detach(),
            "omega_chiral_rad_s": om_chiral_ref.detach(),
            "delta_omega_chiral_rad_s": (om_chiral_ref - om_chiral_base).detach(),
            "b_ref": b_ref_pool.squeeze(0).detach(),
            "b_base": b_base_pool.squeeze(0).detach(),
        }

    @torch.no_grad()
    def apply_reference_anchor(
        self,
        obs_query: TopDownObservationBatch,
        obs_ref: TopDownObservationBatch,
        ref_baseline_obs: Optional[TopDownObservationBatch] = None,
        ref_expected_speed_um_s: Optional[float] = None,
    ) -> Tuple[TopDownObservationBatch, Dict[str, torch.Tensor]]:
        """
        Geometry-preserving anisotropic reference calibration:
        leaves spatial coordinates `obs_query.positions` untouched whenever `beta_omega / beta_v <= 1.25`
        via curvature gate `g_iso` (preserving exact microchamber geometry such as D = 120 um without
        rigid isotropic shrinkage); returns unmutated `obs_query` alongside decoupled `(beta_v, beta_omega)`
        mobility factors consumed in kinematic rate space.
        """
        info = self.estimate_anisotropic_drag(
            obs_query=obs_query,
            obs_ref=obs_ref,
            ref_baseline_obs=ref_baseline_obs,
            ref_expected_speed_um_s=ref_expected_speed_um_s,
        )
        return obs_query, info

    def forward_spatial_field(
        self,
        perception: nn.Module,
        obs_blind: TopDownObservationBatch,
        grid_shape: Tuple[int, int] = (4, 4),
        grid_bounds_xy: Optional[torch.Tensor] = None,
        branch_masks: Optional[Dict[str, torch.Tensor]] = None,
        min_frames_per_patch: int = 10,
        kernel_sigma_um: Optional[float] = None,
        subsegment_steps: int = 25,
        dt: float = 0.05,
    ) -> SpatialFieldProbeOutput:
        """
        Spatially heterogeneous microenvironment field inference z_env(x, y):
        slices valid trajectories into `subsegment_steps` windows, re-encodes each
        sub-segment through `perception` + `temporal_pool` + `se2_desc`, and pools local
        tokens onto a (G_y, G_x) grid with smooth Gaussian kernels and global fallback.
        """
        obs_b = obs_blind.blind_copy()
        B, N, T, _ = obs_b.positions.shape
        device = obs_b.positions.device
        dtype = obs_b.positions.dtype
        G_y, G_x = int(grid_shape[0]), int(grid_shape[1])

        if grid_bounds_xy is None:
            eff_all = obs_b.mask & obs_b.traj_mask.unsqueeze(-1)
            b_list = []
            for b in range(B):
                pts = obs_b.positions[b][eff_all[b]]
                if pts.numel() == 0:
                    b_list.append(torch.tensor([-50.0, -50.0, 50.0, 50.0], device=device, dtype=dtype))
                else:
                    mn = pts.min(dim=0).values
                    mx = pts.max(dim=0).values
                    span = (mx - mn).clamp(min=20.0)
                    pad = 0.05 * span
                    cen = 0.5 * (mn + mx)
                    half = 0.5 * span + pad
                    b_list.append(torch.cat([cen - half, cen + half], dim=-1))
            bounds = torch.stack(b_list, dim=0)
        else:
            bounds = grid_bounds_xy.to(device=device, dtype=dtype)
            if bounds.ndim == 1:
                bounds = bounds.unsqueeze(0)
            if bounds.shape[0] == 1 and B > 1:
                bounds = bounds.expand(B, 4)

        x_kin_full = compute_kinematic_features(obs_b, canonical_dt=dt)
        eff_full = obs_b.mask & obs_b.traj_mask.unsqueeze(-1)
        perc_full = perception(x_kin_full, eff_full)
        global_probe = self.forward(
            perc_full, obs_b.mask, obs_b.traj_mask, x_kin=x_kin_full, obs_blind=obs_b
        )
        w_traj = (
            self.last_traj_weights.to(dtype)
            if self.last_traj_weights is not None
            else (obs_b.traj_mask.to(dtype) / obs_b.traj_mask.to(dtype).sum(dim=1, keepdim=True).clamp(min=1.0))
        )
        u_global = (global_probe.u_env_local * w_traj.unsqueeze(-1)).sum(dim=1, keepdim=True)

        seg_step = max(2, int(subsegment_steps))
        starts = list(range(0, T, seg_step))
        if len(starts) > 1 and (T - starts[-1]) < min_frames_per_patch:
            starts = starts[:-1]
        if not starts:
            starts = [0]

        seg_u_list, seg_pos_list, seg_w_list, seg_cnt_list = [], [], [], []
        for st in starts:
            en = min(T, st + seg_step)
            seg_obs = obs_b.slice_time(st, en)
            seg_eff = seg_obs.mask & seg_obs.traj_mask.unsqueeze(-1)
            seg_cnt = seg_eff.sum(dim=-1)
            seg_valid = seg_obs.traj_mask & (seg_cnt >= min_frames_per_patch)
            if not seg_valid.any():
                seg_valid = seg_obs.traj_mask & (seg_cnt >= 2)

            x_kin_s = compute_kinematic_features(seg_obs, canonical_dt=dt)
            perc_s = perception(x_kin_s, seg_eff)

            frame_in_s = torch.cat([perc_s.z_mot, perc_s.mode_probs], dim=-1)
            frame_feat_s = self.frame_proj(frame_in_s)
            h_temp_s = self.temporal_pool(frame_feat_s, seg_eff)
            m_mean_s, m_std_s, _ = _masked_moments_and_max(perc_s.mode_probs, seg_eff, dim=2)
            se2_s = compute_se2_trajectory_descriptors(
                seg_obs, mask=seg_obs.mask, traj_mask=seg_obs.traj_mask, out_dtype=h_temp_s.dtype
            )
            desc_emb_s = self.traj_desc_proj(se2_s)
            tmask_s = seg_valid.to(h_temp_s.dtype).unsqueeze(-1)
            h_traj_s = (
                self.mode_stat_fuse(torch.cat([h_temp_s, m_mean_s, m_std_s, desc_emb_s], dim=-1))
                + 0.40 * self.desc_skip(se2_s)
            ) * tmask_s
            u_env_s = self.mlp_env(h_traj_s) * tmask_s

            seg_cnt_f = seg_cnt.to(dtype).clamp(min=1.0).unsqueeze(-1)
            seg_center = (seg_obs.positions * seg_eff.unsqueeze(-1).to(dtype)).sum(dim=2) / seg_cnt_f

            seg_w = w_traj * seg_valid.to(dtype) * (seg_cnt.to(dtype) / float(seg_step)).clamp(max=1.0)
            seg_u_list.append(u_env_s)
            seg_pos_list.append(seg_center)
            seg_w_list.append(seg_w)
            seg_cnt_list.append(seg_cnt.to(dtype) * seg_valid.to(dtype))

        u_seg = torch.cat(seg_u_list, dim=1)
        pos_seg = torch.cat(seg_pos_list, dim=1)
        w_seg = torch.cat(seg_w_list, dim=1)
        cnt_seg = torch.cat(seg_cnt_list, dim=1)

        x_min, y_min, x_max, y_max = bounds[:, 0], bounds[:, 1], bounds[:, 2], bounds[:, 3]
        dx = (x_max - x_min).clamp(min=1e-3) / float(G_x)
        dy = (y_max - y_min).clamp(min=1e-3) / float(G_y)

        gx_coords = (torch.arange(G_x, device=device, dtype=dtype) + 0.5).view(1, 1, G_x) * dx.view(B, 1, 1) + x_min.view(B, 1, 1)
        gy_coords = (torch.arange(G_y, device=device, dtype=dtype) + 0.5).view(1, G_y, 1) * dy.view(B, 1, 1) + y_min.view(B, 1, 1)
        cell_centers = torch.stack([gx_coords.expand(B, G_y, G_x), gy_coords.expand(B, G_y, G_x)], dim=-1).reshape(B, G_y * G_x, 2)

        if kernel_sigma_um is None:
            sigma = (0.60 * torch.maximum(dx, dy)).clamp(min=5.0).view(B, 1, 1)
        else:
            sigma = torch.full((B, 1, 1), max(float(kernel_sigma_um), 1e-3), device=device, dtype=dtype)

        diff = cell_centers.unsqueeze(2) - pos_seg.unsqueeze(1)
        dist2 = (diff * diff).sum(dim=-1)
        k_raw = torch.exp(-0.5 * dist2 / (sigma * sigma))
        k_weighted = k_raw * w_seg.unsqueeze(1) * float(N)

        w_sum = k_weighted.sum(dim=-1, keepdim=True)
        cov_raw = (k_raw * (w_seg > 0).to(dtype).unsqueeze(1) * (cnt_seg / float(seg_step)).unsqueeze(1)).sum(dim=-1)

        u_patch = torch.bmm(k_weighted, u_seg) / w_sum.clamp(min=1e-6)
        rho = w_sum / (w_sum + 0.03)
        u_eff = rho * u_patch + (1.0 - rho) * u_global

        # Local patch-level set context (when use_set_attention=True, evaluate set_context_proj with local weighted se2)
        h_patch_base = self.mean_pool_proj(u_eff)
        if self.use_set_attention:
            # Map local sub-segment SE2 descriptors onto patches for consistent latent space with global forward()
            seg_se2_list = []
            for st in starts:
                en = min(T, st + seg_step)
                seg_obs = obs_b.slice_time(st, en)
                seg_se2_list.append(
                    compute_se2_trajectory_descriptors(
                        seg_obs, mask=seg_obs.mask, traj_mask=seg_obs.traj_mask, out_dtype=dtype
                    )
                )
            se2_seg = torch.cat(seg_se2_list, dim=1)  # [B, M_seg, 28]
            se2_patch_mean = torch.bmm(k_weighted, se2_seg) / w_sum.clamp(min=1e-6)  # [B, P, 28]
            P_cells = G_y * G_x
            pma_zeros = torch.zeros((B, P_cells, self.d_set * 2), device=device, dtype=dtype)
            std_zeros = torch.zeros_like(se2_patch_mean)
            cloud_zeros = torch.zeros((B, P_cells, CLOUD_DESC_DIM), device=device, dtype=dtype)
            h_patch = h_patch_base + F.softplus(self.set_res_scale) * self.set_context_proj(
                torch.cat([pma_zeros, se2_patch_mean, std_zeros, std_zeros, cloud_zeros], dim=-1)
            )
        else:
            h_patch = h_patch_base

        z_env_p = self._apply_few_shot_latent_adapter(self.env_mu_head(h_patch))
        env_logvar_p = self.env_logvar_head(h_patch).clamp(min=-10.0, max=6.0)

        eff_n_p = (cov_raw.clamp(min=1.0)).unsqueeze(-1)
        log_n_p = torch.log(eff_n_p) / math.log(16.0)
        env_unc_p = torch.cat([z_env_p, env_logvar_p, log_n_p], dim=-1)
        raw_cont_mean_p, base_std_p = self._predict_ensemble_cont(z_env_p, env_unc_p, record_heads=False)

        if not self.training and self.cal_mode != "none":
            aleatoric_p = base_std_p * self.cal_cont_std_scale.to(dtype).view(1, 1, -1)
        else:
            aleatoric_p = base_std_p

        pre_ood_p: Dict[str, torch.Tensor] = {}
        disc_p: Dict[str, torch.Tensor] = {}
        for idx_t, (task_name, head) in enumerate(self.disc_heads.items()):
            raw_l = head(z_env_p)
            if not self.training and self.cal_mode != "none":
                pre_ood_p[task_name] = raw_l / self.cal_disc_temp[idx_t].to(dtype).clamp(min=0.2)
            else:
                pre_ood_p[task_name] = raw_l
            disc_p[task_name] = pre_ood_p[task_name]

        i_k_p, _ = self.compute_physical_observability(pre_ood_p, has_batch_reference=False)
        cont_mean_p = raw_cont_mean_p
        if not self.training:
            cont_std_p = torch.sqrt(
                aleatoric_p * aleatoric_p + ((1.0 - i_k_p) * 2.0) ** 2 + 1e-12
            )
        else:
            cont_std_p = base_std_p

        cov_blend = cov_raw / (cov_raw + 0.5)
        cont_std_p = torch.sqrt(cont_std_p * cont_std_p + (0.75 * (1.0 - cov_blend.unsqueeze(-1))) ** 2 + 1e-12)

        flow_names = self.disc_tasks.get("flow_regime", DISCRETE_TASKS["flow_regime"])
        flow_idx = flow_names.index("poiseuille_flow") if "poiseuille_flow" in flow_names else 1
        flow_prob_p = F.softmax(disc_p["flow_regime"], dim=-1)[..., flow_idx]

        z_env_field = z_env_p.view(B, G_y, G_x, self.d_env)
        cont_mean_field = cont_mean_p.view(B, G_y, G_x, self.cont_dim)
        cont_std_field = cont_std_p.view(B, G_y, G_x, self.cont_dim)
        flow_prob_field = flow_prob_p.view(B, G_y, G_x)
        patch_coverage = cov_raw.view(B, G_y, G_x)
        ident_field = i_k_p.view(B, G_y, G_x, self.cont_dim)

        branch_summaries: Optional[Dict[str, Dict[str, torch.Tensor]]] = None
        if branch_masks is not None:
            branch_summaries = {}
            for b_name, b_mask in branch_masks.items():
                bm = b_mask.to(device=device, dtype=torch.bool)
                if bm.ndim == 2:
                    bm = bm.unsqueeze(0).expand(B, G_y, G_x)
                bm_f = bm.to(dtype)
                bw = patch_coverage * bm_f
                has_bw = bw.sum(dim=(-2, -1), keepdim=True) > 1e-4
                bw_eff = torch.where(has_bw, bw, bm_f)
                bw_norm = bw_eff / bw_eff.sum(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
                branch_summaries[b_name] = {
                    "cont_mean": (cont_mean_field * bw_norm.unsqueeze(-1)).sum(dim=(-3, -2)),
                    "cont_std": torch.sqrt(((cont_std_field ** 2) * bw_norm.unsqueeze(-1)).sum(dim=(-3, -2)) + 1e-12),
                    "flow_prob": (flow_prob_field * bw_norm).sum(dim=(-2, -1)),
                    "coverage": bw.sum(dim=(-2, -1)),
                }

        return SpatialFieldProbeOutput(
            grid_bounds_xy=bounds,
            grid_shape=(G_y, G_x),
            z_env_field=z_env_field,
            cont_mean_field=cont_mean_field,
            cont_std_field=cont_std_field,
            flow_prob_field=flow_prob_field,
            patch_coverage=patch_coverage,
            identifiability_field=ident_field,
            branch_summaries=branch_summaries,
        )
