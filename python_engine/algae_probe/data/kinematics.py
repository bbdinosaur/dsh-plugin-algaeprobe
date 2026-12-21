"""Translation-invariant kinematic & optional 2D boundary feature extraction."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from algae_probe.contracts import TopDownObservationBatch, compute_2d_boundary_features


def compute_kinematic_features(
    obs: TopDownObservationBatch,
    canonical_dt: float = 0.05,
    speed_scale: float = 100.0,
    accel_scale: float = 500.0,
    omega_scale: float = 10.0,
    wall_decay_um: float = 10.0,
    beta_v: torch.Tensor | float | None = None,
    beta_omega: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """
    Compute 16-dim strictly translation-invariant kinematic features from TopDownObservationBatch.

    Optional `beta_v` (translational mobility ratio) and `beta_omega` (rotational mobility ratio)
    perform anisotropic cargo/batch kinematic renormalization strictly in rate space without
    rescaling spatial coordinates `(x, y)` or chamber geometry.

    Channels [0:12] (strictly translation-invariant motion features, never using absolute (x, y)):
      0: normalized speed v_t / speed_scale (um/s)
      1: normalized tangential acceleration a_t / accel_scale (um/s^2)
      2: heading cosine difference cos(theta_t) - cos(theta_{t-1})
      3: heading sine difference sin(theta_t) - sin(theta_{t-1})
      4: normalized signed turning angle Delta theta_t / pi in [-1, 1]
      5: normalized angular rate (Delta theta_t / dt_t) / omega_scale
      6: multi-lag directional persistence cos(theta_t - theta_{t-1}) (k=1)
      7: multi-lag directional persistence cos(theta_t - theta_{t-2}) (k=2)
      8: multi-lag directional persistence cos(theta_t - theta_{t-4}) (k=4)
      9: multi-lag directional persistence cos(theta_t - theta_{t-8}) (k=8)
     10: local 1 s (20-frame causal) straightness / tortuosity ratio ||r_t - r_{t-W}|| / path_len in [0, 1]
     11: log-step-dt indicator log(dt_t / canonical_dt)

    Channels [12:16] (observable 2D boundary features; strictly zeroed with has_geometry=0 in Blind-Geometry Probing):
     12: normalized wall proximity exp(-d_wall / 10 um)
     13: wall-normal approach velocity (v_t . n_wall) / speed_scale
     14: tangential gliding alignment |v_t x n_wall| / speed_scale
     15: has_geometry indicator bit (1.0 when geometry/boundary provided, else 0.0)

    Returns:
        X_kin: FloatTensor[B, N, T, 16]
    """
    obs.validate()

    pos = obs.positions.to(torch.float64)  # [B, N, T, 2], float64 avoids subtraction cancellation
    times = obs.times.to(torch.float64)  # [B, N, T]
    mask = obs.mask & obs.traj_mask.unsqueeze(-1)  # [B, N, T]
    B, N, T, _ = pos.shape
    device = pos.device
    dtype = torch.float64
    out_dtype = torch.float32
    eps = 1e-6

    if T == 0:
        return torch.zeros((B, N, 0, 16), device=device, dtype=out_dtype)

    # Causal step displacements & dt (t=0 has step=0)
    dr = torch.zeros_like(pos)
    dt = torch.full((B, N, T), canonical_dt, device=device, dtype=dtype)
    step_valid = torch.zeros((B, N, T), device=device, dtype=torch.bool)

    if T > 1:
        dr[:, :, 1:, :] = pos[:, :, 1:, :] - pos[:, :, :-1, :]
        dt_diff = (times[:, :, 1:] - times[:, :, :-1]).clamp(min=1e-4)
        step_mask = mask[:, :, 1:] & mask[:, :, :-1]
        dt[:, :, 1:] = torch.where(step_mask, dt_diff, dt[:, :, 1:])
        dr[:, :, 1:, :] = torch.where(step_mask.unsqueeze(-1), dr[:, :, 1:, :], torch.zeros_like(dr[:, :, 1:, :]))
        step_valid[:, :, 1:] = step_mask

    step_len = torch.sqrt((dr * dr).sum(dim=-1) + 1e-12)
    step_len = torch.where(step_valid, step_len, torch.zeros_like(step_len))

    vel = torch.where(step_valid.unsqueeze(-1), dr / dt.unsqueeze(-1), torch.zeros_like(dr))
    speed = torch.where(step_valid, step_len / dt, torch.zeros_like(step_len))

    # Tangential acceleration
    accel = torch.zeros((B, N, T), device=device, dtype=dtype)
    if T > 2:
        both_valid = step_valid[:, :, 1:] & step_valid[:, :, :-1]
        accel[:, :, 1:] = torch.where(
            both_valid,
            (speed[:, :, 1:] - speed[:, :, :-1]) / dt[:, :, 1:],
            torch.zeros_like(accel[:, :, 1:]),
        )

    # Unit heading vectors gated above sub-pixel centroid localization noise floor (~0.12..0.30 um/step)
    # Prevents stationary/stalled sub-pixel camera jitter from producing artificial angular rates
    # while preserving slow thermal/cargo-loaded active turning (~3-10 um/s).
    bv_t: torch.Tensor | None = None
    bw_t: torch.Tensor | None = None
    if beta_v is not None:
        bv_t = (
            beta_v.to(device=device, dtype=dtype)
            if isinstance(beta_v, torch.Tensor)
            else torch.tensor(float(beta_v), device=device, dtype=dtype)
        ).clamp(min=0.10, max=4.0).view(-1, 1, 1)
    if beta_omega is not None:
        bw_t = (
            beta_omega.to(device=device, dtype=dtype)
            if isinstance(beta_omega, torch.Tensor)
            else torch.tensor(float(beta_omega), device=device, dtype=dtype)
        ).clamp(min=0.10, max=4.0).view(-1, 1, 1)

    floor_scale = torch.minimum(bv_t, torch.ones_like(bv_t)) if bv_t is not None else 1.0
    noise_floor_um = 0.25 * floor_scale
    full_move_um = 0.56 * floor_scale
    moving = step_valid & (step_len > noise_floor_um)
    cos_h = torch.where(moving, dr[..., 0] / step_len.clamp(min=eps), torch.zeros_like(step_len))
    sin_h = torch.where(moving, dr[..., 1] / step_len.clamp(min=eps), torch.zeros_like(step_len))

    dcos = torch.zeros((B, N, T), device=device, dtype=dtype)
    dsin = torch.zeros((B, N, T), device=device, dtype=dtype)
    dtheta = torch.zeros((B, N, T), device=device, dtype=dtype)
    omega = torch.zeros((B, N, T), device=device, dtype=dtype)

    if T > 1:
        turn_valid = moving[:, :, 1:] & moving[:, :, :-1]
        min_pair_step = torch.minimum(step_len[:, :, 1:], step_len[:, :, :-1])
        turn_gate = ((min_pair_step - noise_floor_um) / (full_move_um - noise_floor_um + 1e-8)).clamp(0.0, 1.0)
        c_cur, s_cur = cos_h[:, :, 1:], sin_h[:, :, 1:]
        c_prv, s_prv = cos_h[:, :, :-1], sin_h[:, :, :-1]
        dcos[:, :, 1:] = torch.where(turn_valid, (c_cur - c_prv) * turn_gate, torch.zeros_like(c_cur))
        dsin[:, :, 1:] = torch.where(turn_valid, (s_cur - s_prv) * turn_gate, torch.zeros_like(s_cur))

        cross = s_cur * c_prv - c_cur * s_prv
        dot = c_cur * c_prv + s_cur * s_prv
        ang = torch.atan2(cross, dot) * turn_gate
        dtheta[:, :, 1:] = torch.where(turn_valid, ang, torch.zeros_like(ang))
        omega[:, :, 1:] = torch.where(turn_valid, ang / dt[:, :, 1:], torch.zeros_like(ang))

    # Multi-lag directional persistence cos(theta_t - theta_{t-k}) for k in {1, 2, 4, 8}
    pers_lags = []
    for k in (1, 2, 4, 8):
        p_k = torch.zeros((B, N, T), device=device, dtype=dtype)
        if T > k:
            lag_valid = moving[:, :, k:] & moving[:, :, :-k]
            dot_k = cos_h[:, :, k:] * cos_h[:, :, :-k] + sin_h[:, :, k:] * sin_h[:, :, :-k]
            if bw_t is not None:
                ang_k = (torch.acos(dot_k.clamp(-1.0 + 1e-7, 1.0 - 1e-7)) / bw_t).clamp(0.0, math.pi)
                dot_k = torch.cos(ang_k)
            p_k[:, :, k:] = torch.where(lag_valid, dot_k.clamp(-1.0, 1.0), torch.zeros_like(dot_k))
        pers_lags.append(p_k)

    # Causal 1 s (20-frame) straightness / tortuosity ratio (translation-invariant via cumulative dr)
    win = max(1, int(round(1.0 / canonical_dt)))  # 20 frames
    BN = B * N
    dr_flat = dr.reshape(BN, T, 2).permute(0, 2, 1)  # [BN, 2, T]
    len_flat = step_len.reshape(BN, 1, T)  # [BN, 1, T]
    kernel_dr = torch.ones((2, 1, win), device=device, dtype=dtype)
    kernel_len = torch.ones((1, 1, win), device=device, dtype=dtype)
    dr_pad = F.pad(dr_flat, (win - 1, 0))
    len_pad = F.pad(len_flat, (win - 1, 0))
    net_dr = F.conv1d(dr_pad, kernel_dr, groups=2).permute(0, 2, 1).reshape(B, N, T, 2)
    path_len = F.conv1d(len_pad, kernel_len).reshape(B, N, T)
    net_disp = torch.sqrt((net_dr * net_dr).sum(dim=-1) + 1e-12)
    has_path = step_valid & (path_len > 1e-3)
    straightness = torch.where(
        has_path,
        (net_disp / path_len.clamp(min=eps)).clamp(0.0, 1.0),
        torch.zeros_like(path_len),
    )

    log_dt = torch.where(
        step_valid,
        torch.log(dt.clamp(min=1e-4) / canonical_dt),
        torch.zeros_like(dt),
    )

    eff_speed = speed / bv_t if bv_t is not None else speed
    eff_accel = accel / bv_t if bv_t is not None else accel
    eff_dtheta = (dtheta / bw_t).clamp(-math.pi, math.pi) if bw_t is not None else dtheta
    eff_omega = omega / bw_t if bw_t is not None else omega

    motion_feats = torch.stack(
        [
            eff_speed / speed_scale,
            eff_accel / accel_scale,
            dcos,
            dsin,
            eff_dtheta / math.pi,
            eff_omega / omega_scale,
            pers_lags[0],
            pers_lags[1],
            pers_lags[2],
            pers_lags[3],
            straightness,
            log_dt,
        ],
        dim=-1,
    )  # [B, N, T, 12]

    # 4 Boundary dims (strictly 0 when geometry is None and boundary_dist is None)
    has_explicit_boundary = obs.boundary_dist is not None and obs.wall_normal is not None
    has_geom = obs.geometry is not None and obs.geometry.geom_type != "none"

    if has_explicit_boundary or has_geom:
        if has_explicit_boundary:
            d_wall = obs.boundary_dist.to(device=device, dtype=dtype)[..., 0]
            n_wall = obs.wall_normal.to(device=device, dtype=dtype)
        else:
            d_wall_t, n_wall_t = compute_2d_boundary_features(pos, obs.geometry)
            d_wall = d_wall_t[..., 0]
            n_wall = n_wall_t

        prox = torch.exp(-d_wall.clamp(min=0.0) / wall_decay_um)
        v_norm_wall = (vel[..., 0] * n_wall[..., 0] + vel[..., 1] * n_wall[..., 1]) / speed_scale
        v_tang_wall = torch.abs(vel[..., 0] * n_wall[..., 1] - vel[..., 1] * n_wall[..., 0]) / speed_scale
        has_geom_bit = torch.ones((B, N, T), device=device, dtype=dtype)
        boundary_feats = torch.stack([prox, v_norm_wall, v_tang_wall, has_geom_bit], dim=-1)
    else:
        boundary_feats = torch.zeros((B, N, T, 4), device=device, dtype=dtype)

    x_kin = torch.cat([motion_feats, boundary_feats], dim=-1)  # [B, N, T, 16]
    x_kin = torch.where(mask.unsqueeze(-1), x_kin, torch.zeros_like(x_kin))
    return x_kin.to(out_dtype)


extract_kinematic_features = compute_kinematic_features
