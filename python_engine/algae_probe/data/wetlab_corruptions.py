"""Deterministic, zero-leakage wet-lab microscopy artifact and Stokes cargo-drag operators.

Implements three pure-PyTorch evaluation/perturbation operators on `TopDownObservationBatch`:
  1. `inject_short_fragmented_tracklets`: high-throughput TrackMate asynchronous short-tracklet
     fragmentation strictly within context frames `[:obs_steps]`.
  2. `inject_z_defocus_dropout`: 2-state Markov 3D focal-plane Z-defocus blinking modulated by
     optional evaluation-time chamber height `height_um` vs. microscope `depth_of_field_um`.
  3. `apply_anisotropic_cargo_drag`: low-Reynolds-number anisotropic Stokes cargo-loading operator
     scaling propulsion speed by `beta_v` and heading turn increments by `beta_omega` while
     preserving true physical `Geometry2D` chamber dimensions via `query_sdf_and_normal`.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from algae_probe.contracts import (
    Geometry2D,
    TopDownObservationBatch,
    compute_2d_boundary_features,
    query_sdf_and_normal,
)

__all__ = [
    "inject_short_fragmented_tracklets",
    "inject_z_defocus_dropout",
    "apply_anisotropic_cargo_drag",
]


def _rng_device(obs: TopDownObservationBatch, generator: Optional[torch.Generator]) -> torch.device:
    """Resolve the device compatible with `generator` (avoids CPU-generator vs CUDA-tensor mismatch)."""
    if generator is not None:
        return generator.device
    return obs.positions.device


def inject_short_fragmented_tracklets(
    obs: TopDownObservationBatch,
    obs_steps: int = 100,
    min_len_frames: int = 10,
    max_len_frames: int = 30,
    generator: Optional[torch.Generator] = None,
) -> Tuple[TopDownObservationBatch, Dict[str, float]]:
    """Simulate high-throughput wet-lab TrackMate track fragmentation strictly within `[:obs_steps]`.

    For each valid trajectory (`obs.traj_mask[b, n] == True`), samples an asynchronous tracklet
    length `L_n in [min_len_frames, max_len_frames]` (`0.5 s - 1.5 s` at `20 Hz`) and start offset
    `t0_n in [0, max(0, t_ctx - L_n)]` overlapping valid frames, masking out frames outside
    `[t0_n, t0_n + L_n)` within `[:t_ctx]` while preserving `[obs_steps:]` untouched and
    guaranteeing at least `min(4, n_orig_valid)` valid frames per valid trajectory.

    Args:
        obs: Input `TopDownObservationBatch` satisfying zero-leakage contract.
        obs_steps: Number of context frames `[:obs_steps]` subject to fragmentation.
        min_len_frames: Minimum sampled tracklet length in frames (`>= 4` recommended).
        max_len_frames: Maximum sampled tracklet length in frames (`>= min_len_frames`).
        generator: Optional `torch.Generator` for deterministic reproducibility.

    Returns:
        `(obs_frag, stats_dict)` where `stats_dict` reports `mean_valid_frames`,
        `active_frame_fraction`, `min_valid_frames`, and `max_valid_frames` on `[:t_ctx]`.
    """
    obs.validate()
    if int(obs_steps) < 1:
        raise ValueError(f"obs_steps must be >= 1, got {obs_steps}.")
    if int(min_len_frames) < 1 or int(max_len_frames) < int(min_len_frames):
        raise ValueError(
            f"Expected 1 <= min_len_frames <= max_len_frames, got ({min_len_frames}, {max_len_frames})."
        )

    B, N, T, _ = obs.positions.shape
    t_ctx = min(int(obs_steps), T)
    gen_dev = _rng_device(obs, generator)
    mask_dev = obs.mask.device

    new_mask = obs.mask.clone()

    if t_ctx > 0 and B > 0 and N > 0:
        orig_ctx = obs.mask[:, :, :t_ctx]
        n_orig = orig_ctx.sum(dim=-1)  # [B, N]
        min_req = n_orig.clamp(max=4)
        lo_len = torch.maximum(min_req, torch.full_like(n_orig, int(min_len_frames))).clamp(max=t_ctx)
        hi_len = torch.maximum(lo_len, torch.full_like(n_orig, int(max_len_frames))).clamp(max=t_ctx)

        u_len = torch.rand((B, N), dtype=torch.float64, generator=generator, device=gen_dev).to(mask_dev)
        u_t0 = torch.rand((B, N), dtype=torch.float64, generator=generator, device=gen_dev).to(mask_dev)

        span_len = (hi_len - lo_len + 1).clamp(min=1).to(torch.float64)
        L_bn = (lo_len + torch.floor(u_len * span_len).long()).clamp(min=1)
        L_bn = torch.minimum(L_bn, hi_len)

        t_idx = torch.arange(t_ctx, device=mask_dev).view(1, 1, t_ctx)
        first_v = torch.where(orig_ctx, t_idx, torch.full_like(t_idx, t_ctx)).min(dim=-1).values
        first_v = first_v.clamp(min=0, max=max(0, t_ctx - 1))
        last_v = torch.where(orig_ctx, t_idx, torch.zeros_like(t_idx)).max(dim=-1).values

        max_win_start = (t_ctx - L_bn).clamp(min=0)
        lo_t0 = torch.minimum(first_v, max_win_start)
        hi_t0 = torch.minimum(torch.maximum(lo_t0, last_v - L_bn + 1), max_win_start)

        span_t0 = (hi_t0 - lo_t0 + 1).clamp(min=1).to(torch.float64)
        t0_bn = torch.minimum(lo_t0 + torch.floor(u_t0 * span_t0).long(), hi_t0)

        win_mask = (t_idx >= t0_bn.unsqueeze(-1)) & (t_idx < (t0_bn + L_bn).unsqueeze(-1))
        cand_ctx = torch.where(obs.traj_mask.unsqueeze(-1) & (n_orig > 0).unsqueeze(-1), orig_ctx & win_mask, orig_ctx)

        # Rare sparse-gap fallback: ensure every valid trajectory with n_orig > 0 retains >= min(4, n_orig) frames
        need_fix = obs.traj_mask & (n_orig > 0) & (cand_ctx.sum(dim=-1) < min_req)
        if bool(need_fix.any().item()):
            fix_coords = torch.nonzero(need_fix, as_tuple=False).cpu().tolist()
            u_fb = torch.rand((len(fix_coords),), dtype=torch.float64, generator=generator, device=gen_dev).cpu().tolist()
            orig_cpu = orig_ctx.cpu()
            L_cpu = L_bn.cpu()
            for (b, n), u_val in zip(fix_coords, u_fb):
                orig_valid = orig_cpu[b, n]
                no_bn = int(orig_valid.sum().item())
                mr_bn = min(4, no_bn)
                L_n = int(L_cpu[b, n].item())
                max_t0 = max(0, t_ctx - L_n)
                csum = torch.zeros(t_ctx + 1, dtype=torch.long)
                csum[1:] = torch.cumsum(orig_valid.to(torch.long), dim=0)
                starts = torch.arange(0, max_t0 + 1)
                overlaps = csum[starts + L_n] - csum[starts]
                cand_full = torch.nonzero(overlaps >= min(L_n, no_bn), as_tuple=False).squeeze(-1)
                cand_min = torch.nonzero(overlaps >= mr_bn, as_tuple=False).squeeze(-1)
                win_1d = torch.zeros(t_ctx, dtype=torch.bool, device=mask_dev)
                if cand_full.numel() > 0:
                    pick = min(int(u_val * cand_full.numel()), cand_full.numel() - 1)
                    t0_n = int(cand_full[pick].item())
                    win_1d[t0_n : t0_n + L_n] = True
                elif cand_min.numel() > 0:
                    pick = min(int(u_val * cand_min.numel()), cand_min.numel() - 1)
                    t0_n = int(cand_min[pick].item())
                    win_1d[t0_n : t0_n + L_n] = True
                else:
                    v_idx = torch.nonzero(orig_valid, as_tuple=False).squeeze(-1).to(mask_dev)
                    keep_k = min(max(mr_bn, 1), int(v_idx.numel()), L_n)
                    max_s = max(0, int(v_idx.numel()) - keep_k)
                    s_idx = min(int(u_val * (max_s + 1)), max_s)
                    win_1d[v_idx[s_idx : s_idx + keep_k]] = True
                cand_ctx[b, n] = orig_ctx[b, n] & win_1d

        new_mask[:, :, :t_ctx] = cand_ctx

    obs_frag = TopDownObservationBatch(
        positions=obs.positions,
        times=obs.times,
        mask=new_mask,
        traj_mask=obs.traj_mask,
        boundary_dist=obs.boundary_dist,
        wall_normal=obs.wall_normal,
        geometry=obs.geometry,
    )
    obs_frag.validate()

    n_valid_trajs = int(obs_frag.traj_mask.sum().item())
    if n_valid_trajs > 0 and t_ctx > 0:
        valid_counts = obs_frag.mask[:, :, :t_ctx][obs_frag.traj_mask].float().sum(dim=-1)
        mean_valid = float(valid_counts.mean().item())
        min_valid = float(valid_counts.min().item())
        max_valid = float(valid_counts.max().item())
        active_frac = float(valid_counts.sum().item() / float(n_valid_trajs * t_ctx))
    else:
        mean_valid = 0.0
        min_valid = 0.0
        max_valid = 0.0
        active_frac = 0.0

    stats: Dict[str, float] = {
        "mean_valid_frames": mean_valid,
        "active_frame_fraction": active_frac,
        "min_valid_frames": min_valid,
        "max_valid_frames": max_valid,
    }
    return obs_frag, stats


def inject_z_defocus_dropout(
    obs: TopDownObservationBatch,
    obs_steps: int = 100,
    dropout_frac: float = 0.35,
    mean_gap_frames: int = 8,
    height_um: Optional[torch.Tensor] = None,
    depth_of_field_um: float = 14.0,
    generator: Optional[torch.Generator] = None,
) -> Tuple[TopDownObservationBatch, Dict[str, float]]:
    """Simulate 3D focal-plane Z-axis entry/exit blinking (`mask == False`) strictly on `[:obs_steps]`.

    Evolves a per-cell 2-state discrete-time Markov chain (`in_focus <-> out_of_focus`) initialized
    at its stationary distribution with stationary `out_of_focus` probability `eff_drop_b`:
      - If `height_um` (`[B]` evaluation-time chamber height tensor; NEVER attached to `obs`) is
        supplied:
        `eff_drop_b = dropout_frac * clamp((H_b - depth_of_field_um) / max(H_b, depth_of_field_um), 0, 1)`
        with `H_b = inf` or `NaN` treated as unbounded (`eff_drop_b = dropout_frac`).
      - If `height_um is None`: uniform `eff_drop_b = dropout_frac`.

    Guarantees every valid trajectory retains at least `min(4, n_orig_valid)` valid frames in
    `[:obs_steps]` and preserves `[obs_steps:]` completely untouched.
    """
    obs.validate()
    if int(obs_steps) < 1:
        raise ValueError(f"obs_steps must be >= 1, got {obs_steps}.")
    if not (0.0 <= float(dropout_frac) < 1.0):
        raise ValueError(f"dropout_frac must be in [0.0, 1.0), got {dropout_frac}.")
    if int(mean_gap_frames) < 1:
        raise ValueError(f"mean_gap_frames must be >= 1, got {mean_gap_frames}.")
    if float(depth_of_field_um) <= 0.0:
        raise ValueError(f"depth_of_field_um must be > 0, got {depth_of_field_um}.")

    B, N, T, _ = obs.positions.shape
    t_ctx = min(int(obs_steps), T)
    gen_dev = _rng_device(obs, generator)
    mask_dev = obs.mask.device

    if height_um is None:
        eff_drop = torch.full((B,), float(dropout_frac), dtype=torch.float64, device=gen_dev)
    else:
        h = torch.as_tensor(height_um, dtype=torch.float64, device=gen_dev)
        if h.ndim == 0:
            h = h.expand(B)
        elif h.ndim == 2 and h.shape == (B, 1):
            h = h.squeeze(-1)
        elif h.shape == (1,) and B > 1:
            h = h.expand(B)
        if h.shape != (B,):
            raise ValueError(f"Expected height_um shape ({B},), got {tuple(height_um.shape)}.")

        dof = float(depth_of_field_um)
        is_unbounded = ~torch.isfinite(h)
        safe_h = torch.where(is_unbounded, torch.full_like(h, dof * 2.0), h)
        denom = torch.maximum(safe_h, torch.full_like(safe_h, dof)).clamp(min=1e-6)
        mod = ((safe_h - dof) / denom).clamp(0.0, 1.0)
        mod = torch.where(is_unbounded, torch.ones_like(mod), mod)
        eff_drop = float(dropout_frac) * mod

    new_mask = obs.mask.clone()

    if t_ctx > 0 and B > 0 and N > 0:
        p_out = eff_drop.view(B, 1).expand(B, N)  # [B, N] stationary out-of-focus probability
        safe_p_in = (1.0 - p_out).clamp(min=1e-8)

        # Detailed balance: (1 - p_out) * p_1to0 = p_out * p_0to1, with mean gap 1 / p_0to1 = mean_gap_frames
        p_0to1_raw = torch.full_like(p_out, 1.0 / float(mean_gap_frames))
        p_1to0_raw = (p_out / safe_p_in) * p_0to1_raw
        p_1to0 = p_1to0_raw.clamp(0.0, 1.0)
        p_0to1 = torch.where(
            p_1to0_raw > 1.0,
            (safe_p_in / p_out.clamp(min=1e-8)).clamp(0.0, 1.0),
            p_0to1_raw,
        )
        zero_drop = p_out <= 0.0
        p_1to0 = torch.where(zero_drop, torch.zeros_like(p_1to0), p_1to0)
        p_0to1 = torch.where(zero_drop, torch.ones_like(p_0to1), p_0to1)

        # Stationary initial state at t = 0
        u0 = torch.rand((B, N), dtype=torch.float64, generator=generator, device=gen_dev)
        cur_in_focus = u0 >= p_out
        states = [cur_in_focus]

        if t_ctx > 1:
            u_step = torch.rand(
                (B, N, t_ctx - 1),
                dtype=torch.float64,
                generator=generator,
                device=gen_dev,
            )
            for t in range(t_ctx - 1):
                u_t = u_step[:, :, t]
                stay_in = u_t >= p_1to0
                reenter = u_t < p_0to1
                cur_in_focus = torch.where(cur_in_focus, stay_in, reenter)
                states.append(cur_in_focus)

        focus_mask = torch.stack(states, dim=-1).to(mask_dev)  # [B, N, t_ctx]
        orig_ctx = obs.mask[:, :, :t_ctx]
        cand_ctx = torch.where(obs.traj_mask.unsqueeze(-1), orig_ctx & focus_mask, orig_ctx)

        # Enforce >= min(4, n_orig) valid frames per valid trajectory (vectorized fast-path)
        n_orig = orig_ctx.sum(dim=-1)
        min_req = n_orig.clamp(max=4)
        active_drop_b = (eff_drop.to(mask_dev) > 0.0).view(B, 1)
        need_fix = obs.traj_mask & active_drop_b & (n_orig > 0) & (cand_ctx.sum(dim=-1) < min_req)
        if bool(need_fix.any().item()):
            fix_coords = torch.nonzero(need_fix, as_tuple=False).cpu().tolist()
            u_fb = torch.rand((len(fix_coords),), dtype=torch.float64, generator=generator, device=gen_dev).cpu().tolist()
            orig_cpu = orig_ctx.cpu()
            for (b, n), u_val in zip(fix_coords, u_fb):
                v_idx = torch.nonzero(orig_cpu[b, n], as_tuple=False).squeeze(-1).to(mask_dev)
                no_bn = int(v_idx.numel())
                mr_bn = min(4, no_bn)
                max_s = max(0, no_bn - mr_bn)
                s_idx = min(int(u_val * (max_s + 1)), max_s)
                cand_ctx[b, n, v_idx[s_idx : s_idx + mr_bn]] = True

        new_mask[:, :, :t_ctx] = cand_ctx

    obs_out = TopDownObservationBatch(
        positions=obs.positions,
        times=obs.times,
        mask=new_mask,
        traj_mask=obs.traj_mask,
        boundary_dist=obs.boundary_dist,
        wall_normal=obs.wall_normal,
        geometry=obs.geometry,
    )
    obs_out.validate()

    n_valid_trajs = int(obs_out.traj_mask.sum().item())
    if n_valid_trajs > 0 and t_ctx > 0:
        orig_valid_trajs = obs.mask[:, :, :t_ctx][obs.traj_mask]
        out_valid_trajs = obs_out.mask[:, :, :t_ctx][obs_out.traj_mask]
        valid_counts = out_valid_trajs.float().sum(dim=-1)
        orig_total = float(orig_valid_trajs.float().sum().item())
        out_total = float(valid_counts.sum().item())

        dropped = orig_valid_trajs & (~out_valid_trajs)
        gap_starts = torch.zeros_like(dropped)
        gap_starts[:, 0] = dropped[:, 0]
        if t_ctx > 1:
            gap_starts[:, 1:] = dropped[:, 1:] & (~dropped[:, :-1])
        mean_gaps = float(gap_starts.float().sum(dim=-1).mean().item())

        mean_valid = float(valid_counts.mean().item())
        active_frac = float(out_total / float(n_valid_trajs * t_ctx))
        obs_drop_frac = float((orig_total - out_total) / max(orig_total, 1.0))
    else:
        mean_valid = 0.0
        active_frac = 0.0
        obs_drop_frac = 0.0
        mean_gaps = 0.0

    stats: Dict[str, float] = {
        "mean_valid_frames": mean_valid,
        "active_frame_fraction": active_frac,
        "observed_dropout_fraction": obs_drop_frac,
        "mean_gap_count": mean_gaps,
        "mean_target_eff_drop": float(eff_drop.mean().item()) if B > 0 else 0.0,
    }
    return obs_out, stats


def _infer_blind_excursion_geometry(
    pos_safe: torch.Tensor,
    eff_mask: torch.Tensor,
    traj_mask: torch.Tensor,
) -> Optional[Geometry2D]:
    """Detect closed multi-cell recirculating chamber envelopes when `obs.geometry` is None.

    Activates strictly when >=3 trajectories in an episode repeatedly recirculate across a shared
    compact closed arena (`med_loop > 1.65`, `med_fill > 0.68`, shared center, and both interior
    chords and perimeter contacts), preventing `beta_omega < beta_v` unwinding from artificially
    inflating blind-geometry confined chamber episodes while remaining 0% active on free-swimming,
    uniflagellar-circle, and open-slide recordings. Never attached to the returned observation batch.
    """
    B, N, _, _ = pos_safe.shape
    device = pos_safe.device
    center_axes_list = []
    any_detected = False

    for b in range(B):
        eff_b = eff_mask[b]  # [N, t_end]
        tmask_b = traj_mask[b]  # [N]
        if int(tmask_b.sum().item()) < 3:
            center_axes_list.append([0.0, 0.0, 1e5, 1e5])
            continue

        pts = pos_safe[b][eff_b]
        if pts.shape[0] < 30:
            center_axes_list.append([0.0, 0.0, 1e5, 1e5])
            continue

        x_min = float(pts[:, 0].min().item())
        x_max = float(pts[:, 0].max().item())
        y_min = float(pts[:, 1].min().item())
        y_max = float(pts[:, 1].max().item())
        cx = 0.5 * (x_min + x_max)
        cy = 0.5 * (y_min + y_max)
        rx = 0.5 * (x_max - x_min)
        ry = 0.5 * (y_max - y_min)
        rmax = max(rx, ry)
        rmin = min(rx, ry)

        if rmin < 12.0 or rmax > 260.0 or (rmax / max(rmin, 1e-6)) > 2.5:
            center_axes_list.append([cx, cy, 1e5, 1e5])
            continue

        fill_ratios = []
        loop_ratios = []
        center_offsets = []
        touches_wall = 0
        visits_interior = 0

        for n in range(N):
            if not bool(tmask_b[n].item()):
                continue
            m_n = eff_b[n]
            if int(m_n.sum().item()) < 10:
                continue
            pn = pos_safe[b, n][m_n]
            x0_n = float(pn[:, 0].min().item())
            x1_n = float(pn[:, 0].max().item())
            y0_n = float(pn[:, 1].min().item())
            y1_n = float(pn[:, 1].max().item())
            rx_n = 0.5 * (x1_n - x0_n)
            ry_n = 0.5 * (y1_n - y0_n)
            cx_n = 0.5 * (x0_n + x1_n)
            cy_n = 0.5 * (y0_n + y1_n)
            tspan = max(rx_n, ry_n)
            plen = float(torch.linalg.vector_norm(pn[1:] - pn[:-1], dim=-1).sum().item())

            fill_ratios.append(tspan / max(rmax, 1e-6))
            loop_ratios.append(plen / max(2.0 * tspan, 1e-6))
            center_offsets.append(math.hypot(cx_n - cx, cy_n - cy) / max(rmax, 1e-6))

            rho_n = torch.sqrt(
                ((pn[:, 0] - cx) / max(rx, 1e-6)) ** 2 + ((pn[:, 1] - cy) / max(ry, 1e-6)) ** 2
            )
            if float(rho_n.max().item()) > 0.88:
                touches_wall += 1
            if float(rho_n.min().item()) < 0.72:
                visits_interior += 1

        k_valid = len(fill_ratios)
        if k_valid < 3:
            center_axes_list.append([cx, cy, 1e5, 1e5])
            continue

        fill_sorted = sorted(fill_ratios)
        loop_sorted = sorted(loop_ratios)
        coff_sorted = sorted(center_offsets)
        mid = k_valid // 2
        med_fill = fill_sorted[mid]
        max_fill = fill_sorted[-1]
        med_loop = loop_sorted[mid]
        med_coff = coff_sorted[mid]

        is_closed_arena = (
            med_fill > 0.68
            and max_fill > 0.85
            and med_loop > 1.65
            and med_coff < 0.35
            and (touches_wall / float(k_valid)) >= 0.60
            and (visits_interior / float(k_valid)) >= 0.50
        )
        if is_closed_arena:
            any_detected = True
            center_axes_list.append([cx, cy, rx * 1.03, ry * 1.03])
        else:
            center_axes_list.append([cx, cy, 1e5, 1e5])

    if not any_detected:
        return None
    return Geometry2D(
        geom_type="elliptical_chamber",
        center_axes=torch.tensor(center_axes_list, dtype=torch.float32, device=device),
    )


def apply_anisotropic_cargo_drag(
    obs: TopDownObservationBatch,
    beta_v: float = 0.55,
    beta_omega: float = 0.35,
    obs_steps: Optional[int] = None,
    chiral_bias_rad_s: float = 0.0,
    wall_dwell_prob: float = 0.0,
) -> TopDownObservationBatch:
    """Apply physically faithful low-Reynolds-number anisotropic + chiral Stokes cargo drag.

    Reconstructs each valid trajectory incrementally from its true initial anchor `r_0` inside
    the FOV/chamber by scaling local propulsion step lengths by `beta_v` (`0 < beta_v <= 2.0`),
    scaling local intrinsic heading turn increments `dtheta_t` by `beta_omega` (`0 < beta_omega <= 2.0`),
    adding optional asymmetric nanoparticle conjugation chiral torque `chiral_bias_rad_s * dt_step`,
    and applying optional near-wall tangential dwell retention `wall_dwell_prob in [0, 0.95)`.
    """
    obs.validate()
    bv = float(beta_v)
    bw = float(beta_omega)
    om_chiral = float(chiral_bias_rad_s)
    p_dwell = float(wall_dwell_prob)
    if not (0.0 < bv <= 2.0):
        raise ValueError(f"beta_v must satisfy 0 < beta_v <= 2.0, got {beta_v}.")
    if not (0.0 < bw <= 2.0):
        raise ValueError(f"beta_omega must satisfy 0 < beta_omega <= 2.0, got {beta_omega}.")
    if not (0.0 <= p_dwell < 0.98):
        raise ValueError(f"wall_dwell_prob must satisfy 0 <= wall_dwell_prob < 0.98, got {wall_dwell_prob}.")
    if obs_steps is not None and int(obs_steps) < 1:
        raise ValueError(f"obs_steps must be >= 1 when specified, got {obs_steps}.")

    B, N, T, _ = obs.positions.shape
    t_end = T if obs_steps is None else min(int(obs_steps), T)
    if t_end <= 1 or B == 0 or N == 0:
        return obs

    device = obs.positions.device
    orig_dtype = obs.positions.dtype
    work_dtype = torch.float64

    geom = obs.geometry
    has_explicit_geom = geom is not None and geom.geom_type != "none"

    eff_mask = obs.mask[:, :, :t_end] & obs.traj_mask.unsqueeze(-1)  # [B, N, t_end]
    pos_orig_raw = obs.positions[:, :, :t_end, :].to(work_dtype)
    # Sanitize masked frames to finite zeros for intermediate vector math while preserving pos_out copy
    pos_safe = torch.where(eff_mask.unsqueeze(-1), pos_orig_raw, torch.zeros_like(pos_orig_raw))

    if not has_explicit_geom and not (
        abs(bv - 1.0) < 1e-12 and abs(bw - 1.0) < 1e-12 and abs(om_chiral) < 1e-12 and p_dwell < 1e-12
    ):
        geom = _infer_blind_excursion_geometry(pos_safe, eff_mask, obs.traj_mask)
    has_geom = geom is not None and geom.geom_type != "none"
    pos_out = obs.positions.clone()
    pos_out_ctx = pos_orig_raw.clone()
    times_ctx = obs.times[:, :, :t_end].to(work_dtype)
    t_orig_last = torch.zeros((B, N), dtype=work_dtype, device=device)

    has_anchor = torch.zeros((B, N), dtype=torch.bool, device=device)
    has_heading = torch.zeros((B, N), dtype=torch.bool, device=device)
    r_orig_last = torch.zeros((B, N, 2), dtype=work_dtype, device=device)
    r_new_last = torch.zeros((B, N, 2), dtype=work_dtype, device=device)
    theta_orig_last = torch.zeros((B, N), dtype=work_dtype, device=device)
    theta_new_last = torch.zeros((B, N), dtype=work_dtype, device=device)
    u_orig_last = torch.zeros((B, N, 2), dtype=work_dtype, device=device)

    move_eps = 1e-8
    wall_eps = 1e-3

    for t in range(t_end):
        valid_t = eff_mask[:, :, t]
        if not bool(valid_t.any().item()):
            continue

        pos_t = pos_safe[:, :, t, :]  # [B, N, 2]
        is_first = valid_t & (~has_anchor)
        is_step = valid_t & has_anchor

        if bool(is_first.any().item()):
            r_anchor = pos_t
            if has_geom:
                sd0, n0 = query_sdf_and_normal(r_anchor, geom)
                # Project only if input anchor is strictly outside domain (sd0 < 0)
                r_anchor = r_anchor + F.relu(-sd0) * n0
            pos_out_ctx[:, :, t, :] = torch.where(is_first.unsqueeze(-1), r_anchor, pos_out_ctx[:, :, t, :])
            r_orig_last = torch.where(is_first.unsqueeze(-1), pos_t, r_orig_last)
            r_new_last = torch.where(is_first.unsqueeze(-1), r_anchor, r_new_last)
            t_orig_last = torch.where(is_first, times_ctx[:, :, t], t_orig_last)
            has_anchor = has_anchor | is_first

        if not bool(is_step.any().item()):
            continue

        dt_step = (times_ctx[:, :, t] - t_orig_last).clamp(min=1e-4, max=1.0)

        dr_orig = pos_t - r_orig_last  # [B, N, 2]
        ds_orig = torch.linalg.vector_norm(dr_orig, dim=-1)  # [B, N]
        is_moving = is_step & (ds_orig > move_eps)

        theta_orig = torch.atan2(dr_orig[..., 1], dr_orig[..., 0])
        u_orig = dr_orig / ds_orig.clamp(min=1e-12).unsqueeze(-1)

        dtheta_raw = torch.atan2(
            torch.sin(theta_orig - theta_orig_last),
            torch.cos(theta_orig - theta_orig_last),
        )

        if has_geom:
            sd_wt_prev, n_wt_prev = query_sdf_and_normal(r_orig_last, geom)
            r_wt_unturned = r_orig_last + ds_orig.unsqueeze(-1) * u_orig_last
            sd_wt_unturned, n_wt_unturned = query_sdf_and_normal(r_wt_unturned, geom)
            sd_cargo_cur, _ = query_sdf_and_normal(r_new_last, geom)

            n_ref = torch.where(
                (sd_wt_unturned < sd_wt_prev),
                n_wt_unturned,
                n_wt_prev,
            )
            normal_jump = ((u_orig - u_orig_last) * n_ref).sum(dim=-1)
            wt_wall_turn = (
                has_heading
                & ((sd_wt_unturned.squeeze(-1) < 1.5) | (sd_wt_prev.squeeze(-1) < 5.5))
                & (normal_jump > 0.15)
            )
            cargo_in_bulk = (sd_cargo_cur.squeeze(-1) > 7.5) & (
                sd_cargo_cur.squeeze(-1) > sd_wt_prev.squeeze(-1) + 2.0
            )
            skip_phantom_bounce = wt_wall_turn & cargo_in_bulk
            dtheta_scaled = torch.where(
                skip_phantom_bounce,
                torch.zeros_like(dtheta_raw),
                bw * dtheta_raw,
            )
        else:
            dtheta_scaled = bw * dtheta_raw

        theta_prop = torch.where(has_heading, theta_new_last + dtheta_scaled + om_chiral * dt_step, theta_orig)
        u_prop = torch.stack([torch.cos(theta_prop), torch.sin(theta_prop)], dim=-1)
        ds_scaled = bv * ds_orig
        if has_geom and p_dwell > 1e-9:
            sd_cur_dw, n_cur_dw = query_sdf_and_normal(r_new_last, geom)
            near_w = sd_cur_dw.squeeze(-1) < 12.0
            # Deterministic tangential gliding & speed damping in near-wall contact zone under cargo dwell
            tang_a = torch.stack([-n_cur_dw[..., 1], n_cur_dw[..., 0]], dim=-1)
            tang_sign = torch.where(((u_prop * tang_a).sum(dim=-1, keepdim=True) >= 0.0), 1.0, -1.0)
            u_tang = tang_sign * tang_a
            u_blend = F.normalize((1.0 - p_dwell) * u_prop + p_dwell * u_tang, p=2.0, dim=-1)
            u_prop = torch.where(near_w.unsqueeze(-1), u_blend, u_prop)
            theta_prop = torch.atan2(u_prop[..., 1], u_prop[..., 0])
            ds_scaled = torch.where(near_w, ds_scaled * (1.0 - 0.55 * p_dwell), ds_scaled)

        if not has_geom:
            disp_new = torch.where(
                is_moving.unsqueeze(-1),
                ds_scaled.unsqueeze(-1) * u_prop,
                bv * dr_orig,
            )
            r_step_final = r_new_last + disp_new
            theta_step_final = theta_prop
        else:
            max_active_ds = float(ds_scaled[is_moving].max().item()) if bool(is_moving.any().item()) else 0.0
            k_sub = max(1, min(8, int(math.ceil(max_active_ds / 4.0))))
            sub_ds = ds_scaled / float(k_sub)

            r_sub = r_new_last
            u_cur = u_prop
            for _ in range(k_sub):
                r_try = r_sub + torch.where(
                    is_moving.unsqueeze(-1),
                    sub_ds.unsqueeze(-1) * u_cur,
                    (bv / float(k_sub)) * dr_orig,
                )
                sd_try, n_try = query_sdf_and_normal(r_try, geom)
                hit_wall = is_moving & (sd_try.squeeze(-1) < 0.0)

                if bool(hit_wall.any().item()):
                    sd_sub, _ = query_sdf_and_normal(r_sub, geom)
                    denom = (sd_sub - sd_try).clamp(min=1e-8)
                    f_hit = (sd_sub.clamp(min=0.0) / denom).clamp(0.0, 1.0)
                    r_hit = r_sub + f_hit * sub_ds.unsqueeze(-1) * u_cur

                    u_n = (u_cur * n_try).sum(dim=-1, keepdim=True)
                    u_refl_raw = u_cur - 2.0 * u_n.clamp(max=0.0) * n_try
                    u_refl_norm = torch.linalg.vector_norm(u_refl_raw, dim=-1, keepdim=True)
                    u_refl = torch.where(u_refl_norm > 1e-8, u_refl_raw / u_refl_norm.clamp(min=1e-12), n_try)

                    r_after = r_hit + (1.0 - f_hit) * sub_ds.unsqueeze(-1) * u_refl
                    sd_after, n_after = query_sdf_and_normal(r_after, geom)
                    r_after = r_after + F.relu(wall_eps - sd_after) * n_after

                    # Second projection pass for tight non-convex polygon/SDF corners
                    sd_after2, n_after2 = query_sdf_and_normal(r_after, geom)
                    r_after = r_after + F.relu(wall_eps - sd_after2) * n_after2

                    r_sub = torch.where(hit_wall.unsqueeze(-1), r_after, r_try)
                    u_cur = torch.where(hit_wall.unsqueeze(-1), u_refl, u_cur)
                else:
                    r_sub = r_try

            r_step_final = r_sub
            theta_step_final = torch.atan2(u_cur[..., 1], u_cur[..., 0])

        pos_out_ctx[:, :, t, :] = torch.where(is_step.unsqueeze(-1), r_step_final, pos_out_ctx[:, :, t, :])
        r_orig_last = torch.where(is_step.unsqueeze(-1), pos_t, r_orig_last)
        r_new_last = torch.where(is_step.unsqueeze(-1), r_step_final, r_new_last)
        t_orig_last = torch.where(is_step, times_ctx[:, :, t], t_orig_last)

        theta_orig_last = torch.where(is_moving, theta_orig, theta_orig_last)
        u_orig_last = torch.where(is_moving.unsqueeze(-1), u_orig, u_orig_last)
        theta_new_last = torch.where(is_moving, theta_step_final, theta_new_last)
        has_heading = has_heading | is_moving

    pos_out[:, :, :t_end, :] = torch.where(
        eff_mask.unsqueeze(-1),
        pos_out_ctx.to(orig_dtype),
        pos_out[:, :, :t_end, :],
    )

    new_bdist = obs.boundary_dist
    new_wnorm = obs.wall_normal
    if has_explicit_geom and (obs.boundary_dist is not None or obs.wall_normal is not None):
        bd_ctx, wn_ctx = compute_2d_boundary_features(pos_out[:, :, :t_end, :], obs.geometry)
        bd_ctx = torch.where(eff_mask.unsqueeze(-1), bd_ctx, torch.zeros_like(bd_ctx))
        wn_ctx = torch.where(eff_mask.unsqueeze(-1), wn_ctx, torch.zeros_like(wn_ctx))
        if obs.boundary_dist is not None:
            new_bdist = obs.boundary_dist.clone()
            new_bdist[:, :, :t_end, :] = bd_ctx.to(obs.boundary_dist.dtype)
        if obs.wall_normal is not None:
            new_wnorm = obs.wall_normal.clone()
            new_wnorm[:, :, :t_end, :] = wn_ctx.to(obs.wall_normal.dtype)

    obs_drag = TopDownObservationBatch(
        positions=pos_out,
        times=obs.times,
        mask=obs.mask,
        traj_mask=obs.traj_mask,
        boundary_dist=new_bdist,
        wall_normal=new_wnorm,
        geometry=obs.geometry,
    )
    obs_drag.validate()
    return obs_drag
