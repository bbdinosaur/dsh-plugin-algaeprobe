"""Module 3: Stochastic Polar-Kinematic Conditional World Model & Pre-Delivery Dreaming."""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from algae_probe.contracts import (
    DEFAULT_CELL_DIAM_UM,
    DEFAULT_ROOM_TEMP_C,
    UNCONFINED_HEIGHT_UM,
    Geometry2D,
    PerceptionOutput,
    PhysicalDesignSpec,
    RolloutOutput,
    _resolve_grid_bounds,
    _sample_grid_field,
    compute_dimensionless_clearance_kappa_h,
    query_flow_and_taxis,
    query_local_height_um,
    query_sdf_and_normal,
)


def _safe_atan2(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Singularity-free atan2 guarding against exact (0, 0) autograd NaNs."""
    norm2 = x * x + y * y
    active = norm2 > 1e-12
    safe_x = torch.where(active, x, torch.ones_like(x))
    safe_y = torch.where(active, y, torch.zeros_like(y))
    return torch.atan2(safe_y, safe_x)


def _repeat_geometry_batch(geometry: Optional[Geometry2D], batch_size: int) -> Optional[Geometry2D]:
    """Repeat or expand Geometry2D tensors from B_src to B_target (e.g., B -> B*K)."""
    if geometry is None or geometry.geom_type == "none":
        return geometry

    def _rep(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if t is None:
            return None
        if t.shape[0] == batch_size:
            return t
        if t.shape[0] == 1:
            return t.expand(batch_size, *t.shape[1:])
        if batch_size % t.shape[0] == 0:
            k = batch_size // t.shape[0]
            return t.unsqueeze(1).expand(t.shape[0], k, *t.shape[1:]).reshape(batch_size, *t.shape[1:])
        raise ValueError(f"Cannot broadcast geometry tensor of batch size {t.shape[0]} to {batch_size}.")

    exits = (
        {k: _rep(v) for k, v in geometry.target_exit_masks.items()}  # type: ignore[misc]
        if geometry.target_exit_masks is not None
        else None
    )
    return Geometry2D(
        geom_type=geometry.geom_type,
        bounds_xy=_rep(geometry.bounds_xy),
        center_axes=_rep(geometry.center_axes),
        polygon_verts=_rep(geometry.polygon_verts),
        polygon_mask=_rep(geometry.polygon_mask),
        sdf_grid=_rep(geometry.sdf_grid),
        sdf_bounds_xy=_rep(geometry.sdf_bounds_xy),
        flow_field_grid=_rep(geometry.flow_field_grid),
        taxis_field_grid=_rep(geometry.taxis_field_grid),
        target_exit_masks=exits,  # type: ignore[arg-type]
        geom_type_ids=_rep(geometry.geom_type_ids),
        height_grid_um=_rep(geometry.height_grid_um),
    )


def _repeat_phys_spec_batch(
    phys_spec: Optional[PhysicalDesignSpec],
    batch_size: int,
) -> Optional[PhysicalDesignSpec]:
    """Repeat or expand PhysicalDesignSpec tensors from B_src to B_target (e.g., B -> B*K)."""
    if phys_spec is None:
        return None

    def _rep(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if t is None:
            return None
        if t.shape[0] == batch_size:
            return t
        if t.shape[0] == 1:
            return t.expand(batch_size, *t.shape[1:])
        if batch_size % t.shape[0] == 0:
            k = batch_size // t.shape[0]
            return t.unsqueeze(1).expand(t.shape[0], k, *t.shape[1:]).reshape(batch_size, *t.shape[1:])
        raise ValueError(f"Cannot broadcast PhysicalDesignSpec tensor of batch size {t.shape[0]} to {batch_size}.")

    return PhysicalDesignSpec(
        height_um=_rep(phys_spec.height_um),
        height_grid_um=_rep(phys_spec.height_grid_um),
        temperature_c=_rep(phys_spec.temperature_c),
        flow_shear_s_inv=_rep(phys_spec.flow_shear_s_inv),
        carrier_flow_speed_um_s=_rep(phys_spec.carrier_flow_speed_um_s),
        blue_photoshock=_rep(phys_spec.blue_photoshock),
        cell_diam_mean_um=(
            _rep(phys_spec.cell_diam_mean_um)
            if isinstance(phys_spec.cell_diam_mean_um, torch.Tensor)
            else float(phys_spec.cell_diam_mean_um)
        ),
        cell_diam_std_um=float(phys_spec.cell_diam_std_um),
        squeeze_steepness_scale=float(phys_spec.squeeze_steepness_scale),
        sedimentation_eta=(
            _rep(phys_spec.sedimentation_eta)
            if isinstance(phys_spec.sedimentation_eta, torch.Tensor)
            else float(phys_spec.sedimentation_eta)
        ),
        eyespot_occlusion_eta=(
            _rep(phys_spec.eyespot_occlusion_eta)
            if isinstance(phys_spec.eyespot_occlusion_eta, torch.Tensor)
            else float(phys_spec.eyespot_occlusion_eta)
        ),
        crowding_density_scale=float(phys_spec.crowding_density_scale),
    )


def evaluate_carrier_flow_field_um_s(
    pos_t: torch.Tensor,
    geometry: Optional[Geometry2D],
    phys_spec: Optional[PhysicalDesignSpec] = None,
    carrier_flow_speed_um_s: Optional[float] = None,
    fallback_flow_step: Optional[torch.Tensor] = None,
    dt: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Evaluate local depth-averaged background carrier velocity u_bar(x) [B, M, 2] in um/s,
    planar vorticity omega_z(x) [B, M] in s^-1, planar symmetric strain components
    (e_xx - e_yy, e_xy) [B, M] in s^-1, and planar shear magnitude [B, M, 1] in s^-1.

    Supports:
      1) Arbitrary 2.5D Brinkman/Stokes grids (`geometry.flow_field_grid`)
      2) Analytical straight channels (`channel_walls` / `mixed_analytical` gid==1) parameterized
         either by `carrier_flow_speed_um_s` or `phys_spec.flow_shear_s_inv` (mean speed U_bar = shear * W_half)
      3) Quiescent chambers (exact zero carrier flow).
    """
    B, M, _ = pos_t.shape
    device = pos_t.device
    dtype = pos_t.dtype
    inv_dt = 1.0 / max(float(dt), 1e-4)

    # Resolve target cross-sectional mean inlet flow speed [B, 1, 1] in um/s
    u_scale: Optional[torch.Tensor] = None
    if carrier_flow_speed_um_s is not None:
        u_scale = torch.full((B, 1, 1), float(carrier_flow_speed_um_s), device=device, dtype=dtype)
    elif phys_spec is not None and phys_spec.carrier_flow_speed_um_s is not None:
        cs = phys_spec.carrier_flow_speed_um_s.to(device=device, dtype=dtype)
        if cs.shape[0] == 1 and B > 1:
            cs = cs.expand(B)
        u_scale = cs.view(B, 1, 1).clamp(min=0.0)

    if geometry is not None and geometry.flow_field_grid is not None:
        u_hat, _ = query_flow_and_taxis(pos_t, geometry)
        if u_scale is None:
            if phys_spec is not None and phys_spec.flow_shear_s_inv is not None:
                sh = phys_spec.flow_shear_s_inv.to(device=device, dtype=dtype)
                if sh.shape[0] == 1 and B > 1:
                    sh = sh.expand(B)
                b_grid = _resolve_grid_bounds(geometry, B, device, dtype)
                w_half = (0.5 * (b_grid[:, 3] - b_grid[:, 1])).clamp(min=10.0)
                u_scale = (sh.clamp(min=0.0) * w_half).view(B, 1, 1)
            elif fallback_flow_step is not None:
                u_scale = (
                    torch.sqrt((fallback_flow_step * fallback_flow_step).sum(dim=-1, keepdim=True) + 1e-12) - 1e-6
                ).clamp(min=0.0) * inv_dt
            else:
                u_scale = torch.zeros((B, 1, 1), device=device, dtype=dtype)

        u_vel = u_scale * u_hat  # [B, M, 2] in um/s
        eps_um = 2.0
        dx_vec = torch.tensor([eps_um, 0.0], device=device, dtype=dtype).view(1, 1, 2)
        dy_vec = torch.tensor([0.0, eps_um], device=device, dtype=dtype).view(1, 1, 2)
        u_xp, _ = query_flow_and_taxis(pos_t + dx_vec, geometry)
        u_xm, _ = query_flow_and_taxis(pos_t - dx_vec, geometry)
        u_yp, _ = query_flow_and_taxis(pos_t + dy_vec, geometry)
        u_ym, _ = query_flow_and_taxis(pos_t - dy_vec, geometry)

        du_dx = u_scale * (u_xp - u_xm) / (2.0 * eps_um)
        du_dy = u_scale * (u_yp - u_ym) / (2.0 * eps_um)
        dux_dx = du_dx[..., 0]
        duy_dx = du_dx[..., 1]
        dux_dy = du_dy[..., 0]
        duy_dy = du_dy[..., 1]

        omega_z = duy_dx - dux_dy
        ediff = dux_dx - duy_dy
        exy = 0.5 * (dux_dy + duy_dx)
        planar_shear = torch.sqrt(0.5 * ediff * ediff + 2.0 * exy * exy + 1e-8).unsqueeze(-1) - 1e-4
        return u_vel, omega_z, torch.stack([ediff, exy], dim=-1), planar_shear.clamp(min=0.0)

    is_chan_geom = geometry is not None and (
        (geometry.geom_type == "channel_walls" and geometry.bounds_xy is not None)
        or (
            geometry.geom_type == "mixed_analytical"
            and geometry.geom_type_ids is not None
            and geometry.bounds_xy is not None
        )
    )
    if is_chan_geom and geometry is not None and geometry.bounds_xy is not None:
        bxy = geometry.bounds_xy.to(device=device, dtype=dtype)
        if bxy.shape[0] == 1 and B > 1:
            bxy = bxy.expand(B, 4)
        y_mid = 0.5 * (bxy[:, 1:2] + bxy[:, 3:4])
        half_w = (0.5 * (bxy[:, 3:4] - bxy[:, 1:2])).clamp(min=5.0)
        y_rel = ((pos_t[..., 1] - y_mid) / half_w).clamp(-1.0, 1.0)

        if geometry.geom_type == "mixed_analytical" and geometry.geom_type_ids is not None:
            gids = geometry.geom_type_ids.to(device=device, dtype=torch.long)
            if gids.shape[0] == 1 and B > 1:
                gids = gids.expand(B)
            chan_mask = (gids == 1).to(dtype).view(B, 1, 1)
        else:
            chan_mask = torch.ones((B, 1, 1), device=device, dtype=dtype)

        if u_scale is not None:
            u_mean_vec = torch.cat([u_scale, torch.zeros_like(u_scale)], dim=-1)  # [B, 1, 2]
        elif phys_spec is not None and phys_spec.flow_shear_s_inv is not None:
            sh = phys_spec.flow_shear_s_inv.to(device=device, dtype=dtype)
            if sh.shape[0] == 1 and B > 1:
                sh = sh.expand(B)
            u_x_mean = (sh.clamp(min=0.0) * half_w.squeeze(-1)).view(B, 1, 1)
            u_mean_vec = torch.cat([u_x_mean, torch.zeros_like(u_x_mean)], dim=-1)
        elif fallback_flow_step is not None:
            u_mean_vec = fallback_flow_step * inv_dt
        else:
            u_mean_vec = torch.zeros((B, 1, 2), device=device, dtype=dtype)

        # Rectangular-duct Brinkman/Poiseuille profile (reduces smoothly to 1.5*(1 - y_rel^2) for deep H)
        h_loc = query_local_height_um(pos_t, geometry=geometry, phys_spec=phys_spec, default_height_um=100.0)
        lam = (math.sqrt(12.0) * half_w.unsqueeze(-1) / h_loc.clamp(min=5.0)).clamp(min=0.25, max=25.0)
        s_abs = y_rel.abs().unsqueeze(-1)
        cosh_ratio = torch.exp(lam * (s_abs - 1.0)) * (1.0 + torch.exp(-2.0 * lam * s_abs)) / (
            1.0 + torch.exp(-2.0 * lam)
        )
        denom = (1.0 - torch.tanh(lam) / lam).clamp(min=0.05)
        prof = ((1.0 - cosh_ratio) / denom).clamp(min=0.0)
        # Analytical derivative d(prof)/dy = -(lam / (half_w * denom)) * sinh(lam * y_rel) / cosh(lam)
        sinh_ratio = (
            torch.sign(y_rel.unsqueeze(-1))
            * torch.exp(lam * (s_abs - 1.0))
            * (1.0 - torch.exp(-2.0 * lam * s_abs))
            / (1.0 + torch.exp(-2.0 * lam))
        )
        dprof_dy = -(lam / (half_w.unsqueeze(-1) * denom)) * sinh_ratio

        u_chan = prof * u_mean_vec
        u_vel = torch.where(chan_mask > 0.5, u_chan, u_mean_vec.expand(B, M, 2) * (0.0 if phys_spec is not None else 1.0))
        dux_dy = (dprof_dy.squeeze(-1) * u_mean_vec[..., 0]) * chan_mask.squeeze(-1)
        omega_z = -dux_dy
        ediff = torch.zeros_like(omega_z)
        exy = 0.5 * dux_dy
        planar_shear = dux_dy.abs().unsqueeze(-1)
        return u_vel, omega_z, torch.stack([ediff, exy], dim=-1), planar_shear

    if fallback_flow_step is not None and phys_spec is None:
        u_fb = (fallback_flow_step * inv_dt).expand(B, M, 2)
    else:
        u_fb = torch.zeros((B, M, 2), device=device, dtype=dtype)
    z1 = torch.zeros((B, M), device=device, dtype=dtype)
    return u_fb, z1, torch.zeros((B, M, 2), device=device, dtype=dtype), torch.zeros((B, M, 1), device=device, dtype=dtype)


def _signed_boundary_query(
    positions: torch.Tensor,
    geometry: Optional[Geometry2D],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Differentiable 2D signed distance & inward unit wall normal query.

    Supports all Geometry2D modes including non-convex `polygon` and `sdf_mask`
    via `query_sdf_and_normal` from `contracts.py`.
    """
    B, M, _ = positions.shape
    device = positions.device
    dtype = positions.dtype

    if geometry is None or geometry.geom_type == "none":
        return (
            torch.full((B, M, 1), 1e4, device=device, dtype=dtype),
            torch.zeros((B, M, 2), device=device, dtype=dtype),
            torch.zeros((B, 1, 1), device=device, dtype=dtype),
        )

    signed_d, n_wall = query_sdf_and_normal(positions, geometry)
    if geometry.geom_type == "mixed_analytical" and geometry.geom_type_ids is not None:
        gids = geometry.geom_type_ids.to(device=device)
        if gids.shape[0] == 1 and B > 1:
            gids = gids.expand(B)
        has_geom = (gids > 0).to(dtype).view(B, 1, 1)
    else:
        has_geom = torch.ones((B, 1, 1), device=device, dtype=dtype)
    return signed_d, n_wall, has_geom


def infer_spatial_grid_bounds(
    positions: torch.Tensor,
    geometry: Optional[Geometry2D] = None,
    valid_mask: Optional[torch.Tensor] = None,
    min_span: float = 50.0,
) -> torch.Tensor:
    """Determine [B, 4] = (x_min, y_min, x_max, y_max) bounds for 2D density grid (vectorized)."""
    B = positions.shape[0]
    device = positions.device
    dtype = positions.dtype

    if geometry is not None and geometry.geom_type == "sdf_mask":
        bounds = geometry.sdf_bounds_xy if geometry.sdf_bounds_xy is not None else geometry.bounds_xy
        if bounds is not None:
            bounds = bounds.to(device=device, dtype=dtype)
            if bounds.shape[0] == 1 and B > 1:
                bounds = bounds.expand(B, 4)
            return bounds

    if geometry is not None and geometry.geom_type == "channel_walls" and geometry.bounds_xy is not None:
        bounds = geometry.bounds_xy.to(device=device, dtype=dtype)
        if bounds.shape[0] == 1 and B > 1:
            bounds = bounds.expand(B, 4)
        return bounds

    if (
        geometry is not None
        and geometry.geom_type in ("circular_chamber", "elliptical_chamber")
        and geometry.center_axes is not None
    ):
        ca = geometry.center_axes.to(device=device, dtype=dtype)
        if ca.shape[0] == 1 and B > 1:
            ca = ca.expand(B, 4)
        cx, cy, rx, ry = ca[:, 0], ca[:, 1], ca[:, 2].clamp(min=1.0), ca[:, 3].clamp(min=1.0)
        return torch.stack([cx - rx, cy - ry, cx + rx, cy + ry], dim=-1)

    if geometry is not None and geometry.geom_type == "polygon" and geometry.polygon_verts is not None:
        verts = geometry.polygon_verts.to(device=device, dtype=dtype)
        if verts.shape[0] == 1 and B > 1:
            verts = verts.expand(B, -1, -1)
        pmask = (
            geometry.polygon_mask.to(device=device, dtype=torch.bool)
            if geometry.polygon_mask is not None
            else torch.ones(verts.shape[:2], device=device, dtype=torch.bool)
        )
        if pmask.shape[0] == 1 and B > 1:
            pmask = pmask.expand(B, -1)
        has_v = pmask.any(dim=-1)
        v_min = verts.masked_fill(~pmask.unsqueeze(-1), 1e9).min(dim=1).values
        v_max = verts.masked_fill(~pmask.unsqueeze(-1), -1e9).max(dim=1).values
        pad = 0.05 * (v_max - v_min).clamp(min=10.0)
        b_poly = torch.cat([v_min - pad, v_max + pad], dim=-1)
        b_def = (
            torch.tensor([-50.0, -50.0, 50.0, 50.0], device=device, dtype=dtype)
            .unsqueeze(0)
            .expand(B, 4)
        )
        return torch.where(has_v.unsqueeze(-1), b_poly, b_def)

    flat_pos = positions.reshape(B, -1, 2)
    if valid_mask is not None:
        flat_mask = valid_mask.reshape(B, -1)
    else:
        flat_mask = torch.ones(flat_pos.shape[:2], device=device, dtype=torch.bool)

    has_any = flat_mask.any(dim=-1)
    mn = flat_pos.masked_fill(~flat_mask.unsqueeze(-1), 1e9).min(dim=1).values
    mx = flat_pos.masked_fill(~flat_mask.unsqueeze(-1), -1e9).max(dim=1).values
    center = 0.5 * (mn + mx)
    half = (0.5 * (mx - mn) * 1.1).clamp(min=min_span * 0.5)
    bounds_valid = torch.cat([center - half, center + half], dim=-1)
    fallback_bounds = (
        torch.tensor(
            [-min_span / 2, -min_span / 2, min_span / 2, min_span / 2],
            device=device,
            dtype=dtype,
        )
        .unsqueeze(0)
        .expand(B, 4)
    )
    bounds_data = torch.where(has_any.unsqueeze(-1), bounds_valid, fallback_bounds)
    if geometry is not None and geometry.geom_type == "mixed_analytical" and geometry.geom_type_ids is not None:
        gids = geometry.geom_type_ids.to(device=device, dtype=torch.long)
        if gids.shape[0] == 1 and B > 1:
            gids = gids.expand(B)
        b_chan = (
            geometry.bounds_xy.to(device=device, dtype=dtype)
            if geometry.bounds_xy is not None
            else bounds_data
        )
        if b_chan.shape[0] == 1 and B > 1:
            b_chan = b_chan.expand(B, 4)
        if geometry.center_axes is not None:
            ca = geometry.center_axes.to(device=device, dtype=dtype)
            if ca.shape[0] == 1 and B > 1:
                ca = ca.expand(B, 4)
            cx, cy, rx, ry = ca[:, 0], ca[:, 1], ca[:, 2].clamp(min=1.0), ca[:, 3].clamp(min=1.0)
            b_ell = torch.stack([cx - rx, cy - ry, cx + rx, cy + ry], dim=-1)
        else:
            b_ell = bounds_data
        return torch.where(
            (gids == 1).unsqueeze(-1),
            b_chan,
            torch.where((gids >= 2).unsqueeze(-1), b_ell, bounds_data),
        )
    return bounds_data


def compute_soft_spatial_density(
    positions: torch.Tensor,
    bounds_xy: torch.Tensor,
    grid_size: int = 32,
    valid_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Differentiable 2D bilinear-splatted spatial density on a (G_y, G_x) grid summing to 1.0."""
    B = positions.shape[0]
    device = positions.device
    dtype = positions.dtype
    G = grid_size

    flat_pos = positions.reshape(B, -1, 2)
    K = flat_pos.shape[1]
    if valid_mask is not None:
        weights = valid_mask.reshape(B, K).to(dtype)
    else:
        weights = torch.ones((B, K), device=device, dtype=dtype)

    x_min = bounds_xy[:, 0:1]
    y_min = bounds_xy[:, 1:2]
    span_x = (bounds_xy[:, 2:3] - x_min).clamp(min=1e-3)
    span_y = (bounds_xy[:, 3:4] - y_min).clamp(min=1e-3)

    gx = ((flat_pos[..., 0] - x_min) / span_x).clamp(0.0, 1.0 - 1e-6) * (G - 1)
    gy = ((flat_pos[..., 1] - y_min) / span_y).clamp(0.0, 1.0 - 1e-6) * (G - 1)

    x0 = torch.floor(gx).long().clamp(0, G - 2)
    y0 = torch.floor(gy).long().clamp(0, G - 2)
    x1 = x0 + 1
    y1 = y0 + 1

    wx1 = gx - x0.to(dtype)
    wx0 = 1.0 - wx1
    wy1 = gy - y0.to(dtype)
    wy0 = 1.0 - wy1

    grid = torch.zeros((B, G * G), device=device, dtype=dtype)
    for ix, wx in ((x0, wx0), (x1, wx1)):
        for iy, wy in ((y0, wy0), (y1, wy1)):
            idx = iy * G + ix
            val = weights * wx * wy
            grid.scatter_add_(1, idx, val)

    grid = grid.view(B, G, G) + 1e-8
    grid = grid / grid.sum(dim=(-2, -1), keepdim=True).clamp(min=1e-8)
    return grid


def sample_initial_positions_in_geometry(
    geometry: Optional[Geometry2D],
    batch_size: int,
    num_particles: int,
    device: torch.device,
    dtype: torch.dtype,
    generator: Optional[torch.Generator] = None,
    inlet_spawn: bool = False,
) -> torch.Tensor:
    """
    Sample valid initial positions [B, M, 2] strictly inside `geometry` (shared across
    ConditionalWorldModel.dream_ensemble and B3b_Confined_Ciliary_ABP.dream_from_context).
    """
    B, M = batch_size, num_particles
    gen_use = generator if (generator is not None and generator.device == device) else None

    if geometry is None or geometry.geom_type == "none":
        return torch.randn((B, M, 2), device=device, dtype=dtype, generator=gen_use) * 5.0

    if geometry.geom_type == "channel_walls":
        if geometry.bounds_xy is None:
            raise ValueError("Geometry2D(geom_type='channel_walls') requires bounds_xy.")
        bxy = geometry.bounds_xy.to(device=device, dtype=dtype)
        if bxy.shape[0] == 1 and B > 1:
            bxy = bxy.expand(B, 4)
        x_min, y_min, x_max, y_max = bxy[:, 0:1], bxy[:, 1:2], bxy[:, 2:3], bxy[:, 3:4]
        x_0 = (x_min + 0.1 * (x_max - x_min)).expand(B, M)
        margin = torch.minimum(
            torch.full_like(y_min, 5.0),
            0.22 * (y_max - y_min).clamp(min=1e-3),
        )
        u_y = torch.rand((B, M), device=device, dtype=dtype, generator=gen_use)
        y_0 = (y_min + margin) + u_y * ((y_max - margin) - (y_min + margin)).clamp(min=1e-3)
        return torch.stack([x_0, y_0], dim=-1)

    if geometry.geom_type in ("circular_chamber", "elliptical_chamber"):
        if geometry.center_axes is None:
            raise ValueError(f"Geometry2D(geom_type='{geometry.geom_type}') requires center_axes.")
        ca = geometry.center_axes.to(device=device, dtype=dtype)
        if ca.shape[0] == 1 and B > 1:
            ca = ca.expand(B, 4)
        cx, cy, rx, ry = ca[:, 0:1], ca[:, 1:2], ca[:, 2:3], ca[:, 3:4]
        rho = 0.88 * torch.sqrt(torch.rand((B, M), device=device, dtype=dtype, generator=gen_use))
        phi = torch.rand((B, M), device=device, dtype=dtype, generator=gen_use) * (2.0 * math.pi)
        x_0 = cx + rx * rho * torch.cos(phi)
        y_0 = cy + ry * rho * torch.sin(phi)
        return torch.stack([x_0, y_0], dim=-1)

    if geometry.geom_type == "polygon":
        bounds = infer_spatial_grid_bounds(
            torch.zeros((B, M, 1, 2), device=device, dtype=dtype), geometry=geometry
        )
        x_min, y_min, x_max, y_max = bounds[:, 0:1], bounds[:, 1:2], bounds[:, 2:3], bounds[:, 3:4]
        pos_0 = torch.stack(
            [
                x_min + torch.rand((B, M), device=device, dtype=dtype, generator=gen_use) * (x_max - x_min),
                y_min + torch.rand((B, M), device=device, dtype=dtype, generator=gen_use) * (y_max - y_min),
            ],
            dim=-1,
        )
        # Rejection-refine points inside arbitrary (including non-convex) polygons
        for _ in range(12):
            sd, _ = query_sdf_and_normal(pos_0, geometry)
            outside = sd.squeeze(-1) < 1.0
            if not outside.any():
                break
            cand = torch.stack(
                [
                    x_min + torch.rand((B, M), device=device, dtype=dtype, generator=gen_use) * (x_max - x_min),
                    y_min + torch.rand((B, M), device=device, dtype=dtype, generator=gen_use) * (y_max - y_min),
                ],
                dim=-1,
            )
            pos_0 = torch.where(outside.unsqueeze(-1), cand, pos_0)
        sd, nw = query_sdf_and_normal(pos_0, geometry)
        pos_0 = pos_0 + F.relu(1.0 - sd) * nw
        return pos_0

    if geometry.geom_type == "sdf_mask":
        if geometry.sdf_grid is None:
            raise ValueError("Geometry2D(geom_type='sdf_mask') requires sdf_grid.")
        bounds = _resolve_grid_bounds(geometry, B, device, dtype)
        sdf_g = geometry.sdf_grid.to(device=device)
        _, _, H_g, W_g = sdf_g.shape
        pos_list = []
        for b in range(B):
            bg = 0 if sdf_g.shape[0] == 1 else b
            sdf_b = sdf_g[bg, 0]
            x_min, y_min, x_max, y_max = (
                bounds[b, 0],
                bounds[b, 1],
                bounds[b, 2],
                bounds[b, 3],
            )
            dx_g = (x_max - x_min) / max(W_g - 1, 1)
            dy_g = (y_max - y_min) / max(H_g - 1, 1)

            fluid = sdf_b >= 3.0
            if int(fluid.sum().item()) < 4:
                fluid = sdf_b >= 1.0
            if int(fluid.sum().item()) < 1:
                fluid = sdf_b > 0.0

            if geometry.target_exit_masks:
                exit_union = torch.zeros((H_g, W_g), device=device, dtype=torch.bool)
                xs = torch.linspace(float(x_min.item()), float(x_max.item()), W_g, device=device, dtype=dtype)
                ys = torch.linspace(float(y_min.item()), float(y_max.item()), H_g, device=device, dtype=dtype)
                gy_grid, gx_grid = torch.meshgrid(ys, xs, indexing="ij")
                for ex_t in geometry.target_exit_masks.values():
                    ex_dev = ex_t.to(device=device)
                    eg = 0 if ex_dev.shape[0] == 1 else b
                    if ex_dev.ndim == 4:
                        exit_union |= ex_dev[eg, 0] > 0.5
                    elif ex_dev.ndim == 2 and ex_dev.shape[1] == 4:
                        bx0, by0, bx1, by1 = ex_dev[eg, 0], ex_dev[eg, 1], ex_dev[eg, 2], ex_dev[eg, 3]
                        exit_union |= (gx_grid >= bx0) & (gx_grid <= bx1) & (gy_grid >= by0) & (gy_grid <= by1)
                non_exit = fluid & (~exit_union)
                if int(non_exit.sum().item()) >= 8:
                    fluid = non_exit

            if inlet_spawn:
                xs_in = torch.linspace(float(x_min.item()), float(x_max.item()), W_g, device=device, dtype=dtype)
                gx_in = xs_in.view(1, W_g).expand(H_g, W_g)
                inlet_zone = fluid & (gx_in <= x_min + 0.20 * (x_max - x_min))
                if int(inlet_zone.sum().item()) >= 4:
                    fluid = inlet_zone

            coords = torch.nonzero(fluid, as_tuple=False)  # [K_f, 2] -> (iy, ix)
            if coords.shape[0] == 0:
                cx = 0.5 * (x_min + x_max)
                cy = 0.5 * (y_min + y_max)
                pos_b = torch.stack([cx.expand(M), cy.expand(M)], dim=-1)
            else:
                pick = torch.randint(0, coords.shape[0], (M,), device=device, generator=gen_use)
                chosen = coords[pick].to(dtype)
                jitter = (torch.rand((M, 2), device=device, dtype=dtype, generator=gen_use) - 0.5) * 0.5
                iy = (chosen[:, 0] + jitter[:, 0]).clamp(0.0, float(max(H_g - 1, 0)))
                ix = (chosen[:, 1] + jitter[:, 1]).clamp(0.0, float(max(W_g - 1, 0)))
                px = x_min + ix * dx_g
                py = y_min + iy * dy_g
                pos_b = torch.stack([px, py], dim=-1)
            pos_list.append(pos_b)
        pos_0 = torch.stack(pos_list, dim=0)
        sd, nw = query_sdf_and_normal(pos_0, geometry)
        pos_0 = pos_0 + F.relu(1.5 - sd) * nw
        return pos_0

    raise ValueError(f"Unsupported Geometry2D.geom_type: {geometry.geom_type}")


def apply_ciliary_wall_interaction(
    pos_t: torch.Tensor,
    disp_raw: torch.Tensor,
    geometry: Optional[Geometry2D],
    r_steric: Union[float, torch.Tensor],
    ciliary_scatter_deg: Union[float, torch.Tensor],
    wall_glide_prob: Union[float, torch.Tensor],
    dt: float = 0.05,
    stochastic: bool = True,
    training_relaxed: bool = False,
    gumbel_tau: float = 0.25,
    generator: Optional[torch.Generator] = None,
    theta_in: Optional[torch.Tensor] = None,
    cilia_contact_len_um: Union[float, torch.Tensor] = 13.5,
    steric_jitter_um: Union[float, torch.Tensor] = 3.0,
    flow_adv: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Shared differentiable biophysical 2D boundary interaction with adaptive sub-stepping:
      1) Continuous K_sub = min(32, max(4, ceil(max ||dr|| / 2.0 um))) sub-stepping for
         all `sdf_mask` and `polygon` geometries as well as large-displacement eval/dreaming
         steps (`max ||dr|| >= 20.0 um`) on convex analytical geometries, preventing wall
         tunneling even at 500 um/s; uses a zero-sync K_sub = 1 exact analytical step on
         convex analytical geometries (`channel_walls`, `circular_chamber`, `elliptical_chamber`)
         during `training_relaxed=True` and normal-step eval (`max ||dr|| < 20.0 um`).
      2) Smoothly adapted cell-body steric exclusion floor (`r_steric`, capped smoothly at
         <= 12.0 um and scaled by channel/chamber clearance so narrow < 25 um constrictions
         remain traversable) + hard `signed_d >= 0.5 um` interior projection on complex
         (`sdf_mask` / `polygon`) or tight geometries.
      3) Ciliary contact layer (`d_wall < 15.5 um`): tangential wall gliding (`wall_glide_prob`)
         and shallow non-specular departure (`ciliary_scatter_deg`), using Relaxed Bernoulli /
         Gumbel-Sigmoid (`training_relaxed=True`) for pathwise gradients into `wall_glide_logit`,
         `ciliary_scatter_raw`, and `steric_radius_raw`.
    """
    if geometry is None or geometry.geom_type == "none":
        total_raw = disp_raw + flow_adv if flow_adv is not None else disp_raw
        theta_out = theta_in if theta_in is not None else _safe_atan2(disp_raw[..., 1], disp_raw[..., 0])
        return total_raw, theta_out

    B, M, _ = pos_t.shape
    device = pos_t.device
    orig_dtype = pos_t.dtype
    work_dtype = torch.float32 if orig_dtype in (torch.float16, torch.bfloat16) else orig_dtype
    gen_use = generator if (generator is not None and generator.device == device) else None

    pos_cur = pos_t.to(work_dtype)
    disp_w = disp_raw.to(work_dtype)
    flow_w = flow_adv.to(work_dtype) if flow_adv is not None else torch.zeros_like(disp_w)
    tot_disp_w = disp_w + flow_w
    r_steric_w = (
        r_steric.to(device=device, dtype=work_dtype)
        if isinstance(r_steric, torch.Tensor)
        else torch.tensor(float(r_steric), device=device, dtype=work_dtype)
    )
    scatter_deg_w = (
        ciliary_scatter_deg.to(device=device, dtype=work_dtype)
        if isinstance(ciliary_scatter_deg, torch.Tensor)
        else torch.tensor(float(ciliary_scatter_deg), device=device, dtype=work_dtype)
    ).clamp(8.0, 28.0)
    glide_prob_w = (
        wall_glide_prob.to(device=device, dtype=work_dtype)
        if isinstance(wall_glide_prob, torch.Tensor)
        else torch.tensor(float(wall_glide_prob), device=device, dtype=work_dtype)
    ).clamp(1e-4, 1.0 - 1e-4)
    scatter_rad = scatter_deg_w * (math.pi / 180.0)
    cilia_len_w = (
        cilia_contact_len_um.to(device=device, dtype=work_dtype)
        if isinstance(cilia_contact_len_um, torch.Tensor)
        else torch.tensor(float(cilia_contact_len_um), device=device, dtype=work_dtype)
    ).clamp(6.0, 22.0)
    cilia_inner_w = 0.70 * cilia_len_w
    steric_jit_w = (
        steric_jitter_um.to(device=device, dtype=work_dtype)
        if isinstance(steric_jitter_um, torch.Tensor)
        else torch.tensor(float(steric_jitter_um), device=device, dtype=work_dtype)
    ).clamp(0.0, 6.0)

    # Adapt steric clearance smoothly if analytical chamber/channel half-span is narrow
    if geometry.geom_type == "channel_walls" and geometry.bounds_xy is not None:
        bxy = geometry.bounds_xy.to(device=device, dtype=work_dtype)
        if bxy.shape[0] == 1 and B > 1:
            bxy = bxy.expand(B, 4)
        half_w = (0.5 * (bxy[:, 3:4] - bxy[:, 1:2])).clamp(min=1e-3)
        cap = (0.22 * half_w).clamp(min=0.5)
        r_steric_t = (cap * torch.tanh(r_steric_w / cap)).unsqueeze(-1)
    elif geometry.geom_type in ("circular_chamber", "elliptical_chamber") and geometry.center_axes is not None:
        ca = geometry.center_axes.to(device=device, dtype=work_dtype)
        if ca.shape[0] == 1 and B > 1:
            ca = ca.expand(B, 4)
        min_r = torch.minimum(ca[:, 2:3], ca[:, 3:4]).clamp(min=1e-3)
        cap = (0.20 * min_r).clamp(min=0.5)
        r_steric_t = (cap * torch.tanh(r_steric_w / cap)).unsqueeze(-1)
    elif geometry.geom_type == "mixed_analytical" and geometry.geom_type_ids is not None:
        gids = geometry.geom_type_ids.to(device=device, dtype=torch.long)
        if gids.shape[0] == 1 and B > 1:
            gids = gids.expand(B)
        bxy = (
            geometry.bounds_xy.to(device=device, dtype=work_dtype)
            if geometry.bounds_xy is not None
            else torch.zeros((B, 4), device=device, dtype=work_dtype)
        )
        if bxy.shape[0] == 1 and B > 1:
            bxy = bxy.expand(B, 4)
        ca = (
            geometry.center_axes.to(device=device, dtype=work_dtype)
            if geometry.center_axes is not None
            else torch.zeros((B, 4), device=device, dtype=work_dtype)
        )
        if ca.shape[0] == 1 and B > 1:
            ca = ca.expand(B, 4)
        cap_chan = (0.22 * (0.5 * (bxy[:, 3:4] - bxy[:, 1:2])).clamp(min=1e-3)).clamp(min=0.5)
        cap_ell = (0.20 * torch.minimum(ca[:, 2:3], ca[:, 3:4]).clamp(min=1e-3)).clamp(min=0.5)
        cap_none = torch.full_like(cap_chan, 12.0)
        cap = torch.where(
            (gids == 1).unsqueeze(-1),
            cap_chan,
            torch.where((gids >= 2).unsqueeze(-1), cap_ell, cap_none),
        )
        r_steric_t = (cap * torch.tanh(r_steric_w / cap)).unsqueeze(-1)
    else:
        if geometry.geom_type == "sdf_mask" and geometry.sdf_grid is not None:
            sdf_g = geometry.sdf_grid.to(device=device, dtype=work_dtype)
            if sdf_g.shape[0] == 1 and B > 1:
                sdf_g = sdf_g.expand(B, -1, -1, -1)
            max_clear = sdf_g.amax(dim=(-2, -1)).clamp(min=2.0)  # [B, 1]
            cap = torch.minimum(torch.full_like(max_clear, 12.0), (0.25 * max_clear).clamp(min=0.5))
            r_steric_t = (cap * torch.tanh(r_steric_w / cap)).unsqueeze(-1)
        else:
            cap_val = 12.0
            r_steric_t = (cap_val * torch.tanh(r_steric_w / cap_val)).view(1, 1, 1).expand(B, M, 1)

    is_complex_geom = geometry.geom_type in ("sdf_mask", "polygon")
    if is_complex_geom:
        with torch.no_grad():
            max_step = float(tot_disp_w.detach().norm(dim=-1).max().item()) if tot_disp_w.numel() > 0 else 0.0
            max_step = min(max_step, 64.0) if math.isfinite(max_step) else 0.0
        k_sub = max(4, min(32, int(math.ceil(max_step / 2.0))))
        need_final_proj = True
    elif training_relaxed:
        k_sub = 1
        need_final_proj = False
    else:
        with torch.no_grad():
            max_step = float(tot_disp_w.detach().norm(dim=-1).max().item()) if tot_disp_w.numel() > 0 else 0.0
            max_step = min(max_step, 64.0) if math.isfinite(max_step) else 0.0
        if max_step >= 20.0:
            k_sub = max(4, min(32, int(math.ceil(max_step / 2.0))))
        else:
            k_sub = 1
        need_final_proj = (
            float(r_steric_t.detach().min().item()) < 0.5 if r_steric_t.numel() > 0 else False
        )

    step_mag_full = torch.sqrt((disp_w * disp_w).sum(dim=-1, keepdim=True) + 1e-12)
    is_moving = step_mag_full > 1e-5
    if theta_in is not None:
        th_in_w = theta_in.to(work_dtype)
        dir_in = torch.stack([torch.cos(th_in_w), torch.sin(th_in_w)], dim=-1)
        dir_cur = torch.where(is_moving, disp_w / step_mag_full, dir_in)
    else:
        default_dir = torch.tensor([1.0, 0.0], device=device, dtype=work_dtype).view(1, 1, 2)
        dir_cur = torch.where(is_moving, disp_w / step_mag_full, default_dir)

    sub_mag = step_mag_full / float(k_sub)
    sub_flow = flow_w / float(k_sub)
    dt_scale = min(2.0, max(float(dt), 1e-4) / 0.05)
    tau_safe = max(float(gumbel_tau), 1e-3)
    logit_glide = torch.log(glide_prob_w) - torch.log1p(-glide_prob_w)

    for _ in range(k_sub):
        sub_disp = sub_mag * dir_cur
        pos_cand = pos_cur + sub_disp + sub_flow
        signed_d_cand, n_wall = query_sdf_and_normal(pos_cand, geometry)

        t_ccw = torch.stack([-n_wall[..., 1], n_wall[..., 0]], dim=-1)
        tang_sign = torch.where(
            ((sub_disp + 0.1 * sub_flow) * t_ccw).sum(dim=-1, keepdim=True) >= 0.0,
            torch.ones_like(signed_d_cand),
            -torch.ones_like(signed_d_cand),
        )
        t_oriented = t_ccw * tang_sign

        v_n = ((sub_disp + sub_flow) * n_wall).sum(dim=-1, keepdim=True)
        p_step = torch.sigmoid((cilia_inner_w - signed_d_cand) / 2.3) * (0.45 * dt_scale)
        if k_sub == 1:
            p_sub = p_step
        else:
            p_sub = 1.0 - (1.0 - p_step).clamp(min=1e-4).pow(1.0 / float(k_sub))

        if training_relaxed:
            approaching_gate = (
                torch.sigmoid((cilia_len_w - signed_d_cand) / 1.5)
                * torch.sigmoid((-v_n * float(k_sub)) / 0.5)
                * (signed_d_cand < (cilia_len_w + 5.0)).to(work_dtype)
            )
            p_c = (p_sub * approaching_gate).clamp(1e-5, 1.0 - 1e-5)
            u1 = torch.rand(p_c.shape, device=device, dtype=work_dtype, generator=gen_use).clamp(1e-5, 1.0 - 1e-5)
            logit_c = torch.log(p_c) - torch.log1p(-p_c)
            g_c = torch.log(u1) - torch.log1p(-u1)
            w_contact = torch.sigmoid((logit_c + g_c) / tau_safe) * (signed_d_cand < (cilia_len_w + 5.0)).to(work_dtype)

            u2 = torch.rand(p_c.shape, device=device, dtype=work_dtype, generator=gen_use).clamp(1e-5, 1.0 - 1e-5)
            g_g = torch.log(u2) - torch.log1p(-u2)
            w_glide = torch.sigmoid((logit_glide + g_g) / tau_safe)

            ang_jitter = 0.08 * torch.randn(p_c.shape, device=device, dtype=work_dtype, generator=gen_use)
            dep_angle = w_glide * (0.03 + 0.03 * ang_jitter.abs()) + (1.0 - w_glide) * (scatter_rad + ang_jitter)
            new_dir = torch.cos(dep_angle) * t_oriented + torch.sin(dep_angle) * n_wall
            blended_dir = (1.0 - w_contact) * dir_cur + w_contact * new_dir
            dir_norm = torch.sqrt((blended_dir * blended_dir).sum(dim=-1, keepdim=True) + 1e-12)
            dir_cur = torch.where(is_moving, blended_dir / dir_norm, dir_cur)
            disp_cilia = (1.0 - w_contact) * sub_disp + w_contact * (sub_mag * new_dir)
        elif stochastic:
            approaching = (signed_d_cand < cilia_len_w) & (v_n < 0.0)
            u_contact = torch.rand(signed_d_cand.shape, device=device, dtype=work_dtype, generator=gen_use)
            in_cilia_zone = approaching & (u_contact < p_sub)
            u_glide = torch.rand(signed_d_cand.shape, device=device, dtype=work_dtype, generator=gen_use)
            is_gliding = in_cilia_zone & (u_glide < glide_prob_w)
            ang_jitter = 0.08 * torch.randn(signed_d_cand.shape, device=device, dtype=work_dtype, generator=gen_use)
            dep_angle = torch.where(
                is_gliding,
                0.03 + 0.03 * ang_jitter.abs(),
                scatter_rad + ang_jitter,
            )
            new_dir = torch.cos(dep_angle) * t_oriented + torch.sin(dep_angle) * n_wall
            disp_cilia = torch.where(in_cilia_zone, sub_mag * new_dir, sub_disp)
            dir_cur = torch.where(in_cilia_zone & is_moving, new_dir, dir_cur)
        else:
            approaching = (signed_d_cand < cilia_inner_w) & (v_n < 0.0)
            dep_angle = glide_prob_w * 0.04 + (1.0 - glide_prob_w) * scatter_rad
            new_dir = torch.cos(dep_angle) * t_oriented + torch.sin(dep_angle) * n_wall
            disp_cilia = torch.where(approaching, sub_mag * new_dir, sub_disp)
            dir_cur = torch.where(approaching & is_moving, new_dir, dir_cur)

        pos_after = pos_cur + disp_cilia + sub_flow
        signed_d_after, n_wall_after = query_sdf_and_normal(pos_after, geometry)
        if stochastic or training_relaxed:
            eff_steric = r_steric_t + steric_jit_w * torch.rand(
                signed_d_after.shape, device=device, dtype=work_dtype, generator=gen_use
            )
        else:
            eff_steric = r_steric_t
        steric_pen = F.relu(eff_steric - signed_d_after)
        pos_valid = pos_after + steric_pen * n_wall_after

        if need_final_proj:
            sd_final, nw_final = query_sdf_and_normal(pos_valid, geometry)
            pos_cur = pos_valid + F.relu(0.5 - sd_final) * nw_final
        else:
            pos_cur = pos_valid

    disp_final = (pos_cur - pos_t.to(work_dtype)).to(orig_dtype)
    theta_out = _safe_atan2(dir_cur[..., 1], dir_cur[..., 0]).to(orig_dtype)
    if theta_in is not None:
        theta_out = torch.where(is_moving.squeeze(-1), theta_out, theta_in)
    if geometry.geom_type == "mixed_analytical" and geometry.geom_type_ids is not None:
        gids = geometry.geom_type_ids.to(device=device)
        if gids.shape[0] == 1 and B > 1:
            gids = gids.expand(B)
        is_none = (gids == 0).view(B, 1, 1)
        disp_final = torch.where(is_none, disp_raw, disp_final)
        th_none = theta_in if theta_in is not None else _safe_atan2(disp_raw[..., 1], disp_raw[..., 0])
        theta_out = torch.where(is_none.squeeze(-1), th_none, theta_out)
    return disp_final, theta_out


def compute_exit_branch_rates(
    sampled_positions: torch.Tensor,
    geometry: Optional[Geometry2D],
    valid_traj_mask: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """
    Compute per-exit arrival fractions across [B, K, M, H, 2] sampled realizations for
    Y-bifurcation branch splits and maze target exit masks.
    """
    if geometry is None or not geometry.target_exit_masks:
        return {}
    B, K, M, H, _ = sampled_positions.shape
    device = sampled_positions.device
    dtype = sampled_positions.dtype
    flat_pos = sampled_positions.reshape(B, K * M, H, 2)
    flat_pts = flat_pos.reshape(B, K * M * H, 2)
    if valid_traj_mask is not None:
        v_f = valid_traj_mask.unsqueeze(1).expand(B, K, M).reshape(B, K * M).to(dtype)
        denom = v_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
    else:
        v_f = None
        denom = None

    rates: Dict[str, torch.Tensor] = {}
    has_grid_bounds = (geometry.sdf_bounds_xy is not None) or (geometry.bounds_xy is not None)
    bounds = _resolve_grid_bounds(geometry, B, device, dtype) if has_grid_bounds else None

    for ex_name, ex_t in geometry.target_exit_masks.items():
        ex_dev = ex_t.to(device=device, dtype=dtype)
        if ex_dev.shape[0] == 1 and B > 1:
            ex_dev = ex_dev.expand(B, *ex_dev.shape[1:])
        if ex_dev.ndim == 4 and bounds is not None:
            hits = (_sample_grid_field(ex_dev, flat_pts, bounds)[..., 0].view(B, K * M, H) > 0.5).any(dim=-1)
        elif ex_dev.ndim == 2 and ex_dev.shape[1] == 4:
            bx0, by0, bx1, by1 = ex_dev[:, 0:1, None], ex_dev[:, 1:2, None], ex_dev[:, 2:3, None], ex_dev[:, 3:4, None]
            hits = (
                (flat_pos[..., 0] >= bx0)
                & (flat_pos[..., 0] <= bx1)
                & (flat_pos[..., 1] >= by0)
                & (flat_pos[..., 1] <= by1)
            ).any(dim=-1)
        else:
            continue
        if v_f is not None and denom is not None:
            rates[ex_name] = (hits.to(dtype) * v_f).sum(dim=-1, keepdim=True) / denom
        else:
            rates[ex_name] = hits.to(dtype).mean(dim=-1, keepdim=True)
    return rates


class ConditionalWorldModel(nn.Module):
    """
    Module 3: Grey-Box Mechanistic-Skeleton + Zero-Initialized L2-Regularized Neural Residual World Model.

    Honors all 5 biophysical & statistical design invariants:
      1) Leak-free local physical conditioning `c_phys(x)` (`kappa_H(x) = clip((H(x)-10)/10, 0, 2)`,
         `T_room = 22 C` default, zero missingness masks or zero-imputation shortcuts) driving CAD
         Design-to-Sim (`dream_from_design`) and dynamic local squeezing in variable-depth channels.
      2) Strict separation of background carrier advection `u_bar(x)` from swimmer propulsion heading
         `theta_prop`, combining 2D planar Jeffery torque with a 2.5D depth-averaged effective
         thin-channel vertical-shear weathervane torque.
      3) Algebraically benign-anchored physical response `g_phys(c_phys)` (`g_phys(c_benign) == 1.0`)
         paired with Cross-Episode Strain Pairing (`z_batch` carries strain vigor/cargo drag + signed
         chiral circling `omega_0` without stealing `c_phys` causal attribution).
      4) Zero Cartesian drift residual + explicit L2 penalty on zero-init neural residuals `Delta eta`,
         preserving the steady-state near-wall ciliary distribution of `Confined-Ciliary-ABP` (r >= 0.94+).
    """

    C_PHYS_DIM: int = 7
    Z_BATCH_DIM: int = 4
    WT_REF_SPEED_STEP_UM: float = 4.5  # 90 um/s at dt = 0.05 s
    WT_REF_TURN_SCALE_RAD: float = 0.22

    def __init__(
        self,
        d_mot: int = 128,
        d_env: int = 128,
        d_trait: int = 64,
        d_hid: int = 128,
        use_conditioning: bool = True,
        grid_size: int = 32,
        dropout: float = 0.1,
        num_eval_samples: int = 16,
        p_dream_prior: float = 0.50,
        num_train_samples: int = 4,
        taxis_kappa_init: float = 1.0,
        residual_l2_weight: float = 0.55,
    ) -> None:
        super().__init__()
        self.d_mot = d_mot
        self.d_env = d_env
        self.d_trait = d_trait
        self.d_hid = d_hid
        self.use_conditioning = use_conditioning
        self.grid_size = grid_size
        self.num_eval_samples = num_eval_samples
        self.p_dream_prior = float(p_dream_prior)
        self.num_train_samples = int(num_train_samples)
        self.taxis_kappa_init = float(taxis_kappa_init)
        self.residual_l2_weight = float(residual_l2_weight)

        cond_dim = d_env + d_trait

        self.ctx_h0_proj = nn.Sequential(
            nn.Linear(d_mot + 4, d_hid),
            nn.LayerNorm(d_hid),
            nn.Tanh(),
        )
        self.dream_h0_proj = nn.Sequential(
            nn.Linear(cond_dim + 2, d_hid),
            nn.LayerNorm(d_hid),
            nn.Tanh(),
        )
        pb_dim = self.C_PHYS_DIM + self.Z_BATCH_DIM + d_trait
        self.phys_dream_h0_proj = nn.Sequential(
            nn.Linear(pb_dim + 2, d_hid),
            nn.LayerNorm(d_hid),
            nn.Tanh(),
        )

        # FiLM conditioning generator from (c_phys, z_batch, z_trait) (+ zero-init film_net kept for API parity)
        self.film_net = nn.Sequential(
            nn.Linear(cond_dim, d_hid * 2),
            nn.GELU(),
            nn.Linear(d_hid * 2, d_hid * 4),
        )
        nn.init.zeros_(self.film_net[-1].weight)
        nn.init.zeros_(self.film_net[-1].bias)
        self.phys_batch_film = nn.Sequential(
            nn.Linear(pb_dim, d_hid),
            nn.GELU(),
            nn.Linear(d_hid, d_hid * 4),
        )
        nn.init.zeros_(self.phys_batch_film[-1].weight)
        nn.init.zeros_(self.phys_batch_film[-1].bias)

        # Leak-free bridge from probed z_env -> inferred (kappa_H, T_env) when phys_spec is omitted in video-only inference
        self.env_to_phys_head = nn.Sequential(
            nn.Linear(d_env, 32),
            nn.GELU(),
            nn.Linear(32, 2),
        )
        nn.init.zeros_(self.env_to_phys_head[-1].weight)
        nn.init.zeros_(self.env_to_phys_head[-1].bias)

        # Algebraically benign-anchored physical response network w_phys(c_phys) -> (log_v, log_turn, stall_logit)
        self.phys_response_net = nn.Sequential(
            nn.Linear(self.C_PHYS_DIM, 48),
            nn.GELU(),
            nn.Linear(48, 3),
        )
        nn.init.zeros_(self.phys_response_net[-1].weight)
        nn.init.zeros_(self.phys_response_net[-1].bias)
        # Smooth steric vertical squeeze curve parameters (kappa_H in [0, 2]; anchored to 1.0 at kappa_H = 2.0)
        self.squeeze_gain_raw = nn.Parameter(torch.tensor(3.2))  # steep drop as kappa_H -> 0 (H -> 10 um)
        self.squeeze_mid_raw = nn.Parameter(torch.tensor(-0.4))  # mid clearance ~ 0.48 (H ~ 14.8 um)
        self.squeeze_floor_raw = nn.Parameter(torch.tensor(-2.2))  # ~3 um/s steric stall floor at H=10 um

        # Relative individual vigor multiplier from unit-sphere z_rel (z_trait), zero-init centered at 1.0
        self.trait_vigor_head = nn.Sequential(
            nn.Linear(d_trait, 32),
            nn.GELU(),
            nn.Linear(32, 2),  # (delta_log_v_rel, delta_log_turn_rel)
        )
        nn.init.zeros_(self.trait_vigor_head[-1].weight)
        nn.init.zeros_(self.trait_vigor_head[-1].bias)

        # Environment-level background advective drift fallback head (um/step) when phys_spec is omitted
        self.flow_drift_head = nn.Sequential(
            nn.Linear(d_env, d_hid // 2),
            nn.LayerNorm(d_hid // 2),
            nn.GELU(),
            nn.Linear(d_hid // 2, 2),
        )

        # Step input: prev_prop_speed_scaled (1) + cos/sin prop heading (2) + prev_mode_probs (4) + boundary_feat (4) + c_phys (7) = 18
        self.step_in_proj = nn.Sequential(
            nn.Linear(11 + self.C_PHYS_DIM, d_hid),
            nn.LayerNorm(d_hid),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gru_cell = nn.GRUCell(d_hid, d_hid)
        self.out_norm = nn.LayerNorm(d_hid)

        # Zero-init polar neural residual heads around the Confined-Ciliary-ABP mechanistic skeleton
        self.speed_mean_head = nn.Linear(d_hid, 1)
        self.speed_std_head = nn.Linear(d_hid, 1)
        self.turn_mean_head = nn.Linear(d_hid, 1)
        self.turn_std_head = nn.Linear(d_hid, 1)
        self.res_disp_head = nn.Linear(d_hid, 2)  # kept at zero for checkpoint/API parity; unused in lab drift
        self.mode_head = nn.Linear(d_hid, 4)
        for head_mod in (
            self.speed_mean_head,
            self.speed_std_head,
            self.turn_mean_head,
            self.turn_std_head,
            self.res_disp_head,
        ):
            nn.init.zeros_(head_mod.weight)
            nn.init.zeros_(head_mod.bias)
        nn.init.zeros_(self.flow_drift_head[-1].weight)
        nn.init.zeros_(self.flow_drift_head[-1].bias)

        # Learnable biophysical ciliary wall interaction, Jeffery shape factor, 2.5D vertical-shear rheotaxis, & taxis
        self.wall_glide_logit = nn.Parameter(torch.tensor(-0.2))  # sigmoid(-0.2) ~ 0.45 (matches Confined-Ciliary-ABP)
        self.ciliary_scatter_raw = nn.Parameter(torch.tensor(-0.30228))  # 8 + 20*sig(-0.30228) = 16.5 deg
        self.steric_radius_raw = nn.Parameter(torch.tensor(-0.60218))  # 1.5 + 6.5*sig(-0.60218) = 3.8 um
        self.cilia_contact_raw = nn.Parameter(torch.tensor(0.0))  # 9 + 9*sig(0.0) = 13.5 um
        self.jeffery_alpha_raw = nn.Parameter(torch.tensor(-0.4))  # Bretherton shape factor alpha_Jeff in [0, 0.85)
        self.rheotaxis_kappa_raw = nn.Parameter(torch.tensor(0.03))  # Depth-averaged vertical-shear weathervane coupling
        kappa_raw_init = math.log(math.expm1(max(self.taxis_kappa_init, 1e-4)))
        self.taxis_kappa_raw = nn.Parameter(torch.tensor(kappa_raw_init, dtype=torch.float32))

        # Conditioned wall-scattering modulation, chiral curvature residual (driven by [c_phys, z_batch, z_trait]), and zero-flow gate
        self.wall_cond_head = nn.Linear(pb_dim, 2)  # (delta_glide_logit, delta_scatter_raw)
        self.chiral_turn_head = nn.Linear(pb_dim, 1)  # residual chiral turning rate (rad/step)
        self.flow_gate_head = nn.Linear(d_env, 1)
        nn.init.zeros_(self.wall_cond_head.weight)
        nn.init.zeros_(self.wall_cond_head.bias)
        nn.init.zeros_(self.chiral_turn_head.weight)
        nn.init.zeros_(self.chiral_turn_head.bias)
        nn.init.zeros_(self.flow_gate_head.weight)
        nn.init.constant_(self.flow_gate_head.bias, -1.5)

        # Dream speed & turning-volatility prior heads (fallback when neither context nor phys_spec+z_batch is supplied)
        self.dream_speed_head = nn.Sequential(
            nn.Linear(cond_dim, d_hid // 2),
            nn.GELU(),
            nn.Linear(d_hid // 2, 2),  # (base_speed_um_step, turn_scale_rad)
        )
        self.fs_dream_shift = nn.Parameter(torch.zeros(2, dtype=torch.float32))
        self.fs_wm_U = nn.Parameter(torch.zeros((d_hid, 4), dtype=torch.float32))
        self.fs_wm_V = nn.Parameter(torch.randn((d_hid, 4), dtype=torch.float32) * 0.05)
        self.fs_kin_logscale = nn.Parameter(torch.zeros(2, dtype=torch.float32))
        self.last_aux_loss: Optional[torch.Tensor] = None
        self.last_res_l2_loss: Optional[torch.Tensor] = None
        self.last_alpha_z_ctx: Optional[torch.Tensor] = None

    def reset_few_shot_adapter(self) -> None:
        with torch.no_grad():
            self.fs_dream_shift.zero_()
            self.fs_wm_U.zero_()
            self.fs_kin_logscale.zero_()

    def few_shot_parameters(self) -> list[nn.Parameter]:
        return [
            self.fs_dream_shift,
            self.fs_wm_U,
            self.fs_wm_V,
            self.fs_kin_logscale,
            self.wall_glide_logit,
            self.ciliary_scatter_raw,
            self.cilia_contact_raw,
            *list(self.flow_drift_head[-1].parameters()),
            *list(self.flow_gate_head.parameters()),
            *list(self.env_to_phys_head[-1].parameters()),
            *list(self.phys_response_net[-1].parameters()),
            *list(self.dream_speed_head[-1].parameters()),
        ]

    @property
    def kappa_rheotaxis(self) -> torch.Tensor:
        return 0.15 * torch.tanh(self.rheotaxis_kappa_raw)

    def compute_local_c_phys(
        self,
        pos_t: torch.Tensor,
        geometry: Optional[Geometry2D],
        phys_spec: Optional[PhysicalDesignSpec],
        carrier_speed_um_s: torch.Tensor,
        planar_shear_s_inv: torch.Tensor,
        cell_diam_um: Optional[Union[float, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Construct leak-free 7D local physical conditioning vector `c_phys(x)` [B, M, 7]:
          [kappa_H(x), t_norm, t_heat, t_cold, u_norm(x), eff_shear_norm(x), w_wall(x)]
        Zero missingness masks (`is_measured`) and zero arbitrary 0-imputation.
        """
        B, M, _ = pos_t.shape
        device = pos_t.device
        dtype = pos_t.dtype

        d_eff: Union[float, torch.Tensor] = (
            cell_diam_um
            if cell_diam_um is not None
            else (float(phys_spec.cell_diam_mean_um) if phys_spec is not None else DEFAULT_CELL_DIAM_UM)
        )
        h_loc = query_local_height_um(pos_t, geometry=geometry, phys_spec=phys_spec, default_height_um=UNCONFINED_HEIGHT_UM)
        kappa_h = compute_dimensionless_clearance_kappa_h(h_loc, d_cell_um=d_eff)

        if phys_spec is not None and phys_spec.temperature_c is not None:
            t_b = phys_spec.temperature_c.to(device=device, dtype=dtype)
            if t_b.shape[0] == 1 and B > 1:
                t_b = t_b.expand(B)
            temp_c = t_b.view(B, 1, 1).expand(B, M, 1)
        else:
            temp_c = torch.full((B, M, 1), float(DEFAULT_ROOM_TEMP_C), device=device, dtype=dtype)

        t_norm = (temp_c - float(DEFAULT_ROOM_TEMP_C)) / 10.0
        t_heat = F.relu((temp_c - 28.0) / 10.0)
        t_cold = F.relu((18.0 - temp_c) / 10.0)

        u_norm = (carrier_speed_um_s / 200.0).clamp(0.0, 4.0)
        d_floor = d_eff.clamp(min=4.0) if isinstance(d_eff, torch.Tensor) else max(float(d_eff), 4.0)
        vert_shear_proxy = 6.0 * carrier_speed_um_s / torch.maximum(
            h_loc, torch.as_tensor(d_floor, device=device, dtype=dtype)
        )
        eff_shear = (torch.sqrt(planar_shear_s_inv * planar_shear_s_inv + vert_shear_proxy * vert_shear_proxy + 1e-8) - 1e-4).clamp(min=0.0) / 10.0

        signed_d, _, has_geom = _signed_boundary_query(pos_t, geometry)
        cilia_l = self.cilia_contact_len_um.to(device=device, dtype=dtype).clamp(min=4.0)
        w_wall = torch.exp(-signed_d.clamp(min=0.0) / cilia_l) * has_geom

        c_phys = torch.cat([kappa_h, t_norm, t_heat, t_cold, u_norm, eff_shear, w_wall], dim=-1)
        return c_phys, h_loc

    @staticmethod
    def compute_stressor_gate(c_phys: torch.Tensor) -> torch.Tensor:
        """
        Smooth physical stressor activity gate g_stress(c_phys) in [0, 1):
        Exact 0.0 at benign unconfined room-temperature zero-shear reference
        (kappa_H == 2.0, T_env == 22 C -> t_norm == 0, eff_shear == 0), so pure planar
        geometry & cross-species controls reduce identically to Confined-Ciliary-ABP (Item 5).
        """
        dh = F.relu(2.0 - c_phys[..., 0:1])
        dt_n = c_phys[..., 1:2]
        dsh = c_phys[..., 5:6]
        s2 = dh * dh + dt_n * dt_n + dsh * dsh
        return (1.0 - torch.exp(-4.0 * s2)).clamp(0.0, 1.0)

    def evaluate_physical_modulation(
        self,
        c_phys: torch.Tensor,
        steepness_scale: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Algebraically benign-anchored physical response `g_phys(c_phys)`:
        at `c_benign = [2.0, 0, 0, 0, 0, 0, 0]`, `g_speed == 1.0`, `g_turn == 1.0`, `stall_bias == 0.0` identically.
        """
        device = c_phys.device
        dtype = c_phys.dtype
        kappa_h = c_phys[..., 0:1]

        gain = (F.softplus(self.squeeze_gain_raw.to(device=device, dtype=dtype)) + 0.5) * float(max(steepness_scale, 0.2))
        mid = 1.2 * torch.sigmoid(self.squeeze_mid_raw.to(device=device, dtype=dtype))
        floor = 0.12 * torch.sigmoid(self.squeeze_floor_raw.to(device=device, dtype=dtype))
        raw_sq = torch.sigmoid(gain * (kappa_h - mid))
        ref_sq = torch.sigmoid(gain * (2.0 - mid)).clamp(min=1e-4)
        squeeze_ratio = ((raw_sq / ref_sq).clamp(max=1.0))
        squeeze_gate = (floor + (1.0 - floor) * squeeze_ratio).clamp(min=0.015, max=1.0)
        is_unconf = (kappa_h >= 1.999).to(dtype)
        squeeze_gate = is_unconf + (1.0 - is_unconf) * squeeze_gate

        c_benign = torch.tensor([2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], device=device, dtype=dtype)
        bulk_mask = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0], device=device, dtype=dtype)
        stress_g = self.compute_stressor_gate(c_phys)
        psi = self.phys_response_net(c_phys * bulk_mask)
        psi_ref = self.phys_response_net(c_benign)
        delta_psi = (psi - psi_ref) * stress_g

        g_speed = (squeeze_gate * torch.exp(1.25 * torch.tanh(delta_psi[..., 0:1] / 1.25))).clamp(0.015, 2.5)
        g_turn = torch.exp(0.85 * torch.tanh(delta_psi[..., 1:2] / 0.85)).clamp(0.20, 3.5)
        stall_bias = 5.0 * F.relu(0.45 - kappa_h) + delta_psi[..., 2:3]
        return g_speed, g_turn, stall_bias

    def _infer_phys_spec_from_z_env(self, z_env: torch.Tensor) -> PhysicalDesignSpec:
        """Decode leak-free `(height_um, temperature_c)` from `z_env` when no explicit `phys_spec` is supplied."""
        raw = self.env_to_phys_head(z_env)
        kappa_h_hat = 2.0 * torch.sigmoid(raw[:, 0] + 2.2)
        height_hat = float(DEFAULT_CELL_DIAM_UM) * (1.0 + kappa_h_hat)
        temp_hat = float(DEFAULT_ROOM_TEMP_C) + 16.0 * torch.tanh(raw[:, 1])
        return PhysicalDesignSpec(height_um=height_hat, temperature_c=temp_hat)

    def extract_propulsion_priors_and_batch(
        self,
        positions_ctx: torch.Tensor,
        mask_ctx: torch.Tensor,
        traj_mask: Optional[torch.Tensor] = None,
        dt: float = 0.05,
        geometry: Optional[Geometry2D] = None,
        phys_spec: Optional[PhysicalDesignSpec] = None,
        z_env: Optional[torch.Tensor] = None,
        carrier_flow_speed_um_s: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Extract flow-subtracted propulsion-frame initial states AND reference-residualized 4D `z_batch`:
          Returns `(pos_0, theta_prop_0, prop_step_sp, turn_scale_debiased, omega_0_cell, z_batch)`.
          - Subtracts local carrier flow `u_bar(x) * dt` BEFORE computing swimmer propulsion speed,
            propulsion heading `theta_prop_0`, chiral signed turning rate `omega_0_cell`, and
            chiral-debiased rotational noise `turn_scale_debiased`.
          - De-confounds `z_batch` against `g_phys(c_phys_ctx)` so `z_batch` encodes strain/cargo vigor
            and chiral circling `omega_0` without stealing `c_phys` causal attribution.
        """
        B, N, T_ctx, _ = positions_ctx.shape
        device = positions_ctx.device
        dtype = positions_ctx.dtype
        eff_tmask = traj_mask if traj_mask is not None else mask_ctx.any(dim=-1)

        t_idx = torch.arange(T_ctx, device=device).view(1, 1, T_ctx).expand(B, N, T_ctx)
        masked_idx = torch.where(mask_ctx, t_idx, torch.full_like(t_idx, -1))
        last_idx = masked_idx.max(dim=-1).values.clamp(min=0)
        prev_idx = (last_idx - 1).clamp(min=0)

        batch_ar = torch.arange(B, device=device).unsqueeze(-1)
        traj_ar = torch.arange(N, device=device).unsqueeze(0)

        pos_0 = positions_ctx[batch_ar, traj_ar, last_idx]
        pos_prev = positions_ctx[batch_ar, traj_ar, prev_idx]
        has_prev = mask_ctx[batch_ar, traj_ar, prev_idx] & (last_idx > 0)

        fb_flow_step: Optional[torch.Tensor] = None
        if phys_spec is None and carrier_flow_speed_um_s is None:
            if z_env is not None and self.use_conditioning:
                with torch.no_grad():
                    fg = torch.sigmoid(self.flow_gate_head(z_env))
                    fb_flow_step = (5.0 * fg * self.flow_drift_head(z_env)).unsqueeze(1)  # [B, 1, 2]
            elif T_ctx >= 2 and (geometry is None or geometry.flow_field_grid is None):
                sm_tmp = mask_ctx[:, :, 1:] & mask_ctx[:, :, :-1] & eff_tmask.unsqueeze(-1)
                dr_tmp = torch.where(
                    sm_tmp.unsqueeze(-1),
                    positions_ctx[:, :, 1:, :] - positions_ctx[:, :, :-1, :],
                    torch.zeros_like(positions_ctx[:, :, 1:, :]),
                )
                cnt_tmp = sm_tmp.to(dtype).sum(dim=(1, 2)).clamp(min=1.0).unsqueeze(-1)
                bulk_tmp = dr_tmp.sum(dim=(1, 2)) / cnt_tmp
                use_b = (torch.norm(bulk_tmp, dim=-1, keepdim=True) > 1.2).to(dtype)
                fb_flow_step = (use_b * bulk_tmp).unsqueeze(1)

        if T_ctx >= 2:
            step_m = mask_ctx[:, :, 1:] & mask_ctx[:, :, :-1] & eff_tmask.unsqueeze(-1)
            dr_lab = torch.where(
                step_m.unsqueeze(-1),
                positions_ctx[:, :, 1:, :] - positions_ctx[:, :, :-1, :],
                torch.zeros_like(positions_ctx[:, :, 1:, :]),
            )
            # Evaluate carrier flow at step start positions [B, N*(T_ctx-1), 2]
            pos_starts = positions_ctx[:, :, :-1, :].reshape(B, N * (T_ctx - 1), 2)
            u_flow_flat, _, _, _ = evaluate_carrier_flow_field_um_s(
                pos_starts,
                geometry=geometry,
                phys_spec=phys_spec,
                carrier_flow_speed_um_s=carrier_flow_speed_um_s,
                fallback_flow_step=fb_flow_step,
                dt=dt,
            )
            flow_step_2d = u_flow_flat.view(B, N, T_ctx - 1, 2) * float(dt)
            # Estimate per-cell vertical Poiseuille layer factor alpha_z in [0.12, 1.50] when carrier flow is active
            f_norm2 = ((flow_step_2d * flow_step_2d).sum(dim=-1) * step_m.to(dtype)).sum(dim=-1, keepdim=True)
            dot_lf = ((dr_lab * flow_step_2d).sum(dim=-1) * step_m.to(dtype)).sum(dim=-1, keepdim=True)
            has_strong_flow = f_norm2 > (1.25 * 1.25 * cnt_n.clamp(min=1.0) if "cnt_n" in locals() else 4.0)
            cnt_n = step_m.to(dtype).sum(dim=-1, keepdim=True).clamp(min=1.0)
            has_strong_flow = f_norm2 > (1.25 * 1.25 * cnt_n)
            alpha_z_est = (dot_lf / f_norm2.clamp(min=1e-6)).clamp(0.12, 1.50)
            alpha_z_cell = torch.where(has_strong_flow, alpha_z_est, torch.ones_like(alpha_z_est))
            flow_step = alpha_z_cell.unsqueeze(-1) * flow_step_2d

            dr_prop = torch.where(step_m.unsqueeze(-1), dr_lab - flow_step, torch.zeros_like(dr_lab))
            slen_prop = torch.sqrt((dr_prop * dr_prop).sum(dim=-1) + 1e-12) * step_m.to(dtype)
            prop_step_sp = (slen_prop.sum(dim=-1, keepdim=True) / cnt_n).clamp(min=0.0)

            # Last valid propulsion vector for initial propulsion heading theta_prop_0
            u_last, _, _, _ = evaluate_carrier_flow_field_um_s(
                pos_prev,
                geometry=geometry,
                phys_spec=phys_spec,
                carrier_flow_speed_um_s=carrier_flow_speed_um_s,
                fallback_flow_step=fb_flow_step,
                dt=dt,
            )
            disp_last_prop = torch.where(
                has_prev.unsqueeze(-1),
                (pos_0 - pos_prev) - alpha_z_cell * u_last * float(dt),
                torch.zeros_like(pos_0),
            )
            theta_prop_0 = _safe_atan2(disp_last_prop[..., 1], disp_last_prop[..., 0])

            if T_ctx >= 3:
                th_prop = _safe_atan2(dr_prop[..., 1], dr_prop[..., 0])
                dth_raw = torch.atan2(
                    torch.sin(th_prop[:, :, 1:] - th_prop[:, :, :-1]),
                    torch.cos(th_prop[:, :, 1:] - th_prop[:, :, :-1]),
                )
                min_slen = torch.minimum(slen_prop[:, :, 1:], slen_prop[:, :, :-1])
                noise_gate = ((min_slen - 0.25) / 0.31).clamp(0.0, 1.0)
                tm = step_m[:, :, 1:] & step_m[:, :, :-1]
                dth_gated = dth_raw * noise_gate * tm.to(dtype)
                t_cnt = tm.to(dtype).sum(dim=-1, keepdim=True).clamp(min=1.0)

                omega_0_cell = (dth_gated.sum(dim=-1, keepdim=True) / t_cnt).clamp(-1.4, 1.4)
                dth_res = torch.atan2(
                    torch.sin(dth_gated - omega_0_cell),
                    torch.cos(dth_gated - omega_0_cell),
                ) * tm.to(dtype)
                active_tm = tm & (min_slen > 0.12)
                act_cnt = active_tm.to(dtype).sum(dim=-1, keepdim=True)
                rms_res = torch.sqrt(
                    ((dth_res * dth_res) * active_tm.to(dtype)).sum(dim=-1, keepdim=True) / act_cnt.clamp(min=1.0) + 1e-6
                )
                turn_scale = torch.where(
                    act_cnt > 0.5,
                    rms_res,
                    torch.full_like(prop_step_sp, self.WT_REF_TURN_SCALE_RAD),
                ).clamp(0.03, 1.35)
            else:
                omega_0_cell = torch.zeros_like(prop_step_sp)
                turn_scale = torch.full_like(prop_step_sp, self.WT_REF_TURN_SCALE_RAD)
        else:
            disp_last = torch.where(has_prev.unsqueeze(-1), pos_0 - pos_prev, torch.zeros_like(pos_0))
            theta_prop_0 = _safe_atan2(disp_last[..., 1], disp_last[..., 0])
            prop_step_sp = torch.norm(disp_last, dim=-1, keepdim=True)
            omega_0_cell = torch.zeros_like(prop_step_sp)
            turn_scale = torch.full_like(prop_step_sp, self.WT_REF_TURN_SCALE_RAD)
            alpha_z_cell = torch.ones_like(prop_step_sp)
        self.last_alpha_z_ctx = alpha_z_cell.detach()

        # Compute reference-residualized 4D z_batch = [delta_log_v, omega_0_signed, omega_0_chiral_abs, delta_log_turn]
        u0_f, _, _, sh0_f = evaluate_carrier_flow_field_um_s(pos_0, geometry=geometry, phys_spec=phys_spec, dt=dt)
        csp0 = (torch.sqrt((u0_f * u0_f).sum(dim=-1, keepdim=True) + 1e-12) - 1e-6).clamp(min=0.0)
        c_phys_0, _ = self.compute_local_c_phys(pos_0, geometry, phys_spec, csp0, sh0_f)
        # Exclude immediate wall proximity w_wall when computing bulk episode physical baseline
        c_phys_bulk = c_phys_0.clone()
        c_phys_bulk[..., 6] = 0.0
        with torch.no_grad():
            g_v_0, g_t_0, _ = self.evaluate_physical_modulation(c_phys_bulk.mean(dim=1, keepdim=True))  # [B, 1, 1]

        def _masked_med_1d(vals: torch.Tensor, m_bn: torch.Tensor, fallback: float) -> torch.Tensor:
            out = torch.full((B, 1), fallback, device=device, dtype=dtype)
            for bi in range(B):
                vb = vals[bi, m_bn[bi], 0]
                if vb.numel() > 0:
                    out[bi, 0] = vb.median()
            return out

        v_med = _masked_med_1d(prop_step_sp, eff_tmask, self.WT_REF_SPEED_STEP_UM)
        om_sig_med = _masked_med_1d(omega_0_cell, eff_tmask, 0.0)
        om_abs_med = _masked_med_1d(omega_0_cell.abs(), eff_tmask, 0.0)
        ts_med = _masked_med_1d(turn_scale, eff_tmask, self.WT_REF_TURN_SCALE_RAD)

        gv_b = g_v_0.squeeze(-1)  # [B, 1]
        gt_b = g_t_0.squeeze(-1)  # [B, 1]
        alpha_obs = torch.sigmoid((gv_b - 0.18) / 0.04)
        v_benign = alpha_obs * (v_med / gv_b.clamp(min=0.12)) + (1.0 - alpha_obs) * self.WT_REF_SPEED_STEP_UM
        delta_log_v = torch.log((v_benign + 0.05) / (self.WT_REF_SPEED_STEP_UM + 0.05)).clamp(-2.2, 1.0)
        delta_log_turn = torch.log((ts_med / gt_b.clamp(min=0.20) + 0.02) / (self.WT_REF_TURN_SCALE_RAD + 0.02)).clamp(-1.8, 1.8)

        z_batch = torch.cat([delta_log_v, om_sig_med, om_abs_med, delta_log_turn], dim=-1)
        return pos_0, theta_prop_0, prop_step_sp, turn_scale, omega_0_cell, z_batch

    @property
    def ciliary_scatter_deg(self) -> torch.Tensor:
        return 8.0 + 20.0 * torch.sigmoid(self.ciliary_scatter_raw)

    @property
    def steric_radius_um(self) -> torch.Tensor:
        return 1.5 + 6.5 * torch.sigmoid(self.steric_radius_raw)

    @property
    def cilia_contact_len_um(self) -> torch.Tensor:
        return 9.0 + 9.0 * torch.sigmoid(self.cilia_contact_raw)

    @property
    def jeffery_shape_factor(self) -> torch.Tensor:
        return 0.85 * torch.tanh(F.softplus(self.jeffery_alpha_raw))

    @property
    def kappa_taxis(self) -> torch.Tensor:
        return F.softplus(self.taxis_kappa_raw)

    def _boundary_features_at_step(
        self,
        pos: torch.Tensor,
        vel_prev: torch.Tensor,
        geometry: Optional[Geometry2D],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        signed_d, n_wall, has_geom = _signed_boundary_query(pos, geometry)
        vel_scaled = vel_prev / 100.0
        d_pos = signed_d.clamp(min=0.0)
        prox = torch.exp(-d_pos / 12.0) * has_geom
        v_norm = (vel_scaled * n_wall).sum(dim=-1, keepdim=True) * has_geom
        v_tang = torch.abs(
            vel_scaled[..., 0:1] * n_wall[..., 1:2] - vel_scaled[..., 1:2] * n_wall[..., 0:1]
        ) * has_geom
        has_g_exp = has_geom.expand(pos.shape[0], pos.shape[1], 1)
        bfeat = torch.cat([prox, v_norm, v_tang, has_g_exp], dim=-1)
        return bfeat, signed_d, n_wall, has_geom

    def _apply_ciliary_wall_interaction(
        self,
        pos_t: torch.Tensor,
        disp_raw: torch.Tensor,
        theta_next: torch.Tensor,
        geometry: Optional[Geometry2D],
        dt: float = 0.05,
        stochastic: bool = False,
        training_relaxed: bool = False,
        gen: Optional[torch.Generator] = None,
        glide_prob_override: Optional[torch.Tensor] = None,
        scatter_deg_override: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return apply_ciliary_wall_interaction(
            pos_t=pos_t,
            disp_raw=disp_raw,
            geometry=geometry,
            r_steric=self.steric_radius_um,
            ciliary_scatter_deg=(
                scatter_deg_override if scatter_deg_override is not None else self.ciliary_scatter_deg
            ),
            wall_glide_prob=(
                glide_prob_override if glide_prob_override is not None else torch.sigmoid(self.wall_glide_logit)
            ),
            dt=dt,
            stochastic=stochastic,
            training_relaxed=training_relaxed,
            gumbel_tau=0.25,
            generator=gen,
            theta_in=theta_next,
            cilia_contact_len_um=self.cilia_contact_len_um,
        )

    @staticmethod
    def _query_taxis_vector(
        pos_t: torch.Tensor,
        geometry: Optional[Geometry2D],
        taxis_field: Optional[Union[torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]],
    ) -> torch.Tensor:
        """Query local taxis guidance vector g_taxis(x, y) [B, M, 2] from Geometry2D and/or explicit hook."""
        B, M, _ = pos_t.shape
        device = pos_t.device
        dtype = pos_t.dtype

        _, g_geom = query_flow_and_taxis(pos_t, geometry)
        if taxis_field is None:
            return g_geom

        if callable(taxis_field):
            return taxis_field(pos_t).to(device=device, dtype=dtype)

        tf = taxis_field.to(device=device, dtype=dtype)
        if tf.ndim == 4:
            if geometry is not None and (geometry.sdf_bounds_xy is not None or geometry.bounds_xy is not None):
                bounds = _resolve_grid_bounds(geometry, B, device, dtype)
            else:
                bounds = infer_spatial_grid_bounds(pos_t.unsqueeze(2), geometry=geometry)
            g_arg = _sample_grid_field(tf, pos_t, bounds)
        elif tf.ndim == 1:
            g_arg = tf.view(1, 1, 2).expand(B, M, 2)
        elif tf.ndim == 2:
            if tf.shape[0] == 1 and B > 1:
                tf = tf.expand(B, 2)
            g_arg = tf.unsqueeze(1).expand(B, M, 2)
        elif tf.ndim == 3:
            if tf.shape[0] == 1 and B > 1:
                tf = tf.expand(B, -1, 2)
            g_arg = tf
        else:
            raise ValueError(f"Unsupported taxis_field tensor shape {tuple(tf.shape)}.")
        return g_arg

    def _compute_flow_advection_and_jeffery(
        self,
        pos_t: torch.Tensor,
        heading_vec: torch.Tensor,
        flow_drift: torch.Tensor,
        geometry: Optional[Geometry2D],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute spatially varying background flow advection [B, M, 2] (um/step) AND
        Jeffery vorticity-strain swimmer rotation increment dtheta_jeffery [B, M] (rad/step):
          dtheta_Jeff = 0.5 * omega_z * dt + alpha_Jeff * (p^T E p_perp) * dt
        Since flow_adv = u(x, y) * dt is already in um/step, spatial derivatives of flow_adv
        are directly dimensionless (du * dt / dx = rad/step)!
        """
        B, M, _ = pos_t.shape
        device = pos_t.device
        dtype = pos_t.dtype
        alpha_j = self.jeffery_shape_factor.to(device=device, dtype=dtype)
        px = heading_vec[..., 0]
        py = heading_vec[..., 1]

        if geometry is not None and geometry.flow_field_grid is not None:
            u_hat, _ = query_flow_and_taxis(pos_t, geometry)
            flow_mag = 5.0 * (
                torch.sqrt((flow_drift * flow_drift).sum(dim=-1, keepdim=True) + 1e-12) - 1e-6
            ).clamp(min=0.0)
            flow_adv = flow_mag * u_hat

            # Central finite-difference velocity gradient tensor on 2.5D Brinkman/Stokes flow grid
            eps_um = 2.0
            dx_vec = torch.tensor([eps_um, 0.0], device=device, dtype=dtype).view(1, 1, 2)
            dy_vec = torch.tensor([0.0, eps_um], device=device, dtype=dtype).view(1, 1, 2)
            u_xp, _ = query_flow_and_taxis(pos_t + dx_vec, geometry)
            u_xm, _ = query_flow_and_taxis(pos_t - dx_vec, geometry)
            u_yp, _ = query_flow_and_taxis(pos_t + dy_vec, geometry)
            u_ym, _ = query_flow_and_taxis(pos_t - dy_vec, geometry)

            du_dx = flow_mag * (u_xp - u_xm) / (2.0 * eps_um)
            du_dy = flow_mag * (u_yp - u_ym) / (2.0 * eps_um)
            dux_dx = du_dx[..., 0]
            duy_dx = du_dx[..., 1]
            dux_dy = du_dy[..., 0]
            duy_dy = du_dy[..., 1]

            omega_z_dt = duy_dx - dux_dy
            exx_dt = dux_dx
            eyy_dt = duy_dy
            exy_dt = 0.5 * (dux_dy + duy_dx)
            strain_term = -px * py * (exx_dt - eyy_dt) + (px * px - py * py) * exy_dt
            dtheta_jeff = (0.5 * omega_z_dt + alpha_j * strain_term).clamp(-0.65, 0.65)
            return flow_adv, dtheta_jeff

        if geometry is not None and geometry.geom_type == "channel_walls" and geometry.bounds_xy is not None:
            bxy = geometry.bounds_xy.to(device=device, dtype=dtype)
            if bxy.shape[0] == 1 and B > 1:
                bxy = bxy.expand(B, 4)
            y_mid = 0.5 * (bxy[:, 1:2] + bxy[:, 3:4])
            half_w = (0.5 * (bxy[:, 3:4] - bxy[:, 1:2])).clamp(min=1.0)
            y_rel = ((pos_t[..., 1] - y_mid) / half_w).clamp(-1.0, 1.0)
            poiseuille = (1.5 * (1.0 - y_rel * y_rel)).clamp(min=0.0).unsqueeze(-1)
            u_mean_step = 5.0 * flow_drift
            flow_adv = poiseuille * u_mean_step

            dux_dy_dt = -3.0 * u_mean_step[..., 0] * y_rel / half_w
            omega_z_dt = -dux_dy_dt
            exy_dt = 0.5 * dux_dy_dt
            dtheta_jeff = (0.5 * omega_z_dt + alpha_j * (px * px - py * py) * exy_dt).clamp(-0.65, 0.65)
            return flow_adv, dtheta_jeff

        if (
            geometry is not None
            and geometry.geom_type == "mixed_analytical"
            and geometry.geom_type_ids is not None
            and geometry.bounds_xy is not None
        ):
            gids = geometry.geom_type_ids.to(device=device, dtype=torch.long)
            if gids.shape[0] == 1 and B > 1:
                gids = gids.expand(B)
            bxy = geometry.bounds_xy.to(device=device, dtype=dtype)
            if bxy.shape[0] == 1 and B > 1:
                bxy = bxy.expand(B, 4)
            y_mid = 0.5 * (bxy[:, 1:2] + bxy[:, 3:4])
            half_w = (0.5 * (bxy[:, 3:4] - bxy[:, 1:2])).clamp(min=1.0)
            y_rel = ((pos_t[..., 1] - y_mid) / half_w).clamp(-1.0, 1.0)
            poiseuille = (1.5 * (1.0 - y_rel * y_rel)).clamp(min=0.0).unsqueeze(-1)
            u_mean_step = 5.0 * flow_drift
            is_chan = (gids == 1).view(B, 1, 1)
            flow_adv = torch.where(is_chan, poiseuille * u_mean_step, u_mean_step)

            dux_dy_dt = -3.0 * u_mean_step[..., 0] * y_rel / half_w
            omega_z_dt = -dux_dy_dt
            exy_dt = 0.5 * dux_dy_dt
            dtheta_chan = (0.5 * omega_z_dt + alpha_j * (px * px - py * py) * exy_dt).clamp(-0.65, 0.65)
            dtheta_jeff = torch.where(is_chan.squeeze(-1), dtheta_chan, torch.zeros_like(dtheta_chan))
            return flow_adv, dtheta_jeff

        return 5.0 * flow_drift, torch.zeros((B, M), device=device, dtype=dtype)

    def _rollout_loop(
        self,
        pos_0: torch.Tensor,
        base_speed_0: torch.Tensor,
        turn_scale_0: torch.Tensor,
        theta_0: torch.Tensor,
        mode_probs_0: torch.Tensor,
        h_0: torch.Tensor,
        z_env: Optional[torch.Tensor],
        z_trait: torch.Tensor,
        geometry: Optional[Geometry2D],
        horizon_steps: int,
        dt: float,
        stochastic: bool = False,
        training_relaxed: bool = False,
        seed: Optional[int] = None,
        taxis_field: Optional[Union[torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]] = None,
        carrier_flow_speed_um_s: Optional[float] = None,
        phys_spec: Optional[PhysicalDesignSpec] = None,
        z_batch: Optional[torch.Tensor] = None,
        omega_0_chiral: Optional[torch.Tensor] = None,
        base_is_benign_intrinsic: Union[bool, torch.Tensor] = False,
        alpha_z: Optional[torch.Tensor] = None,
        cell_diam_um: Optional[Union[float, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Grey-Box Mechanistic-Skeleton + Zero-Init L2-Regularized Neural Residual rollout:
          - Separates carrier flow advection `flow_adv` from swimmer propulsion heading `theta_t`.
          - Applies 2D planar Jeffery torque + 2.5D depth-averaged vertical-shear weathervane torque.
          - Modulates speed & stall dynamically via `g_phys(c_phys(pos_t))` (supporting variable-depth chips).
          - Regularizes zero-init neural residuals `Delta eta` with L2 norm to preserve near-wall ciliary PDFs.
        """
        B, M, _ = pos_0.shape
        device = pos_0.device
        dtype = pos_0.dtype

        gen: Optional[torch.Generator] = None
        if stochastic and seed is not None:
            gen = torch.Generator(device=device)
            gen.manual_seed(int(seed))

        z_batch_use = (
            z_batch.to(device=device, dtype=dtype)
            if z_batch is not None
            else torch.zeros((B, self.Z_BATCH_DIM), device=device, dtype=dtype)
        )
        if z_batch_use.shape[0] == 1 and B > 1:
            z_batch_use = z_batch_use.expand(B, -1)
        z_batch_exp = z_batch_use.unsqueeze(1).expand(B, M, self.Z_BATCH_DIM)

        # Strict A5 physical isolation: unconditioned world model receives ZERO target physical spec / carrier flow!
        eff_phys_spec = phys_spec if self.use_conditioning else None
        eff_carrier_sp_arg = carrier_flow_speed_um_s if self.use_conditioning else 0.0
        if self.use_conditioning and z_env is not None:
            flow_gate = torch.sigmoid(self.flow_gate_head(z_env))  # [B, 1]
            flow_drift_fallback = 5.0 * (flow_gate * self.flow_drift_head(z_env)).unsqueeze(1)  # [B, 1, 2] um/step
            if eff_phys_spec is None:
                eff_phys_spec = self._infer_phys_spec_from_z_env(z_env)
        else:
            flow_drift_fallback = torch.zeros((B, 1, 2), device=device, dtype=dtype)

        steep_scale = float(eff_phys_spec.squeeze_steepness_scale) if eff_phys_spec is not None else 1.0
        crowd_scale = float(eff_phys_spec.crowding_density_scale) if eff_phys_spec is not None else 0.0
        if eff_phys_spec is not None and isinstance(eff_phys_spec.sedimentation_eta, torch.Tensor):
            sed_eta_t = eff_phys_spec.sedimentation_eta.to(device=device, dtype=dtype).view(-1, 1, 1).clamp(0.0, 1.0)
            if sed_eta_t.shape[0] == 1 and B > 1:
                sed_eta_t = sed_eta_t.expand(B, 1, 1)
            sed_speed_factor: Union[float, torch.Tensor] = (1.0 - 0.52 * sed_eta_t).clamp(min=0.20)
        else:
            sed_eta = float(eff_phys_spec.sedimentation_eta) if eff_phys_spec is not None else 0.0
            sed_speed_factor = max(0.20, 1.0 - 0.52 * min(max(sed_eta, 0.0), 1.0))

        if eff_phys_spec is not None and isinstance(eff_phys_spec.eyespot_occlusion_eta, torch.Tensor):
            occ_t = eff_phys_spec.eyespot_occlusion_eta.to(device=device, dtype=dtype).view(-1, 1).clamp(0.0, 1.0)
            if occ_t.shape[0] == 1 and B > 1:
                occ_t = occ_t.expand(B, 1)
            photo_gain_factor: Union[float, torch.Tensor] = (1.0 - occ_t).clamp(min=0.0)
        else:
            photo_occ = float(eff_phys_spec.eyespot_occlusion_eta) if eff_phys_spec is not None else 0.0
            photo_gain_factor = max(0.0, 1.0 - min(max(photo_occ, 0.0), 1.0))

        alpha_z_t = (
            alpha_z.to(device=device, dtype=dtype).view(B, M, 1)
            if alpha_z is not None
            else torch.ones((B, M, 1), device=device, dtype=dtype)
        )
        fs_sp_mult = torch.exp(self.fs_kin_logscale[0].to(device=device, dtype=dtype).clamp(-0.8, 0.8))
        fs_ts_mult = torch.exp(self.fs_kin_logscale[1].to(device=device, dtype=dtype).clamp(-0.8, 0.8))
        fs_u = self.fs_wm_U.to(device=device, dtype=dtype)
        fs_v = self.fs_wm_V.to(device=device, dtype=dtype)

        if omega_0_chiral is not None:
            base_chiral_step = omega_0_chiral.to(device=device, dtype=dtype).squeeze(-1)
        else:
            base_chiral_step = z_batch_exp[..., 1]

        # Reference step-0 physical factor so uniform-depth same-video rollouts preserve exact context speed
        u0_vel, _, _, sh0 = evaluate_carrier_flow_field_um_s(
            pos_0,
            geometry=geometry,
            phys_spec=eff_phys_spec,
            carrier_flow_speed_um_s=eff_carrier_sp_arg,
            fallback_flow_step=(flow_drift_fallback if (phys_spec is None and self.use_conditioning) else None),
            dt=dt,
        )
        u0_vel = alpha_z_t * u0_vel
        csp0 = (torch.sqrt((u0_vel * u0_vel).sum(dim=-1, keepdim=True) + 1e-12) - 1e-6).clamp(min=0.0)
        c_phys_0, _ = self.compute_local_c_phys(pos_0, geometry, eff_phys_spec, csp0, sh0, cell_diam_um=cell_diam_um)
        if not self.use_conditioning:
            g_speed_ref = torch.ones((B, M, 1), device=device, dtype=dtype)
            g_turn_ref = torch.ones((B, M, 1), device=device, dtype=dtype)
        elif isinstance(base_is_benign_intrinsic, torch.Tensor):
            benign_m = base_is_benign_intrinsic.to(device=device, dtype=dtype).view(B, 1, 1)
            g_s0, g_t0, _ = self.evaluate_physical_modulation(c_phys_0, steepness_scale=steep_scale)
            g_speed_ref = benign_m * 1.0 + (1.0 - benign_m) * g_s0.clamp(min=0.04)
            g_turn_ref = benign_m * 1.0 + (1.0 - benign_m) * g_t0.clamp(min=0.20)
        elif base_is_benign_intrinsic:
            g_speed_ref = torch.ones((B, M, 1), device=device, dtype=dtype)
            g_turn_ref = torch.ones((B, M, 1), device=device, dtype=dtype)
        else:
            g_speed_ref, g_turn_ref, _ = self.evaluate_physical_modulation(c_phys_0, steepness_scale=steep_scale)
            g_speed_ref = g_speed_ref.clamp(min=0.04)
            g_turn_ref = g_turn_ref.clamp(min=0.20)

        pos_t = pos_0
        theta_t = theta_0
        speed_prev = base_speed_0
        mode_probs_t = mode_probs_0
        h_t = h_0.reshape(B * M, self.d_hid)
        cum_turn_var = torch.zeros((B, M, 1), device=device, dtype=dtype)
        kappa_taxis = self.kappa_taxis.to(device=device, dtype=dtype)
        alpha_j = self.jeffery_shape_factor.to(device=device, dtype=dtype)
        kappa_rheo = self.kappa_rheotaxis.to(device=device, dtype=dtype)

        pred_positions_list = []
        pred_disp_mean_list = []
        pred_disp_std_list = []
        pred_mode_logits_list = []
        res_l2_accum = torch.zeros((), device=device, dtype=dtype)

        for _ in range(horizon_steps):
            heading_vec = torch.stack([torch.cos(theta_t), torch.sin(theta_t)], dim=-1)
            vel_prev = (speed_prev * heading_vec) / max(dt, 1e-4)
            bfeat, _, _, _ = self._boundary_features_at_step(pos_t, vel_prev, geometry)

            u_vel_2d_um_s, omega_z_s, strain_2d_s, planar_shear_s = evaluate_carrier_flow_field_um_s(
                pos_t,
                geometry=geometry,
                phys_spec=eff_phys_spec,
                carrier_flow_speed_um_s=eff_carrier_sp_arg,
                fallback_flow_step=(flow_drift_fallback if (phys_spec is None and self.use_conditioning) else None),
                dt=dt,
            )
            u_vel_um_s = alpha_z_t * u_vel_2d_um_s
            flow_adv = u_vel_um_s * float(dt)
            carrier_sp = (torch.sqrt((u_vel_um_s * u_vel_um_s).sum(dim=-1, keepdim=True) + 1e-12) - 1e-6).clamp(min=0.0)
            c_phys_t, h_loc = self.compute_local_c_phys(
                pos_t, geometry, eff_phys_spec, carrier_sp, planar_shear_s, cell_diam_um=cell_diam_um
            )
            stress_gate_t = self.compute_stressor_gate(c_phys_t) if self.use_conditioning else torch.zeros_like(carrier_sp)

            if self.use_conditioning:
                g_speed_t, g_turn_t, stall_bias_t = self.evaluate_physical_modulation(
                    c_phys_t, steepness_scale=steep_scale
                )
                phys_speed_ratio = (g_speed_t / g_speed_ref).clamp(0.015, 4.0)
                phys_turn_ratio = (g_turn_t / g_turn_ref).clamp(0.20, 4.0)
                pb_in = torch.cat([c_phys_t, z_batch_exp, z_trait], dim=-1)
                film_tot = self.phys_batch_film(pb_in) * stress_gate_t
                wall_mod = 0.25 * torch.tanh(self.wall_cond_head(pb_in)) * stress_gate_t
                glide_prob_cond = torch.sigmoid(self.wall_glide_logit + wall_mod[..., 0:1])
                scatter_deg_cond = 8.0 + 20.0 * torch.sigmoid(self.ciliary_scatter_raw + wall_mod[..., 1:2])
                chiral_res = (0.08 * torch.tanh(self.chiral_turn_head(pb_in)) * stress_gate_t).squeeze(-1)
            else:
                phys_speed_ratio = torch.ones((B, M, 1), device=device, dtype=dtype)
                phys_turn_ratio = torch.ones((B, M, 1), device=device, dtype=dtype)
                stall_bias_t = torch.zeros((B, M, 1), device=device, dtype=dtype)
                film_tot = torch.zeros((B, M, self.d_hid * 4), device=device, dtype=dtype)
                wall_mod = torch.zeros((B, M, 2), device=device, dtype=dtype)
                glide_prob_cond = None
                scatter_deg_cond = None
                chiral_res = torch.zeros((B, M), device=device, dtype=dtype)
            chiral_step = base_chiral_step + chiral_res
            wall_mod_l2 = (wall_mod * wall_mod).mean() + (chiral_res * chiral_res).mean() + 0.05 * (film_tot * film_tot).mean()

            gamma_in, beta_in, gamma_h, beta_h = film_tot.chunk(4, dim=-1)
            step_in = torch.cat([speed_prev / 5.0, heading_vec, mode_probs_t, bfeat, c_phys_t], dim=-1)
            in_proj = self.step_in_proj(step_in).reshape(B * M, self.d_hid)
            in_mod = (1.0 + gamma_in.reshape(B * M, self.d_hid)) * in_proj + beta_in.reshape(B * M, self.d_hid)

            h_t = self.gru_cell(in_mod, h_t)
            h_mod_base = self.out_norm(
                (1.0 + gamma_h.reshape(B * M, self.d_hid)) * h_t + beta_h.reshape(B * M, self.d_hid)
            ).reshape(B, M, self.d_hid)
            fs_delta_h = torch.matmul(torch.matmul(h_mod_base, fs_v), fs_u.T)
            h_mod = h_mod_base + fs_delta_h

            raw_mode_logits = self.mode_head(h_mod)
            stall_boost = torch.cat(
                [torch.zeros((B, M, 3), device=device, dtype=dtype), stall_bias_t],
                dim=-1,
            )
            mode_logits = raw_mode_logits + stall_boost
            mode_probs_next = F.softmax(mode_logits, dim=-1)

            # Stressor-gated zero-init L2-regularized SO(2)-invariant neural residuals around Confined-Ciliary-ABP
            # (Few-shot pilot LoRA delta `fs_u_proj` & `fs_delta_h` are identically 0 zero-shot, and calibrate novel-species dynamics when adapted)
            fs_u_proj = torch.matmul(h_mod_base, fs_u)
            base_v_raw = self.speed_mean_head(h_mod_base)
            fs_v_diff = (self.speed_mean_head(h_mod) - base_v_raw) + fs_u_proj[..., 0:1]
            delta_log_v = 0.18 * torch.tanh(base_v_raw) * stress_gate_t + 0.35 * torch.tanh(fs_v_diff)
            delta_dtheta = torch.zeros_like(theta_t)
            base_t_raw = self.turn_std_head(h_mod_base)
            fs_t_diff = (self.turn_std_head(h_mod) - base_t_raw) + fs_u_proj[..., 1:2]
            delta_log_turn = (0.18 * torch.tanh(base_t_raw) * stress_gate_t + 0.35 * torch.tanh(fs_t_diff)).squeeze(-1)
            res_l2_accum = res_l2_accum + (
                (delta_log_v * delta_log_v).mean()
                + (delta_dtheta * delta_dtheta).mean()
                + (delta_log_turn * delta_log_turn).mean()
                + wall_mod_l2
            )

            active_speed_mu = (
                base_speed_0 * phys_speed_ratio * torch.exp(delta_log_v) * (fs_sp_mult * sed_speed_factor)
            ).clamp(min=0.0)
            speed_std = (
                (0.03 + 0.06 * torch.sigmoid(self.speed_std_head(h_mod))) * active_speed_mu + 0.02
            ).clamp(max=4.0)

            # Singularity-free directed taxis steering torque on propulsion heading (attenuated by eyespot occlusion)
            g_t = self._query_taxis_vector(pos_t, geometry, taxis_field=taxis_field)
            g_norm2 = (g_t * g_t).sum(dim=-1)
            active = g_norm2 > 1e-10
            g_norm = torch.sqrt(g_norm2.clamp(min=1e-12))
            g_unit = g_t / g_norm.unsqueeze(-1)
            e_x = heading_vec[..., 0]
            e_y = heading_vec[..., 1]
            cross = e_x * g_unit[..., 1] - e_y * g_unit[..., 0]
            dot = e_x * g_unit[..., 0] + e_y * g_unit[..., 1]
            safe_cross = torch.where(active, cross, torch.zeros_like(cross))
            safe_dot = torch.where(active, dot, torch.ones_like(dot))
            taxis_gain = (1.0 - torch.exp(-kappa_taxis * (5.0 * max(dt, 1e-4)))) * photo_gain_factor
            dtheta_taxis = taxis_gain * torch.atan2(safe_cross, safe_dot) * active.to(dtype) * g_norm.clamp(0.0, 1.0)

            # 2D planar Jeffery torque + 2.5D depth-averaged vertical-shear weathervane torque on propulsion heading
            strain_term = -e_x * e_y * strain_2d_s[..., 0] + (e_x * e_x - e_y * e_y) * strain_2d_s[..., 1]
            dtheta_jeff_2d = (0.5 * omega_z_s + alpha_j * strain_term) * float(dt)
            has_flow = carrier_sp.squeeze(-1) > 1e-2
            theta_flow = _safe_atan2(u_vel_um_s[..., 1], u_vel_um_s[..., 0])
            vert_shear_dt = (6.0 * carrier_sp.squeeze(-1) * float(dt)) / h_loc.squeeze(-1).clamp(min=DEFAULT_CELL_DIAM_UM)
            dtheta_vert_rheo = torch.where(
                has_flow,
                kappa_rheo * vert_shear_dt * torch.sin(theta_t - theta_flow),
                torch.zeros_like(theta_t),
            )
            dtheta_flow = (dtheta_jeff_2d + dtheta_vert_rheo).clamp(-0.65, 0.65)

            dtheta_mu = delta_dtheta + chiral_step + dtheta_taxis + dtheta_flow
            eff_turn_std = (
                turn_scale_0.squeeze(-1) * phys_turn_ratio.squeeze(-1) * torch.exp(delta_log_turn) * fs_ts_mult
            ).clamp(0.015, 1.45)

            crowd_disp = torch.zeros_like(flow_adv)
            if crowd_scale > 0.0 and M >= 2:
                d_cut = 1.35 * (
                    cell_diam_um.to(device=device, dtype=dtype)
                    if isinstance(cell_diam_um, torch.Tensor)
                    else float(cell_diam_um if cell_diam_um is not None else DEFAULT_CELL_DIAM_UM)
                )
                diff_ij = pos_t.unsqueeze(2) - pos_t.unsqueeze(1)  # [B, M, M, 2]
                dist_ij = torch.sqrt((diff_ij * diff_ij).sum(dim=-1, keepdim=True) + 1e-6)
                eye_m = torch.eye(M, device=device, dtype=torch.bool).view(1, M, M, 1)
                overlap = F.relu(d_cut - dist_ij) * (~eye_m).to(dtype)
                repulse = (overlap / dist_ij.clamp(min=0.5)) * diff_ij
                crowd_disp = (0.35 * crowd_scale * repulse.sum(dim=2)).clamp(-3.5, 3.5)
                # Steric crowding inside narrow throats also damps forward propulsion via local neighbour count
                n_crowd = (overlap > 0.0).to(dtype).sum(dim=2)
                active_speed_mu = active_speed_mu / (1.0 + 0.45 * crowd_scale * n_crowd)

            if stochastic:
                step_speed = active_speed_mu
                eps_th = torch.randn(theta_t.shape, device=device, dtype=dtype, generator=gen)
                theta_cand = theta_t + dtheta_mu + eff_turn_std * eps_th
                dir_cand = torch.stack([torch.cos(theta_cand), torch.sin(theta_cand)], dim=-1)
                disp_prop = step_speed * dir_cand

                disp_final, theta_next = apply_ciliary_wall_interaction(
                    pos_t=pos_t,
                    disp_raw=disp_prop,
                    geometry=geometry,
                    r_steric=self.steric_radius_um,
                    ciliary_scatter_deg=(
                        scatter_deg_cond if scatter_deg_cond is not None else self.ciliary_scatter_deg
                    ),
                    wall_glide_prob=(
                        glide_prob_cond if glide_prob_cond is not None else torch.sigmoid(self.wall_glide_logit)
                    ),
                    dt=dt,
                    stochastic=True,
                    training_relaxed=training_relaxed,
                    gumbel_tau=0.25,
                    generator=gen,
                    theta_in=theta_cand,
                    cilia_contact_len_um=self.cilia_contact_len_um,
                    flow_adv=flow_adv + crowd_disp,
                )
            else:
                cum_turn_var = (cum_turn_var + (eff_turn_std ** 2).unsqueeze(-1)).clamp(max=8.0)
                ang_decay = torch.exp(-0.5 * cum_turn_var)
                step_speed = active_speed_mu * ang_decay
                theta_cand = theta_t + dtheta_mu
                dir_cand = torch.stack([torch.cos(theta_cand), torch.sin(theta_cand)], dim=-1)
                disp_prop = step_speed * dir_cand
                disp_final, theta_next = apply_ciliary_wall_interaction(
                    pos_t=pos_t,
                    disp_raw=disp_prop,
                    geometry=geometry,
                    r_steric=self.steric_radius_um,
                    ciliary_scatter_deg=(
                        scatter_deg_cond if scatter_deg_cond is not None else self.ciliary_scatter_deg
                    ),
                    wall_glide_prob=(
                        glide_prob_cond if glide_prob_cond is not None else torch.sigmoid(self.wall_glide_logit)
                    ),
                    dt=dt,
                    stochastic=False,
                    training_relaxed=False,
                    gumbel_tau=0.25,
                    generator=None,
                    theta_in=theta_cand,
                    cilia_contact_len_um=self.cilia_contact_len_um,
                    flow_adv=flow_adv + crowd_disp,
                )
            mode_feed = mode_probs_next

            diff_spread = active_speed_mu * torch.sqrt((1.0 - torch.exp(-cum_turn_var.clamp(min=1e-4))).clamp(min=1e-4))
            lat_std = (active_speed_mu * eff_turn_std.unsqueeze(-1) + diff_spread).clamp(min=0.05)
            disp_std_x = torch.sqrt(
                (speed_std * torch.cos(theta_next).unsqueeze(-1)) ** 2
                + (lat_std * torch.sin(theta_next).unsqueeze(-1)) ** 2
                + 0.05 ** 2
            )
            disp_std_y = torch.sqrt(
                (speed_std * torch.sin(theta_next).unsqueeze(-1)) ** 2
                + (lat_std * torch.cos(theta_next).unsqueeze(-1)) ** 2
                + 0.05 ** 2
            )
            disp_std = torch.cat([disp_std_x, disp_std_y], dim=-1)

            pos_next = pos_t + disp_final

            pred_positions_list.append(pos_next)
            pred_disp_mean_list.append(disp_final)
            pred_disp_std_list.append(disp_std)
            pred_mode_logits_list.append(mode_logits)

            pos_t = pos_next
            theta_t = theta_next
            disp_prop_actual = disp_final - flow_adv
            speed_prev = torch.sqrt((disp_prop_actual * disp_prop_actual).sum(dim=-1, keepdim=True) + 1e-8)
            mode_probs_t = mode_feed

        self.last_res_l2_loss = res_l2_accum / float(max(horizon_steps, 1))
        pred_positions = torch.stack(pred_positions_list, dim=2)
        pred_disp_mean = torch.stack(pred_disp_mean_list, dim=2)
        pred_disp_std = torch.stack(pred_disp_std_list, dim=2)
        pred_mode_logits = torch.stack(pred_mode_logits_list, dim=2)
        return pred_positions, pred_disp_mean, pred_disp_std, pred_mode_logits

    def _compute_delivery_metrics_from_samples(
        self,
        pos_0: torch.Tensor,
        sampled_positions: torch.Tensor,
        sampled_mode_logits: torch.Tensor,
        geometry: Optional[Geometry2D],
        dt: float = 0.05,
        valid_traj_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute spatial_density, passage_rate, and trapping_rate across K stochastic
        trajectory realizations [B, K, M, H, 2] (supporting target_exit_masks & sdf_mask).
        """
        B, K, M, H, _ = sampled_positions.shape
        device = sampled_positions.device
        dtype = sampled_positions.dtype

        flat_pos = sampled_positions.reshape(B, K * M, H, 2)
        if valid_traj_mask is not None:
            km_mask = valid_traj_mask.unsqueeze(1).expand(B, K, M).reshape(B, K * M)
            valid_frames = km_mask.unsqueeze(-1).expand(B, K * M, H)
        else:
            km_mask = None
            valid_frames = None

        bounds = infer_spatial_grid_bounds(flat_pos, geometry=geometry, valid_mask=valid_frames)
        spatial_density = compute_soft_spatial_density(
            flat_pos, bounds, grid_size=self.grid_size, valid_mask=valid_frames
        )

        k_25 = max(1, H // 4)
        mode_probs = F.softmax(sampled_mode_logits.reshape(B, K * M, H, 4), dim=-1)
        mean_stall = mode_probs[:, :, -k_25:, 3].mean(dim=-1)

        k_05s = min(max(1, int(round(0.5 / max(dt, 1e-4)))), H)
        pos0_km = pos_0.unsqueeze(1).expand(B, K, M, 2).reshape(B, K * M, 1, 2)
        all_pos = torch.cat([pos0_km, flat_pos], dim=2)
        net_disp_05s = torch.norm(all_pos[:, :, -1, :] - all_pos[:, :, -(k_05s + 1), :], dim=-1)
        trapped = (mean_stall > 0.5) | (net_disp_05s < 5.0)

        if geometry is not None and geometry.target_exit_masks:
            flat_pts = flat_pos.reshape(B, K * M * H, 2)
            has_grid_b = (geometry.sdf_bounds_xy is not None) or (geometry.bounds_xy is not None)
            ex_bounds = _resolve_grid_bounds(geometry, B, device, dtype) if has_grid_b else bounds
            reached = torch.zeros((B, K * M), device=device, dtype=torch.bool)
            for ex_t in geometry.target_exit_masks.values():
                ex_dev = ex_t.to(device=device, dtype=dtype)
                if ex_dev.shape[0] == 1 and B > 1:
                    ex_dev = ex_dev.expand(B, *ex_dev.shape[1:])
                if ex_dev.ndim == 4:
                    hits = (_sample_grid_field(ex_dev, flat_pts, ex_bounds)[..., 0].view(B, K * M, H) > 0.5).any(dim=-1)
                    reached |= hits
                elif ex_dev.ndim == 2 and ex_dev.shape[1] == 4:
                    bx0, by0, bx1, by1 = (
                        ex_dev[:, 0:1, None],
                        ex_dev[:, 1:2, None],
                        ex_dev[:, 2:3, None],
                        ex_dev[:, 3:4, None],
                    )
                    hits = (
                        (flat_pos[..., 0] >= bx0)
                        & (flat_pos[..., 0] <= bx1)
                        & (flat_pos[..., 1] >= by0)
                        & (flat_pos[..., 1] <= by1)
                    ).any(dim=-1)
                    reached |= hits
            passed = reached & (~trapped)
        elif geometry is not None and geometry.geom_type == "channel_walls" and geometry.bounds_xy is not None:
            bxy = geometry.bounds_xy.to(device=device, dtype=dtype)
            if bxy.shape[0] == 1 and B > 1:
                bxy = bxy.expand(B, 4)
            x_thresh = (bxy[:, 0] + 0.75 * (bxy[:, 2] - bxy[:, 0])).view(B, 1, 1)
            reached = (flat_pos[:, :, :, 0] >= x_thresh).any(dim=-1)
            passed = reached & (~trapped)
        elif geometry is not None and geometry.geom_type == "mixed_analytical" and geometry.geom_type_ids is not None:
            gids = geometry.geom_type_ids.to(device=device, dtype=torch.long)
            if gids.shape[0] == 1 and B > 1:
                gids = gids.expand(B)
            bxy = (
                geometry.bounds_xy.to(device=device, dtype=dtype)
                if geometry.bounds_xy is not None
                else torch.zeros((B, 4), device=device, dtype=dtype)
            )
            if bxy.shape[0] == 1 and B > 1:
                bxy = bxy.expand(B, 4)
            ca = (
                geometry.center_axes.to(device=device, dtype=dtype)
                if geometry.center_axes is not None
                else torch.zeros((B, 4), device=device, dtype=dtype)
            )
            if ca.shape[0] == 1 and B > 1:
                ca = ca.expand(B, 4)

            x_thresh = (bxy[:, 0] + 0.75 * (bxy[:, 2] - bxy[:, 0])).view(B, 1, 1)
            reached_chan = (flat_pos[:, :, :, 0] >= x_thresh).any(dim=-1)

            ref_start = flat_pos[:, :, 0, :] if H >= 2 else pos0_km.squeeze(2)
            net_radial = torch.norm(flat_pos[:, :, -1, :] - ref_start, dim=-1)
            l_ell = torch.minimum(ca[:, 2], ca[:, 3]).clamp(min=1.0).unsqueeze(-1)
            l_none = torch.full((B, 1), 50.0, device=device, dtype=dtype)
            l_ref = torch.where((gids >= 2).unsqueeze(-1), l_ell, l_none)
            reached_rad = net_radial >= (0.35 * l_ref)

            reached = torch.where((gids == 1).unsqueeze(-1), reached_chan, reached_rad)
            passed = reached & (~trapped)
        else:
            ref_start = flat_pos[:, :, 0, :] if H >= 2 else pos0_km.squeeze(2)
            net_radial = torch.norm(flat_pos[:, :, -1, :] - ref_start, dim=-1)
            if (
                geometry is not None
                and geometry.geom_type in ("circular_chamber", "elliptical_chamber")
                and geometry.center_axes is not None
            ):
                ca = geometry.center_axes.to(device=device, dtype=dtype)
                if ca.shape[0] == 1 and B > 1:
                    ca = ca.expand(B, 4)
                l_ref = torch.minimum(ca[:, 2], ca[:, 3]).clamp(min=1.0).unsqueeze(-1)
            elif geometry is not None and geometry.geom_type == "sdf_mask":
                l_ref = (0.25 * torch.minimum(bounds[:, 2] - bounds[:, 0], bounds[:, 3] - bounds[:, 1])).clamp(min=1.0).unsqueeze(-1)
            else:
                l_ref = torch.full((B, 1), 50.0, device=device, dtype=dtype)
            passed = (net_radial >= (0.35 * l_ref)) & (~trapped)

        if km_mask is not None:
            v_f = km_mask.to(dtype)
            denom = v_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
            trapping_rate = (trapped.to(dtype) * v_f).sum(dim=-1, keepdim=True) / denom
            passage_rate = (passed.to(dtype) * v_f).sum(dim=-1, keepdim=True) / denom
        else:
            trapping_rate = trapped.to(dtype).mean(dim=-1, keepdim=True)
            passage_rate = passed.to(dtype).mean(dim=-1, keepdim=True)

        return spatial_density, passage_rate, trapping_rate

    @staticmethod
    def _extract_context_polar_priors(
        positions_ctx: torch.Tensor,
        mask_ctx: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract causal context end state (pos_0, theta_0, recent mean step speed, recent turn scale)."""
        B, N, T_ctx, _ = positions_ctx.shape
        device = positions_ctx.device
        dtype = positions_ctx.dtype

        t_idx = torch.arange(T_ctx, device=device).view(1, 1, T_ctx).expand(B, N, T_ctx)
        masked_idx = torch.where(mask_ctx, t_idx, torch.full_like(t_idx, -1))
        last_idx = masked_idx.max(dim=-1).values.clamp(min=0)
        prev_idx = (last_idx - 1).clamp(min=0)

        batch_ar = torch.arange(B, device=device).unsqueeze(-1)
        traj_ar = torch.arange(N, device=device).unsqueeze(0)

        pos_0 = positions_ctx[batch_ar, traj_ar, last_idx]
        pos_prev = positions_ctx[batch_ar, traj_ar, prev_idx]
        has_prev = mask_ctx[batch_ar, traj_ar, prev_idx] & (last_idx > 0)
        disp_last = torch.where(has_prev.unsqueeze(-1), pos_0 - pos_prev, torch.zeros_like(pos_0))
        theta_0 = _safe_atan2(disp_last[..., 1], disp_last[..., 0])

        if T_ctx >= 2:
            step_m = mask_ctx[:, :, 1:] & mask_ctx[:, :, :-1]
            dr = torch.where(
                step_m.unsqueeze(-1),
                positions_ctx[:, :, 1:, :] - positions_ctx[:, :, :-1, :],
                torch.zeros_like(positions_ctx[:, :, 1:, :]),
            )
            slen = torch.sqrt((dr * dr).sum(dim=-1) + 1e-12) * step_m.to(dtype)
            cnt = step_m.to(dtype).sum(dim=-1, keepdim=True).clamp(min=1.0)
            mean_step_sp = (slen.sum(dim=-1, keepdim=True) / cnt).clamp(min=0.0)

            if T_ctx >= 3:
                th = _safe_atan2(dr[..., 1], dr[..., 0])
                tm = step_m[:, :, 1:] & step_m[:, :, :-1] & (slen[:, :, 1:] > 0.10) & (slen[:, :, :-1] > 0.10)
                dth = torch.atan2(torch.sin(th[:, :, 1:] - th[:, :, :-1]), torch.cos(th[:, :, 1:] - th[:, :, :-1]))
                t_cnt = tm.to(dtype).sum(dim=-1, keepdim=True)
                rms_dth = torch.sqrt(((dth * dth) * tm.to(dtype)).sum(dim=-1, keepdim=True) / t_cnt.clamp(min=1.0) + 1e-6)
                turn_scale = torch.where(
                    t_cnt > 0.5,
                    rms_dth,
                    torch.full_like(mean_step_sp, 0.22),
                ).clamp(0.02, 1.0)
            else:
                turn_scale = torch.full_like(mean_step_sp, 0.22)
        else:
            mean_step_sp = torch.norm(disp_last, dim=-1, keepdim=True)
            turn_scale = torch.full_like(mean_step_sp, 0.22)

        return pos_0, theta_0, mean_step_sp, turn_scale

    def extract_source_benign_priors(
        self,
        positions_ctx: torch.Tensor,
        mask_ctx: torch.Tensor,
        z_trait: torch.Tensor,
        traj_mask: Optional[torch.Tensor] = None,
        dt: float = 0.05,
        geometry: Optional[Geometry2D] = None,
        phys_spec: Optional[PhysicalDesignSpec] = None,
        z_env: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        De-modulate source episode `A` trajectories into benign-equivalent per-cell propulsion priors:
          Returns `(z_batch_A, v_benign_cells_A, ts_benign_cells_A, omega_0_cells_A)`.
        """
        pos_0, _, prop_step_sp, turn_scale, omega_0_cell, z_batch = self.extract_propulsion_priors_and_batch(
            positions_ctx=positions_ctx,
            mask_ctx=mask_ctx,
            traj_mask=traj_mask,
            dt=dt,
            geometry=geometry,
            phys_spec=phys_spec,
            z_env=z_env,
        )
        eff_ps = phys_spec
        if eff_ps is None and z_env is not None and self.use_conditioning:
            eff_ps = self._infer_phys_spec_from_z_env(z_env)

        u0_f, _, _, sh0_f = evaluate_carrier_flow_field_um_s(pos_0, geometry=geometry, phys_spec=eff_ps, dt=dt)
        csp0 = (torch.sqrt((u0_f * u0_f).sum(dim=-1, keepdim=True) + 1e-12) - 1e-6).clamp(min=0.0)
        c_phys_0, _ = self.compute_local_c_phys(pos_0, geometry, eff_ps, csp0, sh0_f)
        c_phys_bulk = c_phys_0.clone()
        c_phys_bulk[..., 6] = 0.0

        if self.use_conditioning:
            g_s0, g_t0, _ = self.evaluate_physical_modulation(c_phys_bulk)
        else:
            g_s0 = torch.ones_like(prop_step_sp)
            g_t0 = torch.ones_like(turn_scale)

        trait_vt = self.trait_vigor_head(z_trait)
        v_prior = (
            (self.WT_REF_SPEED_STEP_UM + 0.05)
            * torch.exp(z_batch[:, 0:1].unsqueeze(1) + 0.45 * torch.tanh(trait_vt[..., 0:1]))
            - 0.05
        ).clamp(min=0.05)
        alpha_obs = torch.sigmoid((g_s0 - 0.18) / 0.04)
        v_benign = (alpha_obs * (prop_step_sp / g_s0.clamp(min=0.12)) + (1.0 - alpha_obs) * v_prior).clamp(
            0.05, 16.0
        )
        ts_benign = (turn_scale / g_t0.clamp(min=0.20)).clamp(0.03, 1.35)
        # Empirical-Bayes batch chirality shrinkage: shrinks finite-window turning-mean noise on
        # symmetric wild-type batches (|omega_0| < 1.6 rad/s) while preserving full signed circling
        # on uniflagellate mutants (Kage uni1-1 |omega_0| ~ 15 rad/s) and asymmetric cargo batches.
        om_batch = z_batch[:, 1:2].unsqueeze(1).expand_as(omega_0_cell)
        chiral_gate = ((z_batch[:, 2:3].unsqueeze(1) - 0.08) / 0.06).clamp(0.0, 1.0)
        om_shrunk = chiral_gate * (0.5 * omega_0_cell + 0.5 * om_batch)
        return z_batch, v_benign, ts_benign, om_shrunk

    def forward(
        self,
        positions_ctx: torch.Tensor,
        mask_ctx: torch.Tensor,
        traj_mask: torch.Tensor,
        z_env: torch.Tensor,
        z_trait: torch.Tensor,
        perception_ctx: PerceptionOutput,
        geometry: Optional[Geometry2D] = None,
        horizon_steps: int = 40,
        dt: float = 0.05,
        taxis_field: Optional[Union[torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]] = None,
        phys_spec: Optional[PhysicalDesignSpec] = None,
        partner_z_batch: Optional[torch.Tensor] = None,
        p_cross_pair: float = 0.75,
    ) -> RolloutOutput:
        B, N, T_ctx, _ = positions_ctx.shape
        device = positions_ctx.device
        dtype = positions_ctx.dtype

        t_idx = torch.arange(T_ctx, device=device).view(1, 1, T_ctx).expand(B, N, T_ctx)
        last_idx = torch.where(mask_ctx, t_idx, torch.full_like(t_idx, -1)).max(dim=-1).values.clamp(min=0)
        batch_ar = torch.arange(B, device=device).unsqueeze(-1)
        traj_ar = torch.arange(N, device=device).unsqueeze(0)

        pos_0_lab, theta_0_lab, mean_step_sp_lab, turn_scale_lab = self._extract_context_polar_priors(
            positions_ctx, mask_ctx
        )
        pos_0, theta_prop_0, prop_step_sp, turn_scale_prop, omega_0_cell, z_batch_self = (
            self.extract_propulsion_priors_and_batch(
                positions_ctx=positions_ctx,
                mask_ctx=mask_ctx,
                traj_mask=traj_mask,
                dt=dt,
                geometry=geometry,
                phys_spec=phys_spec,
                z_env=(z_env if self.use_conditioning else None),
            )
        )
        self.last_z_batch = z_batch_self

        if self.use_conditioning:
            theta_0 = theta_prop_0
            intrinsic_sp = prop_step_sp
            turn_scale = turn_scale_prop
        else:
            pos_0 = pos_0_lab
            theta_0 = theta_0_lab
            intrinsic_sp = mean_step_sp_lab
            turn_scale = turn_scale_lab

        heading_0 = torch.stack([torch.cos(theta_0), torch.sin(theta_0)], dim=-1)

        if T_ctx >= 2:
            step_m_gal = mask_ctx[:, :, 1:] & mask_ctx[:, :, :-1] & traj_mask.unsqueeze(-1)
            dr_gal = torch.where(
                step_m_gal.unsqueeze(-1),
                positions_ctx[:, :, 1:, :] - positions_ctx[:, :, :-1, :],
                torch.zeros_like(positions_ctx[:, :, 1:, :]),
            )
            step_cnt_b = step_m_gal.to(dtype).sum(dim=(1, 2)).clamp(min=1.0).unsqueeze(-1)
            mean_ctx_vel_step = dr_gal.sum(dim=(1, 2)) / step_cnt_b
        else:
            mean_ctx_vel_step = torch.zeros((B, 2), device=device, dtype=dtype)

        z_mot_last = perception_ctx.z_mot[batch_ar, traj_ar, last_idx]
        mode_probs_0 = perception_ctx.mode_probs[batch_ar, traj_ar, last_idx]

        h_ctx = self.ctx_h0_proj(torch.cat([z_mot_last, heading_0, intrinsic_sp / 5.0, turn_scale], dim=-1))
        if self.use_conditioning:
            z_env_exp = z_env.unsqueeze(1).expand(B, N, self.d_env)
            cond_vec = torch.cat([z_env_exp, z_trait], dim=-1)
            flow_gate_logits = self.flow_gate_head(z_env)  # [B, 1]
            flow_v = 5.0 * torch.sigmoid(flow_gate_logits) * self.flow_drift_head(z_env)  # [B, 2]
        else:
            cond_vec = torch.zeros((B, N, self.d_env + self.d_trait), device=device, dtype=dtype)
            flow_gate_logits = torch.zeros((B, 1), device=device, dtype=dtype)
            flow_v = torch.zeros((B, 2), device=device, dtype=dtype)
        h_dream = self.dream_h0_proj(torch.cat([cond_vec, heading_0], dim=-1))
        mode_probs_dream = F.softmax(self.mode_head(h_dream), dim=-1)

        dream_priors = self.dream_speed_head(cond_vec) + self.fs_dream_shift.to(dtype=dtype)
        pred_speed0 = F.softplus(dream_priors[..., 0:1]) + 0.10
        pred_turn0 = (F.softplus(dream_priors[..., 1:2]) + 0.06).clamp(max=1.4)

        v_traj = traj_mask.to(dtype)
        h_align = (((h_dream - h_ctx.detach()) ** 2).mean(dim=-1) * v_traj).sum() / v_traj.sum().clamp(min=1.0)
        sp_align = (
            F.smooth_l1_loss(pred_speed0.squeeze(-1), intrinsic_sp.squeeze(-1).detach(), reduction="none") * v_traj
        ).sum() / v_traj.sum().clamp(min=1.0)
        th_align = (
            F.smooth_l1_loss(pred_turn0.squeeze(-1), turn_scale.squeeze(-1).detach(), reduction="none") * v_traj
        ).sum() / v_traj.sum().clamp(min=1.0)
        if self.use_conditioning:
            if phys_spec is not None and phys_spec.flow_shear_s_inv is not None and geometry is not None and geometry.bounds_xy is not None:
                bxy_f = geometry.bounds_xy.to(device=device, dtype=dtype)
                if bxy_f.shape[0] == 1 and B > 1:
                    bxy_f = bxy_f.expand(B, 4)
                hw_f = (0.5 * (bxy_f[:, 3] - bxy_f[:, 1])).clamp(min=5.0)
                sh_f = phys_spec.flow_shear_s_inv.to(device=device, dtype=dtype).clamp(min=0.0)
                if geometry.geom_type == "mixed_analytical" and geometry.geom_type_ids is not None:
                    is_ch = (geometry.geom_type_ids.to(device=device) == 1).to(dtype)
                elif geometry.geom_type == "channel_walls":
                    is_ch = torch.ones((B,), device=device, dtype=dtype)
                else:
                    is_ch = torch.zeros((B,), device=device, dtype=dtype)
                target_flow_step = torch.stack([sh_f * hw_f * float(dt) * is_ch, torch.zeros_like(sh_f)], dim=-1)
                has_bulk_flow = ((sh_f * is_ch) > 0.05).to(dtype).unsqueeze(-1)
            else:
                mean_bulk_speed = torch.norm(mean_ctx_vel_step.detach(), dim=-1, keepdim=True)
                has_bulk_flow = (mean_bulk_speed > 0.85).to(dtype)
                target_flow_step = mean_ctx_vel_step.detach() * has_bulk_flow
            flow_gate_loss = F.binary_cross_entropy_with_logits(flow_gate_logits, has_bulk_flow)
            flow_align = F.smooth_l1_loss(flow_v, target_flow_step) + 0.25 * flow_gate_loss

            if phys_spec is not None:
                inferred_ps = self._infer_phys_spec_from_z_env(z_env)
                zeros_1 = torch.zeros((B, N, 1), device=device, dtype=dtype)
                c_true_0, _ = self.compute_local_c_phys(pos_0, geometry, phys_spec, zeros_1, zeros_1)
                c_hat_0, _ = self.compute_local_c_phys(pos_0, geometry, inferred_ps, zeros_1, zeros_1)
                env_phys_align = F.mse_loss(c_hat_0[..., :2], c_true_0[..., :2].detach())
            else:
                env_phys_align = torch.zeros((), device=device, dtype=dtype)
        else:
            flow_align = torch.zeros((), device=device, dtype=dtype)
            env_phys_align = torch.zeros((), device=device, dtype=dtype)

        phys_mod_align = torch.zeros((), device=device, dtype=dtype)

        def _rep_k(x: torch.Tensor, k_val: int) -> torch.Tensor:
            return x.unsqueeze(1).expand(B, k_val, *x.shape[1:]).reshape(B * k_val, *x.shape[1:])

        def _rep_taxis(tf: Optional[Union[torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]], k_val: int):
            if tf is None or callable(tf):
                return tf
            if tf.ndim >= 2 and tf.shape[0] == B and B > 1:
                return _rep_k(tf, k_val)
            return tf

        if self.training:
            K = max(1, int(self.num_train_samples))
            drop_ctx = (torch.rand((B, N, 1), device=device) < self.p_dream_prior).to(dtype)
            h_0_self = (1.0 - drop_ctx) * (0.5 * h_ctx + 0.5 * h_dream) + drop_ctx * h_dream
            base_sp_self = (1.0 - drop_ctx) * intrinsic_sp + drop_ctx * pred_speed0
            base_ts_self = (1.0 - drop_ctx) * turn_scale + drop_ctx * pred_turn0
            mprobs_0_self = (1.0 - drop_ctx) * mode_probs_0 + drop_ctx * mode_probs_dream

            if self.use_conditioning and phys_spec is not None and partner_z_batch is not None:
                zb_part = partner_z_batch.to(device=device, dtype=dtype)
                trait_vt = self.trait_vigor_head(z_trait)
                v_benign_partner = (
                    (self.WT_REF_SPEED_STEP_UM + 0.05)
                    * torch.exp(zb_part[:, 0:1].unsqueeze(1) + 0.45 * torch.tanh(trait_vt[..., 0:1]))
                    - 0.05
                ).clamp(min=0.05)
                ts_benign_partner = (
                    (self.WT_REF_TURN_SCALE_RAD + 0.02)
                    * torch.exp(zb_part[:, 3:4].unsqueeze(1) + 0.35 * torch.tanh(trait_vt[..., 1:2]))
                    - 0.02
                ).clamp(0.03, 1.35)

                u0_tr, _, _, sh0_tr = evaluate_carrier_flow_field_um_s(
                    pos_0, geometry=geometry, phys_spec=phys_spec, dt=dt
                )
                csp0_tr = (torch.sqrt((u0_tr * u0_tr).sum(dim=-1, keepdim=True) + 1e-12) - 1e-6).clamp(min=0.0)
                c_phys_tr0, _ = self.compute_local_c_phys(pos_0, geometry, phys_spec, csp0_tr, sh0_tr)
                g_s0, g_t0, _ = self.evaluate_physical_modulation(c_phys_tr0)
                pred_sp_mod = (v_benign_partner * g_s0).squeeze(-1)
                tgt_sp_mod = intrinsic_sp.squeeze(-1).detach()
                phys_sp_loss = (
                    (
                        F.smooth_l1_loss(pred_sp_mod, tgt_sp_mod, reduction="none")
                        + 0.65
                        * F.smooth_l1_loss(
                            torch.log(pred_sp_mod + 0.06), torch.log(tgt_sp_mod + 0.06), reduction="none"
                        )
                    )
                    * v_traj
                ).sum() / v_traj.sum().clamp(min=1.0)
                phys_ts_loss = (
                    F.smooth_l1_loss((ts_benign_partner * g_t0).squeeze(-1), turn_scale.squeeze(-1).detach(), reduction="none")
                    * v_traj
                ).sum() / v_traj.sum().clamp(min=1.0)
                phys_mod_align = phys_sp_loss + 0.35 * phys_ts_loss

                pb_dream_in = torch.cat(
                    [c_phys_tr0, zb_part.unsqueeze(1).expand(B, N, self.Z_BATCH_DIM), z_trait, heading_0], dim=-1
                )
                h_phys_dream = self.phys_dream_h0_proj(pb_dream_in)
                mprobs_phys_dream = F.softmax(self.mode_head(h_phys_dream), dim=-1)

                use_cross = (torch.rand((B, 1, 1), device=device) < float(p_cross_pair)).to(dtype)
                base_sp = use_cross * v_benign_partner + (1.0 - use_cross) * base_sp_self
                base_ts = use_cross * ts_benign_partner + (1.0 - use_cross) * base_ts_self
                h_0 = use_cross * h_phys_dream + (1.0 - use_cross) * h_0_self
                mprobs_0 = use_cross * mprobs_phys_dream + (1.0 - use_cross) * mprobs_0_self
                zb_roll = use_cross.squeeze(-1) * zb_part + (1.0 - use_cross.squeeze(-1)) * z_batch_self
                om_roll = use_cross * zb_part[:, 1:2].unsqueeze(1).expand_as(omega_0_cell) + (
                    1.0 - use_cross
                ) * omega_0_cell
                benign_flag_k: Union[bool, torch.Tensor] = _rep_k(use_cross, K)
            else:
                base_sp = base_sp_self
                base_ts = base_ts_self
                h_0 = h_0_self
                mprobs_0 = mprobs_0_self
                zb_roll = z_batch_self
                om_roll = omega_0_cell
                benign_flag_k = False

            geom_k = _repeat_geometry_batch(geometry, B * K)
            phys_k = _repeat_phys_spec_batch(phys_spec, B * K)
            alpha_z_ctx = (
                self.last_alpha_z_ctx
                if (self.use_conditioning and self.last_alpha_z_ctx is not None)
                else torch.ones_like(intrinsic_sp)
            )
            pos_k, disp_k, std_k, logits_k = self._rollout_loop(
                pos_0=_rep_k(pos_0, K),
                base_speed_0=_rep_k(base_sp, K),
                turn_scale_0=_rep_k(base_ts, K),
                theta_0=_rep_k(theta_0, K),
                mode_probs_0=_rep_k(mprobs_0, K),
                h_0=_rep_k(h_0, K),
                z_env=_rep_k(z_env, K),
                z_trait=_rep_k(z_trait, K),
                geometry=geom_k,
                horizon_steps=horizon_steps,
                dt=dt,
                stochastic=True,
                training_relaxed=True,
                seed=None,
                taxis_field=_rep_taxis(taxis_field, K),
                phys_spec=phys_k,
                z_batch=_rep_k(zb_roll, K),
                omega_0_chiral=_rep_k(om_roll, K),
                base_is_benign_intrinsic=benign_flag_k,
                alpha_z=_rep_k(alpha_z_ctx, K),
            )
            sampled_positions = pos_k.view(B, K, N, horizon_steps, 2)
            sampled_disp = disp_k.view(B, K, N, horizon_steps, 2)
            sampled_std = std_k.view(B, K, N, horizon_steps, 2)
            sampled_logits = logits_k.view(B, K, N, horizon_steps, 4)

            pred_positions = sampled_positions.mean(dim=1)
            pred_disp_mean = sampled_disp.mean(dim=1)
            pred_disp_std = torch.sqrt(sampled_disp.var(dim=1, unbiased=False) + (sampled_std ** 2).mean(dim=1) + 1e-6)
            pred_mode_logits = torch.log(F.softmax(sampled_logits, dim=-1).mean(dim=1).clamp(min=1e-7))
        elif int(self.num_eval_samples) <= 0:
            h_0 = 0.5 * h_ctx + 0.5 * h_dream
            alpha_z_ctx = (
                self.last_alpha_z_ctx
                if (self.use_conditioning and self.last_alpha_z_ctx is not None)
                else torch.ones_like(intrinsic_sp)
            )
            pred_positions, pred_disp_mean, pred_disp_std, pred_mode_logits = self._rollout_loop(
                pos_0=pos_0,
                base_speed_0=intrinsic_sp,
                turn_scale_0=turn_scale,
                theta_0=theta_0,
                mode_probs_0=mode_probs_0,
                h_0=h_0,
                z_env=z_env,
                z_trait=z_trait,
                geometry=geometry,
                horizon_steps=horizon_steps,
                dt=dt,
                stochastic=False,
                training_relaxed=False,
                taxis_field=taxis_field,
                phys_spec=phys_spec,
                z_batch=z_batch_self,
                omega_0_chiral=omega_0_cell,
                base_is_benign_intrinsic=False,
                alpha_z=alpha_z_ctx,
            )
            sampled_positions = pred_positions.unsqueeze(1)
            sampled_logits = pred_mode_logits.unsqueeze(1)
        else:
            K = max(1, int(self.num_eval_samples))
            h_0 = 0.5 * h_ctx + 0.5 * h_dream
            alpha_z_ctx = (
                self.last_alpha_z_ctx
                if (self.use_conditioning and self.last_alpha_z_ctx is not None)
                else torch.ones_like(intrinsic_sp)
            )
            geom_k = _repeat_geometry_batch(geometry, B * K)
            phys_k = _repeat_phys_spec_batch(phys_spec, B * K)
            pos_k, disp_k, std_k, logits_k = self._rollout_loop(
                pos_0=_rep_k(pos_0, K),
                base_speed_0=_rep_k(intrinsic_sp, K),
                turn_scale_0=_rep_k(turn_scale, K),
                theta_0=_rep_k(theta_0, K),
                mode_probs_0=_rep_k(mode_probs_0, K),
                h_0=_rep_k(h_0, K),
                z_env=_rep_k(z_env, K),
                z_trait=_rep_k(z_trait, K),
                geometry=geom_k,
                horizon_steps=horizon_steps,
                dt=dt,
                stochastic=True,
                training_relaxed=False,
                seed=2026,
                taxis_field=_rep_taxis(taxis_field, K),
                phys_spec=phys_k,
                z_batch=_rep_k(z_batch_self, K),
                omega_0_chiral=_rep_k(omega_0_cell, K),
                base_is_benign_intrinsic=False,
                alpha_z=_rep_k(alpha_z_ctx, K),
            )
            sampled_positions = pos_k.view(B, K, N, horizon_steps, 2)
            sampled_disp = disp_k.view(B, K, N, horizon_steps, 2)
            sampled_std = std_k.view(B, K, N, horizon_steps, 2)
            sampled_logits = logits_k.view(B, K, N, horizon_steps, 4)

            pred_positions = sampled_positions.mean(dim=1)
            pred_disp_mean = sampled_disp.mean(dim=1)
            pred_disp_std = torch.sqrt(sampled_disp.var(dim=1, unbiased=False) + (sampled_std ** 2).mean(dim=1) + 1e-6)
            pred_mode_logits = torch.log(F.softmax(sampled_logits, dim=-1).mean(dim=1).clamp(min=1e-7))

        res_reg = (
            self.residual_l2_weight * self.last_res_l2_loss
            if self.last_res_l2_loss is not None
            else torch.zeros((), device=device, dtype=dtype)
        )
        self.last_aux_loss = (
            h_align
            + 0.5 * sp_align
            + 0.25 * th_align
            + 1.0 * flow_align
            + 0.5 * env_phys_align
            + 1.5 * phys_mod_align
            + res_reg
        )

        spatial_density, passage_rate, trapping_rate = self._compute_delivery_metrics_from_samples(
            pos_0=pos_0,
            sampled_positions=sampled_positions,
            sampled_mode_logits=sampled_logits,
            geometry=geometry,
            dt=dt,
            valid_traj_mask=traj_mask,
        )

        return RolloutOutput(
            pred_positions=pred_positions,
            pred_disp_mean=pred_disp_mean,
            pred_disp_std=pred_disp_std,
            pred_mode_logits=pred_mode_logits,
            spatial_density=spatial_density,
            passage_rate=passage_rate,
            trapping_rate=trapping_rate,
            sampled_positions=sampled_positions,
        )

    def dream_from_design(
        self,
        geometry: Optional[Geometry2D],
        phys_spec: Optional[PhysicalDesignSpec] = None,
        z_batch: Optional[torch.Tensor] = None,
        z_trait_samples: Optional[torch.Tensor] = None,
        source_benign_priors: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        horizon_steps: int = 40,
        num_virtual_algae: int = 64,
        dt: float = 0.05,
        traj_mask: Optional[torch.Tensor] = None,
        seed: Optional[int] = 42,
        taxis_field: Optional[Union[torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]] = None,
        inlet_spawn: bool = False,
        carrier_flow_speed_um_s: Optional[float] = None,
        cargo_speed_scale: Union[float, torch.Tensor] = 1.0,
        cargo_turn_scale: Union[float, torch.Tensor] = 1.0,
        cargo_chiral_bias_rad_s: Union[float, torch.Tensor] = 0.0,
    ) -> RolloutOutput:
        """
        Zero-Target-Video CAD Design-to-Sim Pre-Screening:
          Driven strictly by candidate `Geometry2D` + `PhysicalDesignSpec` (`H(x,y), gamma_dot, T_env`)
          and baseline strain/cargo parameters (`z_batch`, `z_trait_samples`), requiring ZERO target video
          and ZERO `z_env`.
        """
        if z_trait_samples is not None:
            B, N_src, D_trait = z_trait_samples.shape
            device = z_trait_samples.device
            dtype = z_trait_samples.dtype
        elif z_batch is not None:
            B = z_batch.shape[0]
            N_src = num_virtual_algae
            D_trait = self.d_trait
            device = z_batch.device
            dtype = z_batch.dtype
        else:
            B = 1
            N_src = num_virtual_algae
            D_trait = self.d_trait
            device = self.wall_glide_logit.device
            dtype = self.wall_glide_logit.dtype

        M = int(num_virtual_algae)
        gen = torch.Generator(device=device)
        if seed is not None:
            gen.manual_seed(int(seed))

        zb_use = (
            z_batch.to(device=device, dtype=dtype)
            if z_batch is not None
            else torch.zeros((B, self.Z_BATCH_DIM), device=device, dtype=dtype)
        )
        if zb_use.shape[0] == 1 and B > 1:
            zb_use = zb_use.expand(B, -1)

        if z_trait_samples is None:
            raw_tr = torch.randn((B, M, D_trait), device=device, dtype=dtype, generator=gen)
            z_trait_m = F.normalize(raw_tr, p=2.0, dim=-1)
            src_v_m: Optional[torch.Tensor] = None
            src_ts_m: Optional[torch.Tensor] = None
            src_om_m: Optional[torch.Tensor] = None
        elif N_src == M and traj_mask is None:
            z_trait_m = z_trait_samples
            if source_benign_priors is not None:
                src_v_m = source_benign_priors[0].to(device=device, dtype=dtype)
                src_ts_m = source_benign_priors[1].to(device=device, dtype=dtype)
                src_om_m = source_benign_priors[2].to(device=device, dtype=dtype)
            else:
                src_v_m = src_ts_m = src_om_m = None
        else:
            trait_list, vm_list, tsm_list, omm_list = [], [], [], []
            for b in range(B):
                if traj_mask is not None and traj_mask[b].any():
                    vmask_b = traj_mask[b]
                    valid_t = z_trait_samples[b][vmask_b]
                else:
                    vmask_b = None
                    valid_t = z_trait_samples[b]
                k_src = valid_t.shape[0]
                if k_src == 0:
                    trait_list.append(torch.zeros((M, D_trait), device=device, dtype=dtype))
                    if source_benign_priors is not None:
                        vm_list.append(torch.full((M, 1), self.WT_REF_SPEED_STEP_UM, device=device, dtype=dtype))
                        tsm_list.append(torch.full((M, 1), self.WT_REF_TURN_SCALE_RAD, device=device, dtype=dtype))
                        omm_list.append(torch.zeros((M, 1), device=device, dtype=dtype))
                else:
                    idx = torch.randint(0, k_src, (M,), device=device, generator=gen)
                    trait_list.append(valid_t[idx])
                    if source_benign_priors is not None:
                        sv = source_benign_priors[0][b][vmask_b] if vmask_b is not None else source_benign_priors[0][b]
                        st = source_benign_priors[1][b][vmask_b] if vmask_b is not None else source_benign_priors[1][b]
                        so = source_benign_priors[2][b][vmask_b] if vmask_b is not None else source_benign_priors[2][b]
                        vm_list.append(sv[idx].to(device=device, dtype=dtype))
                        tsm_list.append(st[idx].to(device=device, dtype=dtype))
                        omm_list.append(so[idx].to(device=device, dtype=dtype))
            z_trait_m = torch.stack(trait_list, dim=0)
            if source_benign_priors is not None:
                src_v_m = torch.stack(vm_list, dim=0)
                src_ts_m = torch.stack(tsm_list, dim=0)
                src_om_m = torch.stack(omm_list, dim=0)
            else:
                src_v_m = src_ts_m = src_om_m = None

        pos_0 = sample_initial_positions_in_geometry(
            geometry=geometry,
            batch_size=B,
            num_particles=M,
            device=device,
            dtype=dtype,
            generator=gen,
            inlet_spawn=inlet_spawn,
        )

        eff_ps = phys_spec if phys_spec is not None else PhysicalDesignSpec()
        d_std_ps = float(eff_ps.cell_diam_std_um)
        if isinstance(eff_ps.cell_diam_mean_um, torch.Tensor):
            d_base_t = eff_ps.cell_diam_mean_um.to(device=device, dtype=dtype).view(-1, 1, 1)
            if d_base_t.shape[0] == 1 and B > 1:
                d_base_t = d_base_t.expand(B, 1, 1)
            if d_std_ps > 1e-4:
                d_cell_m: Union[float, torch.Tensor] = (
                    d_base_t + d_std_ps * torch.randn((B, M, 1), device=device, dtype=dtype, generator=gen)
                ).clamp(4.0, 65.0)
            else:
                d_cell_m = d_base_t.expand(B, M, 1).clamp(4.0, 65.0)
        else:
            d_mean_ps = float(eff_ps.cell_diam_mean_um)
            if d_std_ps > 1e-4:
                d_cell_m = (
                    d_mean_ps + d_std_ps * torch.randn((B, M, 1), device=device, dtype=dtype, generator=gen)
                ).clamp(4.0, 65.0)
            else:
                d_cell_m = d_mean_ps

        # Sample 3D vertical Poiseuille layer factor alpha_z in [0, 1.5] across channel depth z in [-H/2, H/2]
        # (with gravitational payload sedimentation pulling swimmers toward floor z -> -H/2 + d_cell/2).
        h0_loc = query_local_height_um(pos_0, geometry=geometry, phys_spec=eff_ps, default_height_um=UNCONFINED_HEIGHT_UM)
        d_m_t = d_cell_m if isinstance(d_cell_m, torch.Tensor) else torch.full_like(h0_loc, float(d_cell_m))
        zeta_unif = torch.rand((B, M, 1), device=device, dtype=dtype, generator=gen) * 2.0 - 1.0
        if isinstance(eff_ps.sedimentation_eta, torch.Tensor):
            sed_eta_d: Union[float, torch.Tensor] = eff_ps.sedimentation_eta.to(device=device, dtype=dtype).view(-1, 1, 1).clamp(0.0, 1.0)
            if isinstance(sed_eta_d, torch.Tensor) and sed_eta_d.shape[0] == 1 and B > 1:
                sed_eta_d = sed_eta_d.expand(B, 1, 1)
        else:
            sed_eta_d = min(max(float(eff_ps.sedimentation_eta), 0.0), 1.0)
        zeta_floor = -(1.0 - (d_m_t / torch.maximum(h0_loc, 1.08 * d_m_t))).clamp(0.05, 0.94)
        zeta_m = (1.0 - sed_eta_d) * zeta_unif + sed_eta_d * zeta_floor
        alpha_z_m = (1.5 * (1.0 - zeta_m * zeta_m)).clamp(0.04, 1.50)

        u0_vel_2d, _, _, sh0 = evaluate_carrier_flow_field_um_s(
            pos_0,
            geometry=geometry,
            phys_spec=(eff_ps if self.use_conditioning else None),
            carrier_flow_speed_um_s=(carrier_flow_speed_um_s if self.use_conditioning else 0.0),
            dt=dt,
        )
        u0_vel = alpha_z_m * u0_vel_2d
        flow_step_0 = u0_vel * float(dt)
        flow_sp_0 = (torch.sqrt((flow_step_0 * flow_step_0).sum(dim=-1) + 1e-12) - 1e-6).clamp(min=0.0)
        theta_flow_0 = _safe_atan2(u0_vel[..., 1], u0_vel[..., 0])
        align_strength = 0.25 * torch.tanh(flow_sp_0 / 8.0)

        u_mix = torch.rand((B, M), device=device, dtype=dtype, generator=gen)
        theta_iso = (torch.rand((B, M), device=device, dtype=dtype, generator=gen) * 2.0 - 1.0) * math.pi
        theta_aligned = theta_flow_0 + 0.55 * torch.randn((B, M), device=device, dtype=dtype, generator=gen)
        theta_0 = torch.where(u_mix < align_strength, theta_aligned, theta_iso)

        if src_v_m is not None and src_ts_m is not None and src_om_m is not None:
            v_benign_m = src_v_m
            ts_benign_m = src_ts_m
            om_m = src_om_m
        else:
            trait_vt = self.trait_vigor_head(z_trait_m)
            v_benign_m = (
                (self.WT_REF_SPEED_STEP_UM + 0.05)
                * torch.exp(zb_use[:, 0:1].unsqueeze(1) + 0.45 * torch.tanh(trait_vt[..., 0:1]) + self.fs_dream_shift[0])
                - 0.05
            ).clamp(min=0.05)
            ts_benign_m = (
                (self.WT_REF_TURN_SCALE_RAD + 0.02)
                * torch.exp(zb_use[:, 3:4].unsqueeze(1) + 0.35 * torch.tanh(trait_vt[..., 1:2]) + self.fs_dream_shift[1])
                - 0.02
            ).clamp(0.03, 1.35)
            om_m = zb_use[:, 1:2].unsqueeze(1).expand(B, M, 1)

        if isinstance(cargo_speed_scale, torch.Tensor):
            cs_b = cargo_speed_scale.to(device=device, dtype=dtype).view(-1).clamp(min=1e-3)
            if cs_b.shape[0] == 1 and B > 1:
                cs_b = cs_b.expand(B)
            v_benign_m = (v_benign_m * cs_b.view(B, 1, 1)).clamp(min=0.02)
            log_cs_b: Union[float, torch.Tensor] = torch.log(cs_b)
        else:
            v_benign_m = (v_benign_m * float(cargo_speed_scale)).clamp(min=0.02)
            log_cs_b = math.log(max(float(cargo_speed_scale), 1e-3))

        if isinstance(cargo_turn_scale, torch.Tensor):
            ct_b = cargo_turn_scale.to(device=device, dtype=dtype).view(-1)
            if ct_b.shape[0] == 1 and B > 1:
                ct_b = ct_b.expand(B)
            ts_benign_m = (ts_benign_m * ct_b.view(B, 1, 1)).clamp(0.015, 1.45)
        else:
            ts_benign_m = (ts_benign_m * float(cargo_turn_scale)).clamp(0.015, 1.45)

        if isinstance(cargo_chiral_bias_rad_s, torch.Tensor):
            cb_b = cargo_chiral_bias_rad_s.to(device=device, dtype=dtype).view(-1) * float(dt)
            if cb_b.shape[0] == 1 and B > 1:
                cb_b = cb_b.expand(B)
            om_m = om_m + cb_b.view(B, 1, 1)
        else:
            cb_b = float(cargo_chiral_bias_rad_s) * float(dt)  # type: ignore[assignment]
            om_m = om_m + cb_b

        zb_eff = zb_use.clone()
        zb_eff[:, 0] = zb_eff[:, 0] + log_cs_b
        zb_eff[:, 1] = zb_eff[:, 1] + cb_b
        zb_eff[:, 2] = zb_eff[:, 1].abs()

        csp0 = (torch.sqrt((u0_vel * u0_vel).sum(dim=-1, keepdim=True) + 1e-12) - 1e-6).clamp(min=0.0)
        c_phys_0, _ = self.compute_local_c_phys(
            pos_0, geometry, (eff_ps if self.use_conditioning else None), csp0, sh0, cell_diam_um=d_cell_m
        )
        heading_0 = torch.stack([torch.cos(theta_0), torch.sin(theta_0)], dim=-1)
        pb_h0 = torch.cat(
            [c_phys_0, zb_eff.unsqueeze(1).expand(B, M, self.Z_BATCH_DIM), z_trait_m, heading_0],
            dim=-1,
        )
        h_0 = self.phys_dream_h0_proj(pb_h0)
        mode_probs_0 = F.softmax(self.mode_head(h_0), dim=-1)

        pred_positions, pred_disp_mean, pred_disp_std, pred_mode_logits = self._rollout_loop(
            pos_0=pos_0,
            base_speed_0=v_benign_m,
            turn_scale_0=ts_benign_m,
            theta_0=theta_0,
            mode_probs_0=mode_probs_0,
            h_0=h_0,
            z_env=None,
            z_trait=z_trait_m,
            geometry=geometry,
            horizon_steps=horizon_steps,
            dt=dt,
            stochastic=True,
            training_relaxed=False,
            seed=seed,
            taxis_field=taxis_field,
            carrier_flow_speed_um_s=carrier_flow_speed_um_s,
            phys_spec=eff_ps,
            z_batch=zb_eff,
            omega_0_chiral=om_m,
            base_is_benign_intrinsic=True,
            alpha_z=alpha_z_m,
            cell_diam_um=d_cell_m,
        )

        sampled_positions = pred_positions.unsqueeze(1)
        sampled_logits = pred_mode_logits.unsqueeze(1)
        spatial_density, passage_rate, trapping_rate = self._compute_delivery_metrics_from_samples(
            pos_0=pos_0,
            sampled_positions=sampled_positions,
            sampled_mode_logits=sampled_logits,
            geometry=geometry,
            dt=dt,
            valid_traj_mask=None,
        )
        return RolloutOutput(
            pred_positions=pred_positions,
            pred_disp_mean=pred_disp_mean,
            pred_disp_std=pred_disp_std,
            pred_mode_logits=pred_mode_logits,
            spatial_density=spatial_density,
            passage_rate=passage_rate,
            trapping_rate=trapping_rate,
            sampled_positions=sampled_positions,
        )

    def dream_ensemble(
        self,
        z_env: torch.Tensor,
        z_trait_samples: torch.Tensor,
        geometry: Optional[Geometry2D],
        horizon_steps: int = 40,
        num_virtual_algae: int = 64,
        dt: float = 0.05,
        traj_mask: Optional[torch.Tensor] = None,
        seed: Optional[int] = 42,
        positions_ctx: Optional[torch.Tensor] = None,
        mask_ctx: Optional[torch.Tensor] = None,
        use_context_priors: bool = False,
        taxis_field: Optional[Union[torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]] = None,
        inlet_spawn: bool = False,
        carrier_flow_speed_um_s: Optional[float] = None,
        phys_spec: Optional[PhysicalDesignSpec] = None,
        z_batch: Optional[torch.Tensor] = None,
        source_benign_priors: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> RolloutOutput:
        """
        Stochastic virtual ensemble dreaming in a candidate 2D geometry using ancestral
        polar-kinematic sampling with steric + ciliary wall scattering.

        When `phys_spec` is provided (`use_context_priors=False`), delegates directly to
        `dream_from_design` (Zero-Target-Video CAD Design-to-Sim, ignoring `z_env`).
        """
        if phys_spec is not None and not use_context_priors:
            return self.dream_from_design(
                geometry=geometry,
                phys_spec=phys_spec,
                z_batch=z_batch,
                z_trait_samples=z_trait_samples,
                source_benign_priors=source_benign_priors,
                horizon_steps=horizon_steps,
                num_virtual_algae=num_virtual_algae,
                dt=dt,
                traj_mask=traj_mask,
                seed=seed,
                taxis_field=taxis_field,
                inlet_spawn=inlet_spawn,
                carrier_flow_speed_um_s=carrier_flow_speed_um_s,
            )

        B, N_src, D_trait = z_trait_samples.shape
        device = z_env.device
        dtype = z_env.dtype
        M = num_virtual_algae

        gen = torch.Generator(device=device)
        if seed is not None:
            gen.manual_seed(int(seed))

        ctx_sp_all: Optional[torch.Tensor] = None
        ctx_ts_all: Optional[torch.Tensor] = None
        ctx_om_all: Optional[torch.Tensor] = None
        zb_ctx: Optional[torch.Tensor] = z_batch
        if use_context_priors and positions_ctx is not None and mask_ctx is not None:
            _, _, ctx_sp_all, ctx_ts_all, ctx_om_all, zb_extracted = self.extract_propulsion_priors_and_batch(
                positions_ctx.to(device=device, dtype=dtype),
                mask_ctx.to(device=device, dtype=torch.bool),
                traj_mask=traj_mask,
                dt=dt,
                geometry=geometry,
                phys_spec=phys_spec,
                z_env=(z_env if self.use_conditioning else None),
                carrier_flow_speed_um_s=carrier_flow_speed_um_s,
            )
            if zb_ctx is None:
                zb_ctx = zb_extracted

        ctx_sp_m: Optional[torch.Tensor] = None
        ctx_ts_m: Optional[torch.Tensor] = None
        ctx_om_m: Optional[torch.Tensor] = None
        if N_src == M and traj_mask is None:
            z_trait_m = z_trait_samples
            if ctx_sp_all is not None and ctx_ts_all is not None:
                ctx_sp_m = ctx_sp_all
                ctx_ts_m = ctx_ts_all
                ctx_om_m = ctx_om_all
        else:
            trait_list = []
            sp_list, ts_list, om_list = [], [], []
            for b in range(B):
                if traj_mask is not None and traj_mask[b].any():
                    valid_mask_b = traj_mask[b]
                    valid_t = z_trait_samples[b][valid_mask_b]
                else:
                    valid_mask_b = None
                    valid_t = z_trait_samples[b]
                k_src = valid_t.shape[0]
                if k_src == 0:
                    trait_list.append(torch.zeros((M, D_trait), device=device, dtype=dtype))
                    if ctx_sp_all is not None and ctx_ts_all is not None and ctx_om_all is not None:
                        sp_list.append(torch.zeros((M, 1), device=device, dtype=dtype))
                        ts_list.append(torch.full((M, 1), 0.15, device=device, dtype=dtype))
                        om_list.append(torch.zeros((M, 1), device=device, dtype=dtype))
                else:
                    idx = torch.randint(0, k_src, (M,), device=device, generator=gen)
                    trait_list.append(valid_t[idx])
                    if ctx_sp_all is not None and ctx_ts_all is not None and ctx_om_all is not None:
                        src_sp = ctx_sp_all[b][valid_mask_b] if valid_mask_b is not None else ctx_sp_all[b]
                        src_ts = ctx_ts_all[b][valid_mask_b] if valid_mask_b is not None else ctx_ts_all[b]
                        src_om = ctx_om_all[b][valid_mask_b] if valid_mask_b is not None else ctx_om_all[b]
                        sp_list.append(src_sp[idx])
                        ts_list.append(src_ts[idx])
                        om_list.append(src_om[idx])
            z_trait_m = torch.stack(trait_list, dim=0)
            if sp_list and ts_list:
                ctx_sp_m = torch.stack(sp_list, dim=0)
                ctx_ts_m = torch.stack(ts_list, dim=0)
                ctx_om_m = torch.stack(om_list, dim=0) if om_list else None

        pos_0 = sample_initial_positions_in_geometry(
            geometry=geometry,
            batch_size=B,
            num_particles=M,
            device=device,
            dtype=dtype,
            generator=gen,
            inlet_spawn=inlet_spawn,
        )

        # Learned flow-aligned mixture + isotropic component driven smoothly by gated flow_drift_head(z_env)
        if self.use_conditioning:
            z_env_exp = z_env.unsqueeze(1).expand(B, M, self.d_env)
            cond_vec = torch.cat([z_env_exp, z_trait_m], dim=-1)
            flow_v = 5.0 * torch.sigmoid(self.flow_gate_head(z_env)) * self.flow_drift_head(z_env)  # [B, 2]
        else:
            cond_vec = torch.zeros((B, M, self.d_env + D_trait), device=device, dtype=dtype)
            flow_v = torch.zeros((B, 2), device=device, dtype=dtype)

        if carrier_flow_speed_um_s is not None:
            flow_v = torch.zeros((B, 2), device=device, dtype=dtype)
            flow_v[:, 0] = float(carrier_flow_speed_um_s) * float(dt)

        flow_speed = torch.sqrt((flow_v * flow_v).sum(dim=-1, keepdim=True) + 1e-12) - 1e-6
        align_strength = 0.25 * torch.tanh(flow_speed.clamp(min=0.0) / 8.0)

        if geometry is not None and geometry.flow_field_grid is not None:
            u_0, _ = query_flow_and_taxis(pos_0, geometry)
            u_0_norm2 = (u_0 * u_0).sum(dim=-1)
            fallback_ang = _safe_atan2(flow_v[:, 1:2], flow_v[:, 0:1]).expand(B, M)
            theta_flow_mean = torch.where(u_0_norm2 > 1e-10, _safe_atan2(u_0[..., 1], u_0[..., 0]), fallback_ang)
        else:
            theta_flow_mean = _safe_atan2(flow_v[:, 1:2], flow_v[:, 0:1]).expand(B, M)

        u_mix = torch.rand((B, M), device=device, dtype=dtype, generator=gen)
        is_aligned = u_mix < align_strength
        theta_iso = (torch.rand((B, M), device=device, dtype=dtype, generator=gen) * 2.0 - 1.0) * math.pi
        sigma_align = 0.35 + 0.45 * (1.0 - align_strength)
        theta_aligned = theta_flow_mean + sigma_align * torch.randn(
            (B, M), device=device, dtype=dtype, generator=gen
        )
        theta_0 = torch.where(is_aligned, theta_aligned, theta_iso)

        dream_priors = self.dream_speed_head(cond_vec) + self.fs_dream_shift.to(dtype=dtype)
        dream_speed0 = F.softplus(dream_priors[..., 0:1]) + 0.10
        dream_turn0 = (F.softplus(dream_priors[..., 1:2]) + 0.06).clamp(max=1.4)
        if use_context_priors and ctx_sp_m is not None and ctx_ts_m is not None:
            dream_speed0 = ctx_sp_m
            dream_turn0 = ctx_ts_m.clamp(0.015, 1.4)

        heading_0 = torch.stack([torch.cos(theta_0), torch.sin(theta_0)], dim=-1)
        h_0 = self.dream_h0_proj(torch.cat([cond_vec, heading_0], dim=-1))
        mode_probs_0 = F.softmax(self.mode_head(h_0), dim=-1)

        pred_positions, pred_disp_mean, pred_disp_std, pred_mode_logits = self._rollout_loop(
            pos_0=pos_0,
            base_speed_0=dream_speed0,
            turn_scale_0=dream_turn0,
            theta_0=theta_0,
            mode_probs_0=mode_probs_0,
            h_0=h_0,
            z_env=z_env,
            z_trait=z_trait_m,
            geometry=geometry,
            horizon_steps=horizon_steps,
            dt=dt,
            stochastic=True,
            training_relaxed=False,
            seed=seed,
            taxis_field=taxis_field,
            carrier_flow_speed_um_s=carrier_flow_speed_um_s,
            phys_spec=phys_spec,
            z_batch=zb_ctx,
            omega_0_chiral=ctx_om_m,
            base_is_benign_intrinsic=False,
        )

        sampled_positions = pred_positions.unsqueeze(1)
        sampled_logits = pred_mode_logits.unsqueeze(1)

        spatial_density, passage_rate, trapping_rate = self._compute_delivery_metrics_from_samples(
            pos_0=pos_0,
            sampled_positions=sampled_positions,
            sampled_mode_logits=sampled_logits,
            geometry=geometry,
            dt=dt,
            valid_traj_mask=None,
        )

        return RolloutOutput(
            pred_positions=pred_positions,
            pred_disp_mean=pred_disp_mean,
            pred_disp_std=pred_disp_std,
            pred_mode_logits=pred_mode_logits,
            spatial_density=spatial_density,
            passage_rate=passage_rate,
            trapping_rate=trapping_rate,
            sampled_positions=sampled_positions,
        )
