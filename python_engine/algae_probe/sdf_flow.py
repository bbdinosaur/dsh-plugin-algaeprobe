"""2D pixel-mask Signed Distance Fields (SDF), incompressible Stokes flow, and taxis guidance fields."""

from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import scipy.ndimage as ndi
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch
import torch.nn.functional as F

from algae_probe.contracts import Geometry2D

ArrayLike = Union[np.ndarray, torch.Tensor]


def _to_bool_mask_2d(mask: ArrayLike, name: str = "mask") -> np.ndarray:
    """Convert a 2D/3D/4D numpy array or torch tensor into a 2D bool array [H_g, W_g]."""
    if isinstance(mask, torch.Tensor):
        arr = mask.detach().cpu().numpy()
    else:
        arr = np.asarray(mask)

    while arr.ndim > 2 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D {name} of shape [H_g, W_g], got {arr.shape}.")
    return arr.astype(bool, copy=False)


def _parse_bounds_xy(
    bounds_xy: Union[Sequence[float], np.ndarray, torch.Tensor],
) -> Tuple[float, float, float, float]:
    """Parse bounds_xy into (x_min, y_min, x_max, y_max) floats."""
    if isinstance(bounds_xy, torch.Tensor):
        arr = bounds_xy.detach().cpu().to(torch.float64).reshape(-1).numpy()
    else:
        arr = np.asarray(bounds_xy, dtype=np.float64).reshape(-1)
    if arr.size != 4:
        raise ValueError(f"Expected bounds_xy with 4 elements (x_min, y_min, x_max, y_max), got size {arr.size}.")
    x_min, y_min, x_max, y_max = float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3])
    if not (x_max > x_min and y_max > y_min):
        raise ValueError(f"Invalid bounds_xy {(x_min, y_min, x_max, y_max)}: require x_max > x_min and y_max > y_min.")
    return x_min, y_min, x_max, y_max


def _to_vector_field_4d(
    field: ArrayLike,
    expected_hw: Tuple[int, int],
    name: str,
    device: Optional[Union[torch.device, str]] = None,
) -> torch.Tensor:
    """Normalize a 2D vector field to FloatTensor[1, 2, H_g, W_g]."""
    H_g, W_g = expected_hw
    if isinstance(field, torch.Tensor):
        t = field.detach().to(dtype=torch.float32)
    else:
        t = torch.as_tensor(np.asarray(field), dtype=torch.float32)

    if t.ndim == 3:
        if t.shape[0] == 2 and t.shape[1:] == (H_g, W_g):
            t = t.unsqueeze(0)
        elif t.shape[:2] == (H_g, W_g) and t.shape[2] == 2:
            t = t.permute(2, 0, 1).unsqueeze(0)
        else:
            raise ValueError(f"Unexpected {name} shape {tuple(t.shape)} for grid {(H_g, W_g)}.")
    elif t.ndim == 4:
        if t.shape == (1, 2, H_g, W_g):
            pass
        elif t.shape == (1, H_g, W_g, 2):
            t = t.permute(0, 3, 1, 2)
        else:
            raise ValueError(f"Unexpected {name} shape {tuple(t.shape)} for grid {(H_g, W_g)}.")
    else:
        raise ValueError(f"Expected 3D or 4D {name}, got {tuple(t.shape)}.")

    if device is not None:
        t = t.to(device=device)
    return t.contiguous()


def _format_target_exit_masks(
    target_exit_masks: Optional[Dict[str, ArrayLike]],
    expected_hw: Tuple[int, int],
    device: Optional[Union[torch.device, str]] = None,
) -> Optional[Dict[str, torch.Tensor]]:
    """Normalize target_exit_masks values to BoolTensor[1, 1, H_g, W_g] or FloatTensor[1, 4]."""
    if target_exit_masks is None:
        return None
    H_g, W_g = expected_hw
    out: Dict[str, torch.Tensor] = {}
    for key, val in target_exit_masks.items():
        if isinstance(val, torch.Tensor):
            t = val.detach()
        else:
            t = torch.as_tensor(np.asarray(val))
        if t.ndim == 1 and t.numel() == 4:
            formatted = t.to(dtype=torch.float32).unsqueeze(0)
        elif t.ndim == 2 and t.shape == (1, 4):
            formatted = t.to(dtype=torch.float32)
        elif t.ndim == 2 and t.shape == (H_g, W_g):
            formatted = t.to(dtype=torch.bool).unsqueeze(0).unsqueeze(0)
        elif t.ndim == 3 and t.shape == (1, H_g, W_g):
            formatted = t.to(dtype=torch.bool).unsqueeze(0)
        elif t.ndim == 4 and t.shape == (1, 1, H_g, W_g):
            formatted = t.to(dtype=torch.bool)
        else:
            raise ValueError(
                f"Invalid target_exit_masks['{key}'] shape {tuple(t.shape)} for grid {(H_g, W_g)}."
            )
        if device is not None:
            formatted = formatted.to(device=device)
        out[key] = formatted
    return out


def compute_sdf_array(
    fluid_mask: np.ndarray,
    bounds_xy: Tuple[float, float, float, float],
) -> np.ndarray:
    """
    Compute physical 2D signed distance field in micrometers on [H_g, W_g] (row 0 = y_min).

    Positive values denote fluid interior; negative values denote solid walls/obstacles.
    """
    fluid = fluid_mask.astype(bool, copy=False)
    H_g, W_g = fluid.shape
    x_min, y_min, x_max, y_max = bounds_xy
    dx = (x_max - x_min) / max(W_g - 1, 1)
    dy = (y_max - y_min) / max(H_g - 1, 1)

    has_fluid = bool(fluid.any())
    has_solid = bool((~fluid).any())
    if not has_fluid:
        return np.full((H_g, W_g), -max(x_max - x_min, y_max - y_min), dtype=np.float32)
    if not has_solid:
        return np.full((H_g, W_g), max(x_max - x_min, y_max - y_min), dtype=np.float32)

    d_in = ndi.distance_transform_edt(fluid, sampling=(dy, dx))
    d_out = ndi.distance_transform_edt(~fluid, sampling=(dy, dx))
    half_cell = 0.5 * min(dx, dy)
    sdf = np.where(fluid, d_in - half_cell, -(d_out - half_cell))
    return sdf.astype(np.float32)


def build_sdf_from_binary_mask(
    fluid_mask: ArrayLike,
    bounds_xy: Union[Sequence[float], np.ndarray, torch.Tensor],
    flow_field_grid: Optional[ArrayLike] = None,
    taxis_field_grid: Optional[ArrayLike] = None,
    target_exit_masks: Optional[Dict[str, ArrayLike]] = None,
    device: Optional[Union[torch.device, str]] = None,
    channel_height_um: Optional[Union[float, ArrayLike]] = None,
) -> Geometry2D:
    """
    Build a Geometry2D(geom_type='sdf_mask') from a 2D binary fluid mask.

    Coordinate convention (matching SPEC.md §3.2):
        - Tensor shape [B=1, C, H_g, W_g] with align_corners=True
        - row 0 corresponds to y_min, row H_g - 1 corresponds to y_max
        - col 0 corresponds to x_min, col W_g - 1 corresponds to x_max
    """
    fluid = _to_bool_mask_2d(fluid_mask, name="fluid_mask")
    H_g, W_g = fluid.shape
    bounds_tuple = _parse_bounds_xy(bounds_xy)

    sdf_np = compute_sdf_array(fluid, bounds_tuple)
    sdf_grid = torch.from_numpy(sdf_np).unsqueeze(0).unsqueeze(0)  # [1, 1, H_g, W_g]
    sdf_bounds_xy = torch.tensor([list(bounds_tuple)], dtype=torch.float32)  # [1, 4]

    if device is not None:
        sdf_grid = sdf_grid.to(device=device)
        sdf_bounds_xy = sdf_bounds_xy.to(device=device)

    flow_t = (
        _to_vector_field_4d(flow_field_grid, (H_g, W_g), "flow_field_grid", device=device)
        if flow_field_grid is not None
        else None
    )
    taxis_t = (
        _to_vector_field_4d(taxis_field_grid, (H_g, W_g), "taxis_field_grid", device=device)
        if taxis_field_grid is not None
        else None
    )
    exits_t = _format_target_exit_masks(target_exit_masks, (H_g, W_g), device=device)
    h_2d, _ = _parse_channel_height_2d(channel_height_um, (H_g, W_g), fluid_mask=fluid)
    if h_2d is not None:
        height_t: Optional[torch.Tensor] = torch.from_numpy(h_2d.astype(np.float32)).unsqueeze(0).unsqueeze(0)
        if device is not None:
            height_t = height_t.to(device=device)
    else:
        height_t = None

    return Geometry2D(
        geom_type="sdf_mask",
        sdf_grid=sdf_grid,
        sdf_bounds_xy=sdf_bounds_xy,
        flow_field_grid=flow_t,
        taxis_field_grid=taxis_t,
        target_exit_masks=exits_t,
        height_grid_um=height_t,
    )


def _parabolic_profile_1d(mask_1d: np.ndarray) -> np.ndarray:
    """Compute unit-mean parabolic Poiseuille profiles over each 1D connected fluid segment."""
    prof = np.zeros(mask_1d.shape, dtype=np.float64)
    n = len(mask_1d)
    i = 0
    while i < n:
        if not mask_1d[i]:
            i += 1
            continue
        j = i
        while j < n and mask_1d[j]:
            j += 1
        length = j - i
        if length >= 3:
            s = (np.arange(length, dtype=np.float64) + 0.5) / float(length) * 2.0 - 1.0
            seg = np.maximum(1.0 - s * s, 1e-3)
            seg /= seg.mean()
        else:
            seg = np.ones(length, dtype=np.float64)
        prof[i:j] = seg
        i = j
    return prof


def _brinkman_unit_mean_from_s(
    s_abs: np.ndarray,
    lam: Union[float, np.ndarray],
) -> np.ndarray:
    """
    Evaluate analytical 1D Brinkman-Poiseuille velocity profile normalized to unit cross-sectional mean:
        u(y) = [1 - cosh(2 * lam * y / W) / cosh(lam)] / [1 - tanh(lam) / lam]
    for s_abs = |2 * y / W| in [0, 1] and lam = sqrt(c_B) * W / (2 * H) >= 0.
    Uses overflow-safe exponentials for large lam and exact Taylor series for lam < 1e-3.
    """
    s = np.clip(np.asarray(s_abs, dtype=np.float64), 0.0, 1.0)
    lam_arr = np.asarray(lam, dtype=np.float64)
    lam_hi = np.maximum(lam_arr, 1e-3)
    cosh_ratio = np.exp(lam_hi * (s - 1.0)) * (1.0 + np.exp(-2.0 * lam_hi * s)) / (1.0 + np.exp(-2.0 * lam_hi))
    num_hi = 1.0 - cosh_ratio
    den_hi = 1.0 - np.tanh(lam_hi) / lam_hi
    prof_hi = num_hi / np.maximum(den_hi, 1e-15)

    lam_lo = np.minimum(np.maximum(lam_arr, 0.0), 1e-3)
    lam2 = lam_lo * lam_lo
    prof_lo = 1.5 * (1.0 - s * s) * (1.0 + (lam2 / 12.0) * (1.0 + s * s)) / (1.0 + 0.1 * lam2)
    return np.where(lam_arr >= 1e-3, prof_hi, prof_lo)


def _brinkman_profile_1d(
    mask_1d: np.ndarray,
    cell_spacing: float,
    h_1d: np.ndarray,
    brinkman_coeff: float,
) -> np.ndarray:
    """Compute unit-mean 1D Brinkman-Poiseuille inlet profiles over each connected fluid segment."""
    if brinkman_coeff <= 0.0:
        return _parabolic_profile_1d(mask_1d)
    prof = np.zeros(mask_1d.shape, dtype=np.float64)
    n = len(mask_1d)
    sqrt_cb = float(np.sqrt(brinkman_coeff))
    i = 0
    while i < n:
        if not mask_1d[i]:
            i += 1
            continue
        j = i
        while j < n and mask_1d[j]:
            j += 1
        length = j - i
        if length >= 3:
            s = np.abs((np.arange(length, dtype=np.float64) + 0.5) / float(length) * 2.0 - 1.0)
            w_seg = max(float(length) * float(cell_spacing), 1e-6)
            h_seg = max(float(np.mean(h_1d[i:j])), 2.0)
            lam = 0.5 * sqrt_cb * w_seg / h_seg
            seg = np.maximum(_brinkman_unit_mean_from_s(s, lam), 1e-3)
            seg /= seg.mean()
        else:
            seg = np.ones(length, dtype=np.float64)
        prof[i:j] = seg
        i = j
    return prof


def _extend_height_from_fluid(h_arr: np.ndarray, fluid: np.ndarray) -> np.ndarray:
    """Fill non-fluid cells of a 2D height map with nearest-fluid-cell height values."""
    if fluid.all() or (not fluid.any()):
        return h_arr
    _, nearest_idx = ndi.distance_transform_edt(~fluid, return_distances=True, return_indices=True)
    out = h_arr.copy()
    out[~fluid] = h_arr[nearest_idx[0][~fluid], nearest_idx[1][~fluid]]
    return out


def _parse_channel_height_2d(
    channel_height_um: Optional[Union[float, ArrayLike]],
    expected_hw: Tuple[int, int],
    fluid_mask: Optional[np.ndarray] = None,
) -> Tuple[Optional[np.ndarray], bool]:
    """
    Validate and convert optional channel_height_um into a clamped (>= 2.0 um) 2D float64 array [ny, nx].

    Returns:
        (h_2d, is_x_invariant): h_2d is None when channel_height_um is None; is_x_invariant is True when
        channel_height_um is scalar or constant along x.
    """
    if channel_height_um is None:
        return None, True

    if isinstance(channel_height_um, torch.Tensor):
        arr = channel_height_um.detach().cpu().to(dtype=torch.float64).numpy()
    else:
        arr = np.asarray(channel_height_um, dtype=np.float64)

    while arr.ndim > 2 and arr.shape[0] == 1:
        arr = arr[0]

    if arr.ndim == 0 or arr.size == 1:
        val = float(arr.reshape(-1)[0])
        if not np.isfinite(val) or val <= 0.0:
            raise ValueError(f"channel_height_um must be a positive finite value in um, got {val}.")
        val_clamped = max(val, 2.0)
        return np.full(expected_hw, val_clamped, dtype=np.float64), True

    if arr.ndim != 2 or arr.shape != expected_hw:
        raise ValueError(
            f"Expected channel_height_um to be a positive scalar or 2D map of shape {expected_hw}, got {arr.shape}."
        )

    if fluid_mask is not None and fluid_mask.any():
        h_fluid = arr[fluid_mask]
        if not np.isfinite(h_fluid).all() or (h_fluid <= 0.0).any():
            raise ValueError("2D channel_height_um must be finite and strictly positive on all fluid cells.")
        h_clean = arr.copy()
        invalid_solid = (~fluid_mask) & ((~np.isfinite(h_clean)) | (h_clean <= 0.0))
        if invalid_solid.any():
            h_clean = _extend_height_from_fluid(h_clean, fluid_mask)
    else:
        if not np.isfinite(arr).all() or (arr <= 0.0).any():
            raise ValueError("2D channel_height_um must contain positive finite values.")
        h_clean = arr

    h_clamped = np.maximum(h_clean.astype(np.float64, copy=False), 2.0)
    is_x_inv = bool(np.allclose(h_clamped, h_clamped[:, :1], rtol=1e-6, atol=1e-6))
    return h_clamped, is_x_inv


def _filter_connected_fluid(
    fluid: np.ndarray,
    inlet: np.ndarray,
    outlet: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep only 4-connected fluid components reaching both an inlet and an outlet."""
    labels, n_comp = ndi.label(fluid, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=int))
    if n_comp == 0:
        raise ValueError("fluid_mask contains no True fluid cells.")
    keep = np.zeros_like(fluid)
    for c in range(1, n_comp + 1):
        comp = labels == c
        if (comp & inlet).any() and (comp & outlet).any():
            keep |= comp
    if not keep.any():
        raise ValueError("No connected fluid component connects inlet_mask to outlet_mask.")
    return keep, inlet & keep, outlet & keep


def _solve_mac_stokes_core(
    fluid: np.ndarray,
    inlet: np.ndarray,
    outlet: np.ndarray,
    dx: float,
    dy: float,
    inlet_velocity: Tuple[float, float],
    channel_height_um: Optional[Union[float, ArrayLike]] = None,
    brinkman_coeff: float = 12.0,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """
    Solve nonsingular 2D / 2.5D depth-averaged Brinkman-Stokes staggered MAC-grid system on fluid_mask.

    When channel_height_um is provided (positive scalar H or 2D map H(x, y) in um), enforces exact 3D
    volumetric continuity div(H(x, y) * u_bar) = 0 by solving for normalized volumetric flux
    q = (H / H_ref) * u_bar (div(q) = 0) with Hele-Shaw / Brinkman thin-layer resistance
    -(brinkman_coeff * H_ref / H^3) * q, then recovering depth-averaged velocity u_bar = (H_ref / H) * q.

    Returns:
        u_cell: [ny, nx] x-velocity (depth-averaged u_bar)
        v_cell: [ny, nx] y-velocity (depth-averaged v_bar)
        psi_c: Optional [ny, nx] cell-centered volumetric-flux streamfunction (q = curl_2d(psi_c))
    """
    ny, nx = fluid.shape
    vx_in, vy_in = float(inlet_velocity[0]), float(inlet_velocity[1])
    cb = float(brinkman_coeff)
    if not np.isfinite(cb) or cb < 0.0:
        raise ValueError(f"brinkman_coeff must be finite and >= 0, got {brinkman_coeff}.")
    h_cell, _ = _parse_channel_height_2d(channel_height_um, (ny, nx), fluid_mask=fluid)
    var_h = False
    h_ref = 1.0
    if h_cell is not None:
        h_in_vals = h_cell[inlet & fluid] if (inlet & fluid).any() else h_cell[fluid]
        h_ref = float(np.median(h_in_vals)) if h_in_vals.size > 0 else float(np.median(h_cell))
        h_ref = max(h_ref, 2.0)
        var_h = not bool(np.allclose(h_cell[fluid], h_ref, rtol=1e-5, atol=1e-5))

    # Classify inlet and outlet components: domain-boundary vs strictly interior
    # Domain-boundary outlets use open p_ext=0 faces; interior outlets pin p=0 on outlet cells.
    out_labels, n_out_comp = ndi.label(outlet, structure=np.ones((3, 3), dtype=int))
    interior_outlet_cells = np.zeros_like(outlet)

    u_out_left = np.zeros((ny, nx + 1), dtype=bool)
    u_out_right = np.zeros((ny, nx + 1), dtype=bool)
    v_out_bot = np.zeros((ny + 1, nx), dtype=bool)
    v_out_top = np.zeros((ny + 1, nx), dtype=bool)

    for c in range(1, n_out_comp + 1):
        comp = out_labels == c
        touches_l = bool((comp[:, 0] & fluid[:, 0] & ~inlet[:, 0]).any())
        touches_r = bool((comp[:, nx - 1] & fluid[:, nx - 1] & ~inlet[:, nx - 1]).any())
        touches_b = bool((comp[0, :] & fluid[0, :] & ~inlet[0, :]).any())
        touches_t = bool((comp[ny - 1, :] & fluid[ny - 1, :] & ~inlet[ny - 1, :]).any())
        if not (touches_l or touches_r or touches_b or touches_t):
            interior_outlet_cells |= comp
        else:
            if touches_l:
                u_out_left[comp[:, 0] & ~inlet[:, 0], 0] = True
            if touches_r:
                u_out_right[comp[:, nx - 1] & ~inlet[:, nx - 1], nx] = True
            if touches_b:
                v_out_bot[0, comp[0, :] & ~inlet[0, :]] = True
            if touches_t:
                v_out_top[ny, comp[ny - 1, :] & ~inlet[ny - 1, :]] = True

    # Classify inlet components
    in_labels, n_in_comp = ndi.label(inlet, structure=np.ones((3, 3), dtype=int))
    interior_inlet_cells = np.zeros_like(inlet)
    u_is_dir = np.zeros((ny, nx + 1), dtype=bool)
    u_dir_val = np.zeros((ny, nx + 1), dtype=np.float64)
    v_is_dir = np.zeros((ny + 1, nx), dtype=bool)
    v_dir_val = np.zeros((ny + 1, nx), dtype=np.float64)

    for c in range(1, n_in_comp + 1):
        comp = in_labels == c
        touches_l = bool((comp[:, 0] & fluid[:, 0]).any())
        touches_r = bool((comp[:, nx - 1] & fluid[:, nx - 1]).any())
        touches_b = bool((comp[0, :] & fluid[0, :]).any())
        touches_t = bool((comp[ny - 1, :] & fluid[ny - 1, :]).any())
        if not (touches_l or touches_r or touches_b or touches_t):
            interior_inlet_cells |= comp
        else:
            if touches_l:
                m = comp[:, 0] & fluid[:, 0]
                prof = (
                    _brinkman_profile_1d(m, dy, h_cell[:, 0], cb)
                    if (h_cell is not None and cb > 0.0)
                    else _parabolic_profile_1d(m)
                )
                u_is_dir[m, 0] = True
                u_dir_val[m, 0] = vx_in * prof[m]
            if touches_r:
                m = comp[:, nx - 1] & fluid[:, nx - 1]
                prof = (
                    _brinkman_profile_1d(m, dy, h_cell[:, nx - 1], cb)
                    if (h_cell is not None and cb > 0.0)
                    else _parabolic_profile_1d(m)
                )
                u_is_dir[m, nx] = True
                u_dir_val[m, nx] = vx_in * prof[m]
            if touches_b:
                m = comp[0, :] & fluid[0, :]
                prof = (
                    _brinkman_profile_1d(m, dx, h_cell[0, :], cb)
                    if (h_cell is not None and cb > 0.0)
                    else _parabolic_profile_1d(m)
                )
                v_is_dir[0, m] = True
                v_dir_val[0, m] = vy_in * prof[m]
            if touches_t:
                m = comp[ny - 1, :] & fluid[ny - 1, :]
                prof = (
                    _brinkman_profile_1d(m, dx, h_cell[ny - 1, :], cb)
                    if (h_cell is not None and cb > 0.0)
                    else _parabolic_profile_1d(m)
                )
                v_is_dir[ny, m] = True
                v_dir_val[ny, m] = vy_in * prof[m]

    # Active fluid cells (exclude interior inlet cells where velocity is prescribed)
    fluid_solve = fluid & (~interior_inlet_cells)
    p_active = fluid_solve & (~interior_outlet_cells)

    # Active interior faces
    u_active = np.zeros((ny, nx + 1), dtype=bool)
    u_active[:, 1:nx] = fluid_solve[:, :-1] & fluid_solve[:, 1:]
    u_active |= u_out_left | u_out_right

    v_active = np.zeros((ny + 1, nx), dtype=bool)
    v_active[1:ny, :] = fluid_solve[:-1, :] & fluid_solve[1:, :]
    v_active |= v_out_bot | v_out_top

    # Interior inlet faces touching fluid_solve
    if interior_inlet_cells.any():
        m_il = interior_inlet_cells[:, :-1] & fluid_solve[:, 1:]
        u_is_dir[:, 1:nx][m_il] = True
        u_dir_val[:, 1:nx][m_il] = vx_in
        m_ir = fluid_solve[:, :-1] & interior_inlet_cells[:, 1:]
        u_is_dir[:, 1:nx][m_ir] = True
        u_dir_val[:, 1:nx][m_ir] = vx_in
        m_ib = interior_inlet_cells[:-1, :] & fluid_solve[1:, :]
        v_is_dir[1:ny, :][m_ib] = True
        v_dir_val[1:ny, :][m_ib] = vy_in
        m_it = fluid_solve[:-1, :] & interior_inlet_cells[1:, :]
        v_is_dir[1:ny, :][m_it] = True
        v_dir_val[1:ny, :][m_it] = vy_in

    # Indexing
    u_idx = np.full((ny, nx + 1), -1, dtype=np.int64)
    n_u = int(u_active.sum())
    u_idx[u_active] = np.arange(n_u)

    v_idx = np.full((ny + 1, nx), -1, dtype=np.int64)
    n_v = int(v_active.sum())
    v_idx[v_active] = np.arange(n_u, n_u + n_v)

    p_idx = np.full((ny, nx), -1, dtype=np.int64)
    n_p = int(p_active.sum())
    p_idx[p_active] = np.arange(n_u + n_v, n_u + n_v + n_p)

    N = n_u + n_v + n_p
    if N == 0:
        raise ValueError("Stokes system has zero unknowns; check fluid_mask, inlet_mask, and outlet_mask.")

    inv_dx = 1.0 / dx
    inv_dy = 1.0 / dy
    inv_dx2 = inv_dx * inv_dx
    inv_dy2 = inv_dy * inv_dy

    if h_cell is not None:
        h_u = np.empty((ny, nx + 1), dtype=np.float64)
        h_u[:, 1:nx] = 0.5 * (h_cell[:, :-1] + h_cell[:, 1:])
        h_u[:, 0] = h_cell[:, 0]
        h_u[:, nx] = h_cell[:, nx - 1]
        h_u = np.maximum(h_u, 2.0)

        h_v = np.empty((ny + 1, nx), dtype=np.float64)
        h_v[1:ny, :] = 0.5 * (h_cell[:-1, :] + h_cell[1:, :])
        h_v[0, :] = h_cell[0, :]
        h_v[ny, :] = h_cell[ny - 1, :]
        h_v = np.maximum(h_v, 2.0)
    else:
        h_u = None
        h_v = None

    # Velocity recovery factors s_u = H_ref / H_u, s_v = H_ref / H_v so u_bar = s_u * q_x, v_bar = s_v * q_y
    su = (h_ref / h_u) if (var_h and h_u is not None) else np.ones((ny, nx + 1), dtype=np.float64)
    sv = (h_ref / h_v) if (var_h and h_v is not None) else np.ones((ny + 1, nx), dtype=np.float64)
    q_u_dir = u_dir_val / su
    q_v_dir = v_dir_val / sv

    rows_list = []
    cols_list = []
    vals_list = []
    rhs = np.zeros(N, dtype=np.float64)

    def _emit(r_arr: np.ndarray, c_arr: np.ndarray, v_arr: np.ndarray) -> None:
        if r_arr.size > 0:
            rows_list.append(r_arr)
            cols_list.append(c_arr)
            vals_list.append(v_arr)

    # ---------------- Vectorized U-momentum: -Delta(su * q_x) + (c_B / H_u^2)*(su * q_x) + dp/dx = 0 ----------------
    u_diag = np.zeros((ny, nx + 1), dtype=np.float64)

    # x-stencil for u:
    # interior u-faces (not open outlet) get 2*inv_dx2 on diagonal; open outlet faces get 1*inv_dx2
    u_is_int_x = u_active & (~u_out_left) & (~u_out_right)
    u_diag[u_is_int_x] += 2.0 * inv_dx2
    u_diag[u_out_left | u_out_right] += 1.0 * inv_dx2

    # link j -> j+1
    m_u_r = u_active[:, :-1] & (~u_out_right[:, :-1]) & u_active[:, 1:]
    _emit(u_idx[:, :-1][m_u_r], u_idx[:, 1:][m_u_r], -inv_dx2 * su[:, 1:][m_u_r])
    m_u_r_dir = u_active[:, :-1] & (~u_out_right[:, :-1]) & u_is_dir[:, 1:]
    if m_u_r_dir.any():
        np.add.at(rhs, u_idx[:, :-1][m_u_r_dir], inv_dx2 * u_dir_val[:, 1:][m_u_r_dir])

    # link j -> j-1
    m_u_l = u_active[:, 1:] & (~u_out_left[:, 1:]) & u_active[:, :-1]
    _emit(u_idx[:, 1:][m_u_l], u_idx[:, :-1][m_u_l], -inv_dx2 * su[:, :-1][m_u_l])
    m_u_l_dir = u_active[:, 1:] & (~u_out_left[:, 1:]) & u_is_dir[:, :-1]
    if m_u_l_dir.any():
        np.add.at(rhs, u_idx[:, 1:][m_u_l_dir], inv_dx2 * u_dir_val[:, :-1][m_u_l_dir])

    # y-stencil for u (top neighbor i+1, bottom neighbor i-1):
    # Top neighbor i+1 (for i < ny - 1)
    has_top_act = np.zeros((ny, nx + 1), dtype=bool)
    has_top_act[:-1, :] = u_active[:-1, :] & u_active[1:, :]
    _emit(u_idx[:-1, :][has_top_act[:-1, :]], u_idx[1:, :][has_top_act[:-1, :]], -inv_dy2 * su[1:, :][has_top_act[:-1, :]])
    u_diag[has_top_act] += inv_dy2

    has_top_dir = np.zeros((ny, nx + 1), dtype=bool)
    has_top_dir[:-1, :] = u_active[:-1, :] & u_is_dir[1:, :]
    if has_top_dir.any():
        u_diag[has_top_dir] += inv_dy2
        np.add.at(rhs, u_idx[has_top_dir], inv_dy2 * u_dir_val[1:, :][has_top_dir[:-1, :]])

    # Wall/outlet top neighbor: open outlet at top edge uses Neumann (0), else no-slip ghost u_ghost = -2*u (+3*inv_dy2)
    top_wall = u_active & (~has_top_act) & (~has_top_dir)
    top_is_open = np.zeros((ny, nx + 1), dtype=bool)
    top_is_open[ny - 1, 1:nx] = v_out_top[ny, :-1] & v_out_top[ny, 1:]
    u_diag[top_wall & (~top_is_open)] += 3.0 * inv_dy2

    # Bottom neighbor i-1 (for i > 0)
    has_bot_act = np.zeros((ny, nx + 1), dtype=bool)
    has_bot_act[1:, :] = u_active[1:, :] & u_active[:-1, :]
    _emit(u_idx[1:, :][has_bot_act[1:, :]], u_idx[:-1, :][has_bot_act[1:, :]], -inv_dy2 * su[:-1, :][has_bot_act[1:, :]])
    u_diag[has_bot_act] += inv_dy2

    has_bot_dir = np.zeros((ny, nx + 1), dtype=bool)
    has_bot_dir[1:, :] = u_active[1:, :] & u_is_dir[:-1, :]
    if has_bot_dir.any():
        u_diag[has_bot_dir] += inv_dy2
        np.add.at(rhs, u_idx[has_bot_dir], inv_dy2 * u_dir_val[:-1, :][has_bot_dir[1:, :]])

    bot_wall = u_active & (~has_bot_act) & (~has_bot_dir)
    bot_is_open = np.zeros((ny, nx + 1), dtype=bool)
    bot_is_open[0, 1:nx] = v_out_bot[0, :-1] & v_out_bot[0, 1:]
    u_diag[bot_wall & (~bot_is_open)] += 3.0 * inv_dy2

    # Column-scale diagonal by s_u = H_ref / H_u and add 2.5D Brinkman vertical drag +(c_B / H_u^2) * s_u
    u_diag[u_active] *= su[u_active]
    if h_u is not None and cb > 0.0:
        u_diag[u_active] += (cb / (h_u[u_active] ** 2)) * su[u_active]

    # Emit U diagonal
    _emit(u_idx[u_active], u_idx[u_active], u_diag[u_active])

    # Pressure gradient dp/dx in U momentum: (p[i, j] - p[i, j-1]) / dx
    m_pr = u_active[:, :nx] & p_active
    _emit(u_idx[:, :nx][m_pr], p_idx[m_pr], np.full(int(m_pr.sum()), inv_dx))
    m_pl = u_active[:, 1:] & p_active
    _emit(u_idx[:, 1:][m_pl], p_idx[m_pl], np.full(int(m_pl.sum()), -inv_dx))

    # ---------------- Vectorized V-momentum: -Delta(sv * q_y) + (c_B / H_v^2)*(sv * q_y) + dp/dy = 0 ----------------
    v_diag = np.zeros((ny + 1, nx), dtype=np.float64)

    v_is_int_y = v_active & (~v_out_bot) & (~v_out_top)
    v_diag[v_is_int_y] += 2.0 * inv_dy2
    v_diag[v_out_bot | v_out_top] += 1.0 * inv_dy2

    # link i -> i+1
    m_v_u = v_active[:-1, :] & (~v_out_top[:-1, :]) & v_active[1:, :]
    _emit(v_idx[:-1, :][m_v_u], v_idx[1:, :][m_v_u], -inv_dy2 * sv[1:, :][m_v_u])
    m_v_u_dir = v_active[:-1, :] & (~v_out_top[:-1, :]) & v_is_dir[1:, :]
    if m_v_u_dir.any():
        np.add.at(rhs, v_idx[:-1, :][m_v_u_dir], inv_dy2 * v_dir_val[1:, :][m_v_u_dir])

    # link i -> i-1
    m_v_d = v_active[1:, :] & (~v_out_bot[1:, :]) & v_active[:-1, :]
    _emit(v_idx[1:, :][m_v_d], v_idx[:-1, :][m_v_d], -inv_dy2 * sv[:-1, :][m_v_d])
    m_v_d_dir = v_active[1:, :] & (~v_out_bot[1:, :]) & v_is_dir[:-1, :]
    if m_v_d_dir.any():
        np.add.at(rhs, v_idx[1:, :][m_v_d_dir], inv_dy2 * v_dir_val[:-1, :][m_v_d_dir])

    # x-stencil for v (right neighbor j+1, left neighbor j-1)
    has_vr_act = np.zeros((ny + 1, nx), dtype=bool)
    has_vr_act[:, :-1] = v_active[:, :-1] & v_active[:, 1:]
    _emit(v_idx[:, :-1][has_vr_act[:, :-1]], v_idx[:, 1:][has_vr_act[:, :-1]], -inv_dx2 * sv[:, 1:][has_vr_act[:, :-1]])
    v_diag[has_vr_act] += inv_dx2

    has_vr_dir = np.zeros((ny + 1, nx), dtype=bool)
    has_vr_dir[:, :-1] = v_active[:, :-1] & v_is_dir[:, 1:]
    if has_vr_dir.any():
        v_diag[has_vr_dir] += inv_dx2
        np.add.at(rhs, v_idx[has_vr_dir], inv_dx2 * v_dir_val[:, 1:][has_vr_dir[:, :-1]])

    vr_wall = v_active & (~has_vr_act) & (~has_vr_dir)
    vr_is_open = np.zeros((ny + 1, nx), dtype=bool)
    vr_is_open[1:ny, nx - 1] = u_out_right[:-1, nx] & u_out_right[1:, nx]
    v_diag[vr_wall & (~vr_is_open)] += 3.0 * inv_dx2

    has_vl_act = np.zeros((ny + 1, nx), dtype=bool)
    has_vl_act[:, 1:] = v_active[:, 1:] & v_active[:, :-1]
    _emit(v_idx[:, 1:][has_vl_act[:, 1:]], v_idx[:, :-1][has_vl_act[:, 1:]], -inv_dx2 * sv[:, :-1][has_vl_act[:, 1:]])
    v_diag[has_vl_act] += inv_dx2

    has_vl_dir = np.zeros((ny + 1, nx), dtype=bool)
    has_vl_dir[:, 1:] = v_active[:, 1:] & v_is_dir[:, :-1]
    if has_vl_dir.any():
        v_diag[has_vl_dir] += inv_dx2
        np.add.at(rhs, v_idx[has_vl_dir], inv_dx2 * v_dir_val[:, :-1][has_vl_dir[:, 1:]])

    vl_wall = v_active & (~has_vl_act) & (~has_vl_dir)
    vl_is_open = np.zeros((ny + 1, nx), dtype=bool)
    vl_is_open[1:ny, 0] = u_out_left[:-1, 0] & u_out_left[1:, 0]
    v_diag[vl_wall & (~vl_is_open)] += 3.0 * inv_dx2

    # Column-scale diagonal by s_v = H_ref / H_v and add 2.5D Brinkman vertical drag +(c_B / H_v^2) * s_v
    v_diag[v_active] *= sv[v_active]
    if h_v is not None and cb > 0.0:
        v_diag[v_active] += (cb / (h_v[v_active] ** 2)) * sv[v_active]

    _emit(v_idx[v_active], v_idx[v_active], v_diag[v_active])

    # Pressure gradient dp/dy in V momentum: (p[i, j] - p[i-1, j]) / dy
    m_pu = v_active[:ny, :] & p_active
    _emit(v_idx[:ny, :][m_pu], p_idx[m_pu], np.full(int(m_pu.sum()), inv_dy))
    m_pd = v_active[1:, :] & p_active
    _emit(v_idx[1:, :][m_pd], p_idx[m_pd], np.full(int(m_pd.sum()), -inv_dy))

    # ---------------- Vectorized Continuity: div(q) = 0 on p_active ----------------
    # +q_x[i, j+1]/dx
    m_cr_act = p_active & u_active[:, 1:]
    _emit(p_idx[m_cr_act], u_idx[:, 1:][m_cr_act], np.full(int(m_cr_act.sum()), inv_dx))
    m_cr_dir = p_active & u_is_dir[:, 1:]
    if m_cr_dir.any():
        np.add.at(rhs, p_idx[m_cr_dir], -inv_dx * q_u_dir[:, 1:][m_cr_dir])

    # -q_x[i, j]/dx
    m_cl_act = p_active & u_active[:, :nx]
    _emit(p_idx[m_cl_act], u_idx[:, :nx][m_cl_act], np.full(int(m_cl_act.sum()), -inv_dx))
    m_cl_dir = p_active & u_is_dir[:, :nx]
    if m_cl_dir.any():
        np.add.at(rhs, p_idx[m_cl_dir], inv_dx * q_u_dir[:, :nx][m_cl_dir])

    # +q_y[i+1, j]/dy
    m_cu_act = p_active & v_active[1:, :]
    _emit(p_idx[m_cu_act], v_idx[1:, :][m_cu_act], np.full(int(m_cu_act.sum()), inv_dy))
    m_cu_dir = p_active & v_is_dir[1:, :]
    if m_cu_dir.any():
        np.add.at(rhs, p_idx[m_cu_dir], -inv_dy * q_v_dir[1:, :][m_cu_dir])

    # -q_y[i, j]/dy
    m_cd_act = p_active & v_active[:ny, :]
    _emit(p_idx[m_cd_act], v_idx[:ny, :][m_cd_act], np.full(int(m_cd_act.sum()), -inv_dy))
    m_cd_dir = p_active & v_is_dir[:ny, :]
    if m_cd_dir.any():
        np.add.at(rhs, p_idx[m_cd_dir], inv_dy * q_v_dir[:ny, :][m_cd_dir])

    all_rows = np.concatenate(rows_list)
    all_cols = np.concatenate(cols_list)
    all_vals = np.concatenate(vals_list)
    A = sp.csc_matrix((all_vals, (all_rows, all_cols)), shape=(N, N))

    sol = spla.spsolve(A, rhs)
    if not np.isfinite(sol).all():
        raise RuntimeError("Stokes linear solver produced non-finite solution (singular or ill-conditioned mask).")

    u_face = np.zeros((ny, nx + 1), dtype=np.float64)
    u_face[u_active] = sol[:n_u]
    u_face[u_is_dir] = q_u_dir[u_is_dir]

    v_face = np.zeros((ny + 1, nx), dtype=np.float64)
    v_face[v_active] = sol[n_u : n_u + n_v]
    v_face[v_is_dir] = q_v_dir[v_is_dir]

    s_cell = (h_ref / np.maximum(h_cell, 2.0)) if (var_h and h_cell is not None) else 1.0

    # Check if MAC volumetric-flux divergence is globally zero (true whenever outlets are domain-boundary open faces)
    div_mac = (u_face[:, 1:] - u_face[:, :-1]) * inv_dx + (v_face[1:, :] - v_face[:-1, :]) * inv_dy
    global_div_free = (not interior_outlet_cells.any()) and (not interior_inlet_cells.any()) and (
        np.abs(div_mac).max() < 1e-7
    )

    if global_div_free:
        # Integrate vertex volumetric-flux streamfunction psi_v[ny+1, nx+1] for exact zero central-diff flux divergence
        psi_v = np.zeros((ny + 1, nx + 1), dtype=np.float64)
        vis = np.zeros((ny + 1, nx + 1), dtype=bool)
        q: deque[Tuple[int, int]] = deque([(0, 0)])
        vis[0, 0] = True
        while q:
            ci, cj = q.popleft()
            val = psi_v[ci, cj]
            if ci < ny and not vis[ci + 1, cj]:
                vis[ci + 1, cj] = True
                psi_v[ci + 1, cj] = val + u_face[ci, cj] * dy
                q.append((ci + 1, cj))
            if ci > 0 and not vis[ci - 1, cj]:
                vis[ci - 1, cj] = True
                psi_v[ci - 1, cj] = val - u_face[ci - 1, cj] * dy
                q.append((ci - 1, cj))
            if cj < nx and not vis[ci, cj + 1]:
                vis[ci, cj + 1] = True
                psi_v[ci, cj + 1] = val - v_face[ci, cj] * dx
                q.append((ci, cj + 1))
            if cj > 0 and not vis[ci, cj - 1]:
                vis[ci, cj - 1] = True
                psi_v[ci, cj - 1] = val + v_face[ci, cj - 1] * dx
                q.append((ci, cj - 1))

        psi_c = 0.25 * (psi_v[:-1, :-1] + psi_v[1:, :-1] + psi_v[:-1, 1:] + psi_v[1:, 1:])
        q_cell_x, q_cell_y = _velocity_from_streamfunction(psi_c, dx, dy)
        u_cell = q_cell_x * s_cell
        v_cell = q_cell_y * s_cell
        u_cell[~fluid] = 0.0
        v_cell[~fluid] = 0.0
        return u_cell, v_cell, psi_c

    # Fallback for strictly interior sinks/sources: cell-averaged MAC faces + SPD streamfunction projection
    q_cell_x = 0.5 * (u_face[:, :-1] + u_face[:, 1:])
    q_cell_y = 0.5 * (v_face[:-1, :] + v_face[1:, :])
    if interior_inlet_cells.any():
        in_scale = (h_cell[interior_inlet_cells] / h_ref) if (var_h and h_cell is not None) else 1.0
        q_cell_x[interior_inlet_cells] = vx_in * in_scale
        q_cell_y[interior_inlet_cells] = vy_in * in_scale
    q_cell_x[~fluid] = 0.0
    q_cell_y[~fluid] = 0.0

    psi_c = _fit_central_streamfunction(q_cell_x, q_cell_y, fluid, dx, dy)
    q_proj_x, q_proj_y = _velocity_from_streamfunction(psi_c, dx, dy)
    u_proj = q_proj_x * s_cell
    v_proj = q_proj_y * s_cell
    u_proj[~fluid] = 0.0
    v_proj[~fluid] = 0.0
    return u_proj, v_proj, psi_c


def _fit_central_streamfunction(
    u_cell: np.ndarray,
    v_cell: np.ndarray,
    fluid: np.ndarray,
    dx: float,
    dy: float,
) -> np.ndarray:
    """Fit a smooth cell-centered streamfunction psi_c matching (u_cell, v_cell) in least squares."""
    ny, nx = u_cell.shape
    N = ny * nx

    if ny >= 3:
        ii, jj = np.meshgrid(np.arange(1, ny - 1), np.arange(nx), indexing="ij")
        r_y = (ii * nx + jj).ravel()
        c_yp = ((ii + 1) * nx + jj).ravel()
        c_ym = ((ii - 1) * nx + jj).ravel()
        Dy = sp.csc_matrix(
            (
                np.concatenate([np.full(r_y.size, 0.5 / dy), np.full(r_y.size, -0.5 / dy)]),
                (np.concatenate([r_y, r_y]), np.concatenate([c_yp, c_ym])),
            ),
            shape=(N, N),
        )
    else:
        Dy = sp.csc_matrix((N, N))

    if nx >= 3:
        ii2, jj2 = np.meshgrid(np.arange(ny), np.arange(1, nx - 1), indexing="ij")
        r_x = (ii2 * nx + jj2).ravel()
        c_xp = (ii2 * nx + (jj2 + 1)).ravel()
        c_xm = (ii2 * nx + (jj2 - 1)).ravel()
        Dx = sp.csc_matrix(
            (
                np.concatenate([np.full(r_x.size, 0.5 / dx), np.full(r_x.size, -0.5 / dx)]),
                (np.concatenate([r_x, r_x]), np.concatenate([c_xp, c_xm])),
            ),
            shape=(N, N),
        )
    else:
        Dx = sp.csc_matrix((N, N))

    w = np.where(fluid.ravel(), 1.0, 0.25)
    W = sp.diags(w)
    A = Dy.T @ W @ Dy + Dx.T @ W @ Dx + 1e-10 * sp.eye(N, format="csc")
    rhs = Dy.T @ (w * u_cell.ravel()) - Dx.T @ (w * v_cell.ravel())
    psi = spla.spsolve(A, rhs)
    return psi.reshape(ny, nx)


def _velocity_from_streamfunction(psi_c: np.ndarray, dx: float, dy: float) -> Tuple[np.ndarray, np.ndarray]:
    """Compute central-difference (u, v) from cell-centered streamfunction psi_c."""
    ny, nx = psi_c.shape
    u_cell = np.zeros((ny, nx), dtype=np.float64)
    v_cell = np.zeros((ny, nx), dtype=np.float64)
    if ny >= 3:
        u_cell[1:-1, :] = (psi_c[2:, :] - psi_c[:-2, :]) / (2.0 * dy)
        u_cell[0, :] = (psi_c[1, :] - psi_c[0, :]) / dy
        u_cell[-1, :] = (psi_c[-1, :] - psi_c[-2, :]) / dy
    elif ny == 2:
        u_cell[:, :] = (psi_c[1:2, :] - psi_c[0:1, :]) / dy
    if nx >= 3:
        v_cell[:, 1:-1] = -(psi_c[:, 2:] - psi_c[:, :-2]) / (2.0 * dx)
        v_cell[:, 0] = -(psi_c[:, 1] - psi_c[:, 0]) / dx
        v_cell[:, -1] = -(psi_c[:, -1] - psi_c[:, -2]) / dx
    elif nx == 2:
        v_cell[:, :] = -(psi_c[:, 1:2] - psi_c[:, 0:1]) / dx
    return u_cell, v_cell


def _compute_interior_central_divergence(
    u: np.ndarray,
    v: np.ndarray,
    fluid: np.ndarray,
    dx: float,
    dy: float,
) -> np.ndarray:
    """Compute central-difference divergence on interior fluid cells (all 4 neighbors also fluid)."""
    ny, nx = fluid.shape
    if ny < 3 or nx < 3:
        return np.zeros((0,), dtype=np.float64)
    int_mask = fluid[1:-1, 1:-1] & fluid[:-2, 1:-1] & fluid[2:, 1:-1] & fluid[1:-1, :-2] & fluid[1:-1, 2:]
    if not int_mask.any():
        return np.zeros((0,), dtype=np.float64)
    div = (u[1:-1, 2:] - u[1:-1, :-2]) / (2.0 * dx) + (v[2:, 1:-1] - v[:-2, 1:-1]) / (2.0 * dy)
    return div[int_mask]


def solve_stokes_flow_on_mask(
    fluid_mask: ArrayLike,
    inlet_mask: ArrayLike,
    outlet_mask: ArrayLike,
    bounds_xy: Union[Sequence[float], np.ndarray, torch.Tensor],
    inlet_velocity: Tuple[float, float] = (1.0, 0.0),
    max_grid: int = 96,
    device: Optional[Union[torch.device, str]] = None,
    channel_height_um: Optional[Union[float, ArrayLike]] = None,
    brinkman_coeff: float = 12.0,
) -> torch.Tensor:
    """
    Solve a nonsingular 2D / 2.5D depth-averaged Brinkman-Stokes flow on a binary fluid mask.

    When channel_height_um is None, solves pure 2D planar Stokes (H -> inf). When channel_height_um
    is a positive scalar H or 2D height map [ny, nx] in micrometers, includes vertical Hele-Shaw /
    Brinkman viscous resistance -(brinkman_coeff / H(x, y)^2) * u_bar with 3D volumetric conservation
    div((H(x, y) / H_ref) * u_bar) = 0 (reducing to div(u_bar) = 0 for uniform H).

    Returns:
        FloatTensor[1, 2, H_g, W_g] physical depth-averaged velocity u_bar normalized so inlet mean
        speed magnitude equals 1.0, with discrete interior volumetric flux divergence < 1e-4.
    """
    fluid_raw = _to_bool_mask_2d(fluid_mask, name="fluid_mask")
    inlet_raw = _to_bool_mask_2d(inlet_mask, name="inlet_mask")
    outlet_raw = _to_bool_mask_2d(outlet_mask, name="outlet_mask")
    if inlet_raw.shape != fluid_raw.shape or outlet_raw.shape != fluid_raw.shape:
        raise ValueError("fluid_mask, inlet_mask, and outlet_mask must have identical [H_g, W_g] shapes.")

    x_min, y_min, x_max, y_max = _parse_bounds_xy(bounds_xy)
    ny, nx = fluid_raw.shape
    dx = (x_max - x_min) / max(nx - 1, 1)
    dy = (y_max - y_min) / max(ny - 1, 1)

    fluid, inlet, outlet = _filter_connected_fluid(fluid_raw, inlet_raw & fluid_raw, outlet_raw & fluid_raw)
    h_fine, _ = _parse_channel_height_2d(channel_height_um, (ny, nx), fluid_mask=fluid)
    var_h_fine = False
    h_ref_fine = 1.0
    if h_fine is not None:
        h_in_f = h_fine[inlet & fluid] if (inlet & fluid).any() else h_fine[fluid]
        h_ref_fine = max(float(np.median(h_in_f)) if h_in_f.size > 0 else float(np.median(h_fine)), 2.0)
        var_h_fine = not bool(np.allclose(h_fine[fluid], h_ref_fine, rtol=1e-5, atol=1e-5))

    if max(ny, nx) > max_grid:
        scale = float(max_grid) / float(max(ny, nx))
        ny_c = max(6, int(round(ny * scale)))
        nx_c = max(6, int(round(nx * scale)))
        dx_c = (x_max - x_min) / max(nx_c - 1, 1)
        dy_c = (y_max - y_min) / max(ny_c - 1, 1)

        fluid_c = ndi.zoom(fluid.astype(np.float64), (ny_c / ny, nx_c / nx), order=1) >= 0.5
        inlet_c = np.zeros((ny_c, nx_c), dtype=bool)
        outlet_c = np.zeros((ny_c, nx_c), dtype=bool)

        ii_in, jj_in = np.where(inlet)
        inlet_c[np.clip((ii_in * ny_c) // ny, 0, ny_c - 1), np.clip((jj_in * nx_c) // nx, 0, nx_c - 1)] = True
        ii_out, jj_out = np.where(outlet)
        outlet_c[np.clip((ii_out * ny_c) // ny, 0, ny_c - 1), np.clip((jj_out * nx_c) // nx, 0, nx_c - 1)] = True
        fluid_c |= inlet_c | outlet_c
        fluid_c, inlet_c, outlet_c = _filter_connected_fluid(fluid_c, inlet_c, outlet_c)

        if h_fine is not None:
            h_ext = _extend_height_from_fluid(h_fine, fluid)
            h_c: Optional[np.ndarray] = np.maximum(
                ndi.zoom(h_ext, (ny_c / ny, nx_c / nx), order=1),
                2.0,
            )
        else:
            h_c = None

        u_c, v_c, psi_c_coarse = _solve_mac_stokes_core(
            fluid_c,
            inlet_c,
            outlet_c,
            dx_c,
            dy_c,
            inlet_velocity,
            channel_height_um=h_c,
            brinkman_coeff=brinkman_coeff,
        )
        if psi_c_coarse is not None:
            psi_t = torch.from_numpy(psi_c_coarse).unsqueeze(0).unsqueeze(0)
            psi_fine = (
                F.interpolate(psi_t, size=(ny, nx), mode="bicubic", align_corners=True)
                .squeeze(0)
                .squeeze(0)
                .numpy()
            )
            q_fine_x, q_fine_y = _velocity_from_streamfunction(psi_fine, dx, dy)
            if var_h_fine and h_fine is not None:
                s_fine = h_ref_fine / np.maximum(h_fine, 2.0)
                u_cell = q_fine_x * s_fine
                v_cell = q_fine_y * s_fine
            else:
                u_cell, v_cell = q_fine_x, q_fine_y
        else:
            uv_t = torch.from_numpy(np.stack([u_c, v_c], axis=0)).unsqueeze(0)
            uv_fine = F.interpolate(uv_t, size=(ny, nx), mode="bilinear", align_corners=True).squeeze(0).numpy()
            u_cell, v_cell = uv_fine[0], uv_fine[1]
        u_cell[~fluid] = 0.0
        v_cell[~fluid] = 0.0
    else:
        u_cell, v_cell, _ = _solve_mac_stokes_core(
            fluid,
            inlet,
            outlet,
            dx,
            dy,
            inlet_velocity,
            channel_height_um=h_fine,
            brinkman_coeff=brinkman_coeff,
        )

    speed = np.sqrt(u_cell * u_cell + v_cell * v_cell)
    inlet_speed = float(speed[inlet].mean()) if inlet.any() else 0.0
    norm_scale = inlet_speed if inlet_speed > 1e-8 else float(speed[fluid].mean())
    if norm_scale <= 1e-12:
        raise RuntimeError("Stokes solver returned zero velocity everywhere.")
    u_cell = u_cell / norm_scale
    v_cell = v_cell / norm_scale

    if var_h_fine and h_fine is not None:
        q_chk_x = u_cell * (np.maximum(h_fine, 2.0) / h_ref_fine)
        q_chk_y = v_cell * (np.maximum(h_fine, 2.0) / h_ref_fine)
        div_int = _compute_interior_central_divergence(q_chk_x, q_chk_y, fluid, dx, dy)
    else:
        div_int = _compute_interior_central_divergence(u_cell, v_cell, fluid, dx, dy)
    if div_int.size > 0:
        max_div = float(np.abs(div_int).max())
        if max_div >= 1e-4:
            raise RuntimeError(f"Stokes flow interior divergence {max_div:.3e} exceeds tolerance 1e-4.")

    flow_np = np.stack([u_cell, v_cell], axis=0).astype(np.float32)  # [2, ny, nx]
    flow_t = torch.from_numpy(flow_np).unsqueeze(0)  # [1, 2, ny, nx]
    if device is not None:
        flow_t = flow_t.to(device=device)
    return flow_t


# ---------------------------------------------------------------------------
# Spatial Vorticity, Symmetric Strain-Rate Tensor & Jeffery Angular Rate
# ---------------------------------------------------------------------------


def _normalize_bounds_tensor(
    bounds_xy: Union[Sequence[float], np.ndarray, torch.Tensor],
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Normalize bounds_xy ((x_min, y_min, x_max, y_max) or [B, 4]) to FloatTensor[batch_size, 4]."""
    if isinstance(bounds_xy, torch.Tensor):
        b = bounds_xy.to(device=device, dtype=dtype)
    else:
        b = torch.as_tensor(np.asarray(bounds_xy), dtype=dtype, device=device)

    if b.ndim == 1:
        if b.numel() != 4:
            raise ValueError(f"Expected 4 elements in 1D bounds_xy, got {b.numel()}.")
        b = b.unsqueeze(0)
    elif b.ndim == 2 and b.shape[1] == 4:
        pass
    else:
        raise ValueError(f"Expected bounds_xy of shape (4,) or [B, 4], got {tuple(b.shape)}.")

    if not bool(((b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])).all()):
        raise ValueError("Invalid bounds_xy: require x_max > x_min and y_max > y_min.")

    if b.shape[0] == 1 and batch_size > 1:
        b = b.expand(batch_size, 4)
    elif b.shape[0] != batch_size:
        raise ValueError(f"bounds_xy batch size {b.shape[0]} incompatible with batch size {batch_size}.")
    return b


def _normalize_fluid_mask_4d(
    fluid_mask: ArrayLike,
    batch_size: int,
    expected_hw: Tuple[int, int],
    device: torch.device,
) -> torch.Tensor:
    """Normalize optional fluid_mask into BoolTensor[batch_size, 1, H_g, W_g]."""
    H_g, W_g = expected_hw
    if isinstance(fluid_mask, torch.Tensor):
        m = fluid_mask.to(device=device, dtype=torch.bool)
    else:
        m = torch.as_tensor(np.asarray(fluid_mask), dtype=torch.bool, device=device)

    if m.ndim == 2:
        if m.shape != (H_g, W_g):
            raise ValueError(f"Expected fluid_mask shape {(H_g, W_g)}, got {tuple(m.shape)}.")
        m = m.unsqueeze(0).unsqueeze(0)
    elif m.ndim == 3:
        if m.shape[1:] != (H_g, W_g):
            raise ValueError(f"Expected fluid_mask trailing shape {(H_g, W_g)}, got {tuple(m.shape)}.")
        m = m.unsqueeze(1)
    elif m.ndim == 4:
        if m.shape[1:] != (1, H_g, W_g):
            raise ValueError(f"Expected 4D fluid_mask shape [B, 1, {H_g}, {W_g}], got {tuple(m.shape)}.")
    else:
        raise ValueError(f"Unexpected fluid_mask shape {tuple(m.shape)}.")

    if m.shape[0] == 1 and batch_size > 1:
        m = m.expand(batch_size, 1, H_g, W_g)
    elif m.shape[0] != batch_size:
        raise ValueError(f"fluid_mask batch size {m.shape[0]} incompatible with batch size {batch_size}.")
    return m


def _diff_x_central(f: torch.Tensor, dx: torch.Tensor) -> torch.Tensor:
    """Second-order finite difference df/dx on [B, H_g, W_g] with dx of shape [B, 1, 1]."""
    W_g = f.shape[-1]
    if W_g >= 3:
        left = (-3.0 * f[:, :, 0:1] + 4.0 * f[:, :, 1:2] - f[:, :, 2:3]) / (2.0 * dx)
        mid = (f[:, :, 2:] - f[:, :, :-2]) / (2.0 * dx)
        right = (3.0 * f[:, :, -1:] - 4.0 * f[:, :, -2:-1] + f[:, :, -3:-2]) / (2.0 * dx)
        return torch.cat([left, mid, right], dim=-1)
    if W_g == 2:
        d = (f[:, :, 1:2] - f[:, :, 0:1]) / dx
        return d.expand(-1, -1, 2)
    return torch.zeros_like(f)


def _diff_y_central(f: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
    """Second-order finite difference df/dy on [B, H_g, W_g] (row 0 = y_min) with dy of shape [B, 1, 1]."""
    H_g = f.shape[-2]
    if H_g >= 3:
        bot = (-3.0 * f[:, 0:1, :] + 4.0 * f[:, 1:2, :] - f[:, 2:3, :]) / (2.0 * dy)
        mid = (f[:, 2:, :] - f[:, :-2, :]) / (2.0 * dy)
        top = (3.0 * f[:, -1:, :] - 4.0 * f[:, -2:-1, :] + f[:, -3:-2, :]) / (2.0 * dy)
        return torch.cat([bot, mid, top], dim=-2)
    if H_g == 2:
        d = (f[:, 1:2, :] - f[:, 0:1, :]) / dy
        return d.expand(-1, 2, -1)
    return torch.zeros_like(f)


def compute_flow_vorticity_and_strain_grid(
    flow_field_grid: torch.Tensor,
    bounds_xy: Union[Sequence[float], np.ndarray, torch.Tensor],
    fluid_mask: Optional[ArrayLike] = None,
) -> torch.Tensor:
    """
    Compute spatial fluid vorticity and traceless 2D symmetric strain-rate components on [B, 2, H_g, W_g].

    Coordinate convention:
        row 0 = y_min, row H_g - 1 = y_max; col 0 = x_min, col W_g - 1 = x_max (align_corners=True).

    Returns:
        FloatTensor[B, 3, H_g, W_g] in physical (1 / um) * [flow_units] containing:
            - channel 0: vorticity omega_z = du_y/dx - du_x/dy
            - channel 1: normal strain e_xx = 0.5 * (du_x/dx - du_y/dy)
            - channel 2: shear strain  e_xy = 0.5 * (du_x/dy + du_y/dx)
    """
    if not isinstance(flow_field_grid, torch.Tensor):
        flow = torch.as_tensor(np.asarray(flow_field_grid), dtype=torch.float32)
    elif not flow_field_grid.is_floating_point():
        flow = flow_field_grid.to(dtype=torch.float32)
    else:
        flow = flow_field_grid

    if flow.ndim != 4 or flow.shape[1] != 2:
        raise ValueError(f"Expected flow_field_grid shape [B, 2, H_g, W_g], got {tuple(flow.shape)}.")

    B, _, H_g, W_g = flow.shape
    bounds = _normalize_bounds_tensor(bounds_xy, B, flow.device, flow.dtype)
    dx = ((bounds[:, 2] - bounds[:, 0]) / float(max(W_g - 1, 1))).clamp(min=1e-12).view(B, 1, 1)
    dy = ((bounds[:, 3] - bounds[:, 1]) / float(max(H_g - 1, 1))).clamp(min=1e-12).view(B, 1, 1)

    if fluid_mask is not None:
        fluid_b = _normalize_fluid_mask_4d(fluid_mask, B, (H_g, W_g), flow.device)
        mask_f = fluid_b.to(dtype=flow.dtype)
        flow_eff = flow * mask_f
    else:
        mask_f = None
        flow_eff = flow

    ux = flow_eff[:, 0]
    uy = flow_eff[:, 1]
    dux_dx = _diff_x_central(ux, dx)
    dux_dy = _diff_y_central(ux, dy)
    duy_dx = _diff_x_central(uy, dx)
    duy_dy = _diff_y_central(uy, dy)

    omega_z = duy_dx - dux_dy
    e_xx = 0.5 * (dux_dx - duy_dy)
    e_xy = 0.5 * (dux_dy + duy_dx)

    grad_grid = torch.stack([omega_z, e_xx, e_xy], dim=1)
    if mask_f is not None:
        grad_grid = grad_grid * mask_f
    return grad_grid


def compute_jeffery_angular_rate(
    pos_um: torch.Tensor,
    theta_rad: torch.Tensor,
    flow_grad_grid: torch.Tensor,
    bounds_xy: Union[Sequence[float], np.ndarray, torch.Tensor],
    shape_factor: Union[float, torch.Tensor] = 0.30,
) -> torch.Tensor:
    """
    Evaluate exact 2D Jeffery angular rotation rate at continuous swimmer positions & headings:
        Omega_Jeff = 0.5 * omega_z + shape_factor * (-e_xx * sin(2 * theta) + e_xy * cos(2 * theta))

    Args:
        pos_um: FloatTensor[..., 2] (e.g. [B, N, 2], [B, K, N, 2], [M, 2]) in micrometers.
        theta_rad: FloatTensor[...] or [..., 1] heading angle in radians.
        flow_grad_grid: FloatTensor[B_g, 3, H_g, W_g] from compute_flow_vorticity_and_strain_grid.
        bounds_xy: (x_min, y_min, x_max, y_max) or FloatTensor[B_b, 4] in micrometers.
        shape_factor: Bretherton shape parameter (a^2 - b^2)/(a^2 + b^2) in [-1, 1] (0 = sphere, >0 = prolate).

    Returns:
        FloatTensor matching theta_rad broadcast with pos_um[..., 0].
    """
    if pos_um.ndim < 1 or pos_um.shape[-1] != 2:
        raise ValueError(f"Expected pos_um shape [..., 2], got {tuple(pos_um.shape)}.")
    if flow_grad_grid.ndim != 4 or flow_grad_grid.shape[1] != 3:
        raise ValueError(f"Expected flow_grad_grid shape [B, 3, H_g, W_g], got {tuple(flow_grad_grid.shape)}.")

    pos = pos_um if pos_um.is_floating_point() else pos_um.to(dtype=torch.float32)
    device = pos.device
    dtype = pos.dtype
    lead_shape = pos.shape[:-1]
    B_g = flow_grad_grid.shape[0]

    if isinstance(bounds_xy, torch.Tensor):
        b_raw = bounds_xy.to(device=device, dtype=dtype)
    else:
        b_raw = torch.as_tensor(np.asarray(bounds_xy), dtype=dtype, device=device)
    if b_raw.ndim == 1:
        if b_raw.numel() != 4:
            raise ValueError(f"Expected 4 elements in bounds_xy, got {b_raw.numel()}.")
        b_raw = b_raw.unsqueeze(0)
    elif b_raw.ndim != 2 or b_raw.shape[1] != 4:
        raise ValueError(f"Expected bounds_xy shape (4,) or [B, 4], got {tuple(b_raw.shape)}.")
    if not bool(((b_raw[:, 2] > b_raw[:, 0]) & (b_raw[:, 3] > b_raw[:, 1])).all()):
        raise ValueError("Invalid bounds_xy: require x_max > x_min and y_max > y_min.")
    B_b = b_raw.shape[0]

    grid_dev = flow_grad_grid.to(device=device, dtype=dtype)

    if pos.numel() == 0:
        sampled_lead = torch.zeros((*lead_shape, 3), device=device, dtype=dtype)
    elif B_g == 1 and B_b == 1:
        flat_pos = pos.reshape(1, -1, 2)
        x_min, y_min = b_raw[:, 0:1], b_raw[:, 1:2]
        span_x = (b_raw[:, 2:3] - x_min).clamp(min=1e-6)
        span_y = (b_raw[:, 3:4] - y_min).clamp(min=1e-6)
        gx = 2.0 * (flat_pos[..., 0] - x_min) / span_x - 1.0
        gy = 2.0 * (flat_pos[..., 1] - y_min) / span_y - 1.0
        norm_coords = torch.stack([gx, gy], dim=-1).unsqueeze(1)  # [1, 1, M, 2]
        sampled = F.grid_sample(
            grid_dev, norm_coords, mode="bilinear", padding_mode="border", align_corners=True
        )  # [1, 3, 1, M]
        sampled_lead = sampled.squeeze(2).transpose(1, 2).reshape(*lead_shape, 3)
    else:
        if len(lead_shape) == 0:
            raise ValueError("Batch size > 1 in flow_grad_grid/bounds_xy requires batched pos_um [B, ..., 2].")
        B = lead_shape[0]
        if B_g not in (1, B) or B_b not in (1, B):
            raise ValueError(
                f"Incompatible batch sizes: pos_um B={B}, flow_grad_grid B={B_g}, bounds_xy B={B_b}."
            )
        if B_g == 1:
            grid_dev = grid_dev.expand(B, -1, -1, -1)
        bounds_b = b_raw.expand(B, 4) if B_b == 1 else b_raw
        flat_pos = pos.reshape(B, -1, 2)
        x_min, y_min = bounds_b[:, 0:1], bounds_b[:, 1:2]
        span_x = (bounds_b[:, 2:3] - x_min).clamp(min=1e-6)
        span_y = (bounds_b[:, 3:4] - y_min).clamp(min=1e-6)
        gx = 2.0 * (flat_pos[..., 0] - x_min) / span_x - 1.0
        gy = 2.0 * (flat_pos[..., 1] - y_min) / span_y - 1.0
        norm_coords = torch.stack([gx, gy], dim=-1).unsqueeze(1)  # [B, 1, M, 2]
        sampled = F.grid_sample(
            grid_dev, norm_coords, mode="bilinear", padding_mode="border", align_corners=True
        )  # [B, 3, 1, M]
        sampled_lead = sampled.squeeze(2).transpose(1, 2).reshape(*lead_shape, 3)

    omega_z = sampled_lead[..., 0]
    e_xx = sampled_lead[..., 1]
    e_xy = sampled_lead[..., 2]

    theta = theta_rad.to(device=device, dtype=dtype)
    if theta.ndim == len(lead_shape) + 1 and theta.shape[-1] == 1:
        omega_z = omega_z.unsqueeze(-1)
        e_xx = e_xx.unsqueeze(-1)
        e_xy = e_xy.unsqueeze(-1)

    target_shape = torch.broadcast_shapes(omega_z.shape, theta.shape)
    if isinstance(shape_factor, torch.Tensor):
        sf = shape_factor.to(device=device, dtype=dtype)
        if sf.ndim > 0 and sf.ndim < len(target_shape) and target_shape[: sf.ndim] == sf.shape:
            while sf.ndim < len(target_shape):
                sf = sf.unsqueeze(-1)
    else:
        sf = float(shape_factor)

    two_theta = 2.0 * theta
    return 0.5 * omega_z + sf * (-e_xx * torch.sin(two_theta) + e_xy * torch.cos(two_theta))


# ---------------------------------------------------------------------------
# Hardware-Faithful External Guidance Modes (Chemotaxis & Optical Phototaxis)
# ---------------------------------------------------------------------------


def _normalize_taxis_mode(mode: str) -> str:
    """Normalize and validate external guidance mode string."""
    key = str(mode).strip().lower()
    if key in ("chemotaxis_diffusive", "laplace", "diffusive"):
        return "chemotaxis_diffusive"
    if key in ("optical_raycast", "uniform_global", "optical_switched_waypoints"):
        return key
    raise ValueError(
        f"Unknown taxis guidance mode='{mode}'. Expected one of "
        "('chemotaxis_diffusive', 'optical_raycast', 'uniform_global', 'optical_switched_waypoints')."
    )


def _raycast_visibility_to_point(
    fluid: np.ndarray,
    px: np.ndarray,
    py: np.ndarray,
    source_xy: Tuple[float, float],
    bounds_tuple: Tuple[float, float, float, float],
    target_mask_for_boundary: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Vectorized multi-sample Euclidean ray march from fluid coordinates (px, py) to source_xy.

    Returns bool array [M] where True indicates an unoccluded direct line-of-sight through fluid.
    """
    M = px.shape[0]
    if M == 0:
        return np.zeros((0,), dtype=bool)

    ny, nx = fluid.shape
    x_min, y_min, x_max, y_max = bounds_tuple
    dx = (x_max - x_min) / max(nx - 1, 1)
    dy = (y_max - y_min) / max(ny - 1, 1)
    sx, sy = float(source_xy[0]), float(source_xy[1])

    k_ray = max(int(max(nx, ny)) * 2 + 4, 64)
    t_steps = np.arange(1, k_ray + 1, dtype=np.float64) / float(k_ray + 1)

    sj = int(np.rint((sx - x_min) / max(dx, 1e-12)))
    si = int(np.rint((sy - y_min) / max(dy, 1e-12)))
    source_in_fluid = (0 <= si < ny) and (0 <= sj < nx) and bool(fluid[si, sj])
    cell_diag = float(np.hypot(dx, dy))

    vis = np.zeros((M,), dtype=bool)
    chunk_size = 4096
    for c0 in range(0, M, chunk_size):
        c1 = min(c0 + chunk_size, M)
        px_c = px[c0:c1, None]
        py_c = py[c0:c1, None]
        rx = px_c + t_steps[None, :] * (sx - px_c)
        ry = py_c + t_steps[None, :] * (sy - py_c)

        rj = np.rint((rx - x_min) / max(dx, 1e-12)).astype(np.int64)
        ri = np.rint((ry - y_min) / max(dy, 1e-12)).astype(np.int64)
        in_b = (ri >= 0) & (ri < ny) & (rj >= 0) & (rj < nx)
        ri_cl = np.clip(ri, 0, ny - 1)
        rj_cl = np.clip(rj, 0, nx - 1)
        hit_fluid = in_b & fluid[ri_cl, rj_cl]

        if not source_in_fluid:
            near_src = np.hypot(rx - sx, ry - sy) <= 1.25 * cell_diag
            if target_mask_for_boundary is not None:
                tail = np.zeros((1, k_ray), dtype=bool)
                tail[:, max(0, k_ray - 4) :] = True
                in_tgt = in_b & target_mask_for_boundary[ri_cl, rj_cl]
                hit_fluid = hit_fluid | near_src | (tail & in_tgt)
            else:
                hit_fluid = hit_fluid | near_src

        vis[c0:c1] = hit_fluid.all(axis=1)
    return vis


def _project_out_immediate_wall_normal(
    gx: np.ndarray,
    gy: np.ndarray,
    fluid: np.ndarray,
    bounds_tuple: Tuple[float, float, float, float],
    dx: float,
    dy: float,
    contact_factor: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Project out outward-into-wall normal components where sdf < contact_factor * max(dx, dy)."""
    if not (~fluid).any():
        return gx, gy
    sdf = compute_sdf_array(fluid, bounds_tuple).astype(np.float64)
    sdf_gy, sdf_gx = np.gradient(sdf, dy, dx)
    sdf_gnorm = np.sqrt(sdf_gx * sdf_gx + sdf_gy * sdf_gy)
    near_wall = fluid & (sdf < contact_factor * max(dx, dy)) & (sdf_gnorm > 1e-8)
    nwx = np.where(near_wall, sdf_gx / np.maximum(sdf_gnorm, 1e-12), 0.0)
    nwy = np.where(near_wall, sdf_gy / np.maximum(sdf_gnorm, 1e-12), 0.0)
    dot_n = gx * nwx + gy * nwy
    push_out = near_wall & (dot_n < 0.0)
    gx_out = np.where(push_out, gx - dot_n * nwx, gx)
    gy_out = np.where(push_out, gy - dot_n * nwy, gy)
    return gx_out, gy_out


def make_taxis_guidance_field(
    fluid_mask: ArrayLike,
    target_mask: ArrayLike,
    bounds_xy: Union[Sequence[float], np.ndarray, torch.Tensor],
    device: Optional[Union[torch.device, str]] = None,
    mode: str = "chemotaxis_diffusive",
    source_xy: Optional[Tuple[float, float]] = None,
    global_direction_xy: Optional[Tuple[float, float]] = None,
    waypoints_xy: Optional[Sequence[Tuple[float, float]]] = None,
    ambient_scatter_floor: float = 0.0,
    attenuation_length_um: Optional[float] = None,
) -> torch.Tensor:
    """
    Compute physical external guidance vector field g_taxis(x, y) on a 2D microfluidic fluid mask.

    Modes:
        - "chemotaxis_diffusive" (aliases "laplace", "diffusive"): Screened-Laplace / Fickian
          diffusive chemical gradient with zero-flux solid walls (navigates smoothly around corners).
        - "optical_raycast": Straight Euclidean line-of-sight LED phototaxis toward source_xy
          (default: centroid of target_mask & fluid), shadowed to ambient_scatter_floor behind walls.
        - "uniform_global": Spatially uniform collimated optical/magnetic vector across fluid domain
          (does NOT bend around corners).
        - "optical_switched_waypoints": Multi-LED straight-ray optical relay across
          waypoints_xy + [target_centroid], locking each fluid cell onto the furthest downstream
          unoccluded waypoint.

    Returns:
        FloatTensor[1, 2, H_g, W_g] (strictly zero inside solid walls ~fluid).
    """
    mode_norm = _normalize_taxis_mode(mode)
    scatter_floor = float(ambient_scatter_floor)
    if not np.isfinite(scatter_floor) or scatter_floor < 0.0:
        raise ValueError(f"ambient_scatter_floor must be finite and >= 0, got {ambient_scatter_floor}.")
    if attenuation_length_um is not None:
        att_len = float(attenuation_length_um)
        if not np.isfinite(att_len) or att_len <= 0.0:
            raise ValueError(f"attenuation_length_um must be finite and > 0, got {attenuation_length_um}.")
    else:
        att_len = None

    fluid = _to_bool_mask_2d(fluid_mask, name="fluid_mask")
    target_raw = _to_bool_mask_2d(target_mask, name="target_mask")
    if target_raw.shape != fluid.shape:
        raise ValueError("fluid_mask and target_mask must have identical [H_g, W_g] shapes.")

    ny, nx = fluid.shape
    bounds_tuple = _parse_bounds_xy(bounds_xy)
    x_min, y_min, x_max, y_max = bounds_tuple
    dx = (x_max - x_min) / max(nx - 1, 1)
    dy = (y_max - y_min) / max(ny - 1, 1)

    target = target_raw & fluid
    if not fluid.any():
        out = torch.zeros((1, 2, ny, nx), dtype=torch.float32)
        return out.to(device=device) if device is not None else out

    if mode_norm == "chemotaxis_diffusive":
        if not target.any():
            out = torch.zeros((1, 2, ny, nx), dtype=torch.float32)
            return out.to(device=device) if device is not None else out

        L_dom = max(x_max - x_min, y_max - y_min)
        alpha = 1.0 / (0.25 * L_dom) ** 2

        idx = np.full((ny, nx), -1, dtype=np.int64)
        n_act = int(fluid.sum())
        idx[fluid] = np.arange(n_act)

        inv_dx2 = 1.0 / (dx * dx)
        inv_dy2 = 1.0 / (dy * dy)

        nt = fluid & (~target)
        rows_l, cols_l, vals_l = [], [], []
        rhs = np.zeros(n_act, dtype=np.float64)

        def _emit(r: np.ndarray, c: np.ndarray, v: np.ndarray) -> None:
            if r.size > 0:
                rows_l.append(r)
                cols_l.append(c)
                vals_l.append(v)

        if target.any():
            t_ids = idx[target]
            _emit(t_ids, t_ids, np.ones(t_ids.size, dtype=np.float64))
            rhs[t_ids] = 1.0

        diag = np.full((ny, nx), alpha, dtype=np.float64)

        m_up = nt[:-1, :] & fluid[1:, :]
        _emit(idx[:-1, :][m_up], idx[1:, :][m_up], np.full(int(m_up.sum()), -inv_dy2))
        diag[:-1, :][m_up] += inv_dy2

        m_dn = nt[1:, :] & fluid[:-1, :]
        _emit(idx[1:, :][m_dn], idx[:-1, :][m_dn], np.full(int(m_dn.sum()), -inv_dy2))
        diag[1:, :][m_dn] += inv_dy2

        m_rt = nt[:, :-1] & fluid[:, 1:]
        _emit(idx[:, :-1][m_rt], idx[:, 1:][m_rt], np.full(int(m_rt.sum()), -inv_dx2))
        diag[:, :-1][m_rt] += inv_dx2

        m_lt = nt[:, 1:] & fluid[:, :-1]
        _emit(idx[:, 1:][m_lt], idx[:, :-1][m_lt], np.full(int(m_lt.sum()), -inv_dx2))
        diag[:, 1:][m_lt] += inv_dx2

        if nt.any():
            nt_ids = idx[nt]
            _emit(nt_ids, nt_ids, diag[nt])

        A = sp.csc_matrix(
            (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
            shape=(n_act, n_act),
        )
        phi_vec = spla.spsolve(A, rhs)

        phi = np.zeros((ny, nx), dtype=np.float64)
        phi[fluid] = np.clip(phi_vec, 1e-30, 1.0)
        u = np.zeros((ny, nx), dtype=np.float64)
        u[fluid] = -np.log(phi[fluid])

        gx = np.zeros((ny, nx), dtype=np.float64)
        gy = np.zeros((ny, nx), dtype=np.float64)

        has_l = np.zeros((ny, nx), dtype=bool)
        has_r = np.zeros((ny, nx), dtype=bool)
        has_d = np.zeros((ny, nx), dtype=bool)
        has_u = np.zeros((ny, nx), dtype=bool)
        has_l[:, 1:] = fluid[:, :-1]
        has_r[:, :-1] = fluid[:, 1:]
        has_d[1:, :] = fluid[:-1, :]
        has_u[:-1, :] = fluid[1:, :]

        u_l = np.where(has_l, np.pad(u[:, :-1], ((0, 0), (1, 0))), u)
        u_r = np.where(has_r, np.pad(u[:, 1:], ((0, 0), (0, 1))), u)
        u_d = np.where(has_d, np.pad(u[:-1, :], ((1, 0), (0, 0))), u)
        u_u = np.where(has_u, np.pad(u[1:, :], ((0, 1), (0, 0))), u)

        span_x = (has_l.astype(np.float64) + has_r.astype(np.float64)) * dx
        span_y = (has_d.astype(np.float64) + has_u.astype(np.float64)) * dy
        gx = np.where(fluid & (span_x > 0), -(u_r - u_l) / np.maximum(span_x, 1e-12), 0.0)
        gy = np.where(fluid & (span_y > 0), -(u_u - u_d) / np.maximum(span_y, 1e-12), 0.0)

        gx, gy = _project_out_immediate_wall_normal(gx, gy, fluid, bounds_tuple, dx, dy, contact_factor=1.5)

        norm = np.sqrt(gx * gx + gy * gy)
        active_g = fluid & (~target) & (norm > 1e-12)
        gx = np.where(active_g, gx / np.maximum(norm, 1e-12), 0.0)
        gy = np.where(active_g, gy / np.maximum(norm, 1e-12), 0.0)

        if att_len is not None:
            xs = np.linspace(x_min, x_max, nx, dtype=np.float64)
            ys = np.linspace(y_min, y_max, ny, dtype=np.float64)
            X, Y = np.meshgrid(xs, ys, indexing="xy")
            tx = float(source_xy[0]) if source_xy is not None else float(X[target].mean())
            ty = float(source_xy[1]) if source_xy is not None else float(Y[target].mean())
            dist_grid = np.hypot(X - tx, Y - ty)
            atten = np.exp(-dist_grid / att_len)
            gx *= atten
            gy *= atten

    else:
        xs = np.linspace(x_min, x_max, nx, dtype=np.float64)
        ys = np.linspace(y_min, y_max, ny, dtype=np.float64)
        X, Y = np.meshgrid(xs, ys, indexing="xy")

        if mode_norm == "uniform_global":
            if global_direction_xy is not None:
                vx, vy = float(global_direction_xy[0]), float(global_direction_xy[1])
            else:
                if not target.any():
                    out = torch.zeros((1, 2, ny, nx), dtype=torch.float32)
                    return out.to(device=device) if device is not None else out
                vx = float(X[target].mean()) - float(X[fluid].mean())
                vy = float(Y[target].mean()) - float(Y[fluid].mean())
            vnorm = float(np.hypot(vx, vy))
            if vnorm <= 1e-12:
                out = torch.zeros((1, 2, ny, nx), dtype=torch.float32)
                return out.to(device=device) if device is not None else out
            ux_hat = vx / vnorm
            uy_hat = vy / vnorm
            gx = np.where(fluid, ux_hat, 0.0)
            gy = np.where(fluid, uy_hat, 0.0)

        elif mode_norm == "optical_raycast":
            if source_xy is not None:
                sx, sy = float(source_xy[0]), float(source_xy[1])
            elif target.any():
                sx = float(X[target].mean())
                sy = float(Y[target].mean())
            else:
                out = torch.zeros((1, 2, ny, nx), dtype=torch.float32)
                return out.to(device=device) if device is not None else out

            px = X[fluid]
            py = Y[fluid]
            vis = _raycast_visibility_to_point(
                fluid, px, py, (sx, sy), bounds_tuple, target_mask_for_boundary=target_raw
            )
            rx = sx - px
            ry = sy - py
            dist = np.hypot(rx, ry)
            valid_d = dist > 1e-8
            dir_x = np.where(valid_d, rx / np.maximum(dist, 1e-12), 0.0)
            dir_y = np.where(valid_d, ry / np.maximum(dist, 1e-12), 0.0)

            unocc_mag = np.exp(-dist / att_len) if att_len is not None else np.ones_like(dist)
            if scatter_floor > 0.0:
                unocc_mag = np.maximum(unocc_mag, scatter_floor)
            mag = np.where(vis, unocc_mag, scatter_floor)
            mag = np.where(valid_d, mag, 0.0)

            gx = np.zeros((ny, nx), dtype=np.float64)
            gy = np.zeros((ny, nx), dtype=np.float64)
            if scatter_floor > 0.0 and (~vis).any() and target_raw.any():
                # Route optional scattered ambient light along fluid-interior geodesic (never through opaque walls)
                g_diff = make_taxis_guidance_field(fluid, target_raw, bounds_tuple, mode="chemotaxis_diffusive")[0].numpy()
                diff_dx = g_diff[0][fluid]
                diff_dy = g_diff[1][fluid]
                eff_dx = np.where(vis, dir_x, diff_dx)
                eff_dy = np.where(vis, dir_y, diff_dy)
            else:
                eff_dx, eff_dy = dir_x, dir_y
            gx[fluid] = mag * eff_dx
            gy[fluid] = mag * eff_dy
            gx, gy = _project_out_immediate_wall_normal(gx, gy, fluid, bounds_tuple, dx, dy, contact_factor=1.0)
            gx[~fluid] = 0.0
            gy[~fluid] = 0.0

        elif mode_norm == "optical_switched_waypoints":
            chain: List[Tuple[float, float]] = []
            if waypoints_xy is not None:
                chain.extend((float(wx), float(wy)) for wx, wy in waypoints_xy)
            if source_xy is not None:
                chain.append((float(source_xy[0]), float(source_xy[1])))
                has_final_target_mask = bool(target_raw.any())
            elif target.any():
                chain.append((float(X[target].mean()), float(Y[target].mean())))
                has_final_target_mask = True
            else:
                has_final_target_mask = False

            if len(chain) == 0:
                out = torch.zeros((1, 2, ny, nx), dtype=torch.float32)
                return out.to(device=device) if device is not None else out

            px = X[fluid]
            py = Y[fluid]
            M = px.shape[0]
            locked_idx = np.full((M,), -1, dtype=np.int64)

            # Evaluate from furthest downstream (closest to target) backward so first visible match wins
            for k in range(len(chain) - 1, -1, -1):
                unresolved = locked_idx < 0
                if not unresolved.any():
                    break
                tgt_b = target_raw if (k == len(chain) - 1 and has_final_target_mask) else None
                vis_k = _raycast_visibility_to_point(
                    fluid, px[unresolved], py[unresolved], chain[k], bounds_tuple, target_mask_for_boundary=tgt_b
                )
                if vis_k.any():
                    unres_ids = np.flatnonzero(unresolved)
                    locked_idx[unres_ids[vis_k]] = k

            chain_arr = np.asarray(chain, dtype=np.float64)  # [K_wp, 2]
            safe_idx = np.where(locked_idx >= 0, locked_idx, len(chain) - 1)
            sx_sel = chain_arr[safe_idx, 0]
            sy_sel = chain_arr[safe_idx, 1]

            rx = sx_sel - px
            ry = sy_sel - py
            dist = np.hypot(rx, ry)
            valid_d = dist > 1e-8
            dir_x = np.where(valid_d, rx / np.maximum(dist, 1e-12), 0.0)
            dir_y = np.where(valid_d, ry / np.maximum(dist, 1e-12), 0.0)

            unocc_mag = np.exp(-dist / att_len) if att_len is not None else np.ones_like(dist)
            if scatter_floor > 0.0:
                unocc_mag = np.maximum(unocc_mag, scatter_floor)
            mag = np.where(locked_idx >= 0, unocc_mag, scatter_floor)
            mag = np.where(valid_d, mag, 0.0)

            gx = np.zeros((ny, nx), dtype=np.float64)
            gy = np.zeros((ny, nx), dtype=np.float64)
            if scatter_floor > 0.0 and (locked_idx < 0).any() and target_raw.any():
                g_diff = make_taxis_guidance_field(fluid, target_raw, bounds_tuple, mode="chemotaxis_diffusive")[0].numpy()
                eff_dx = np.where(locked_idx >= 0, dir_x, g_diff[0][fluid])
                eff_dy = np.where(locked_idx >= 0, dir_y, g_diff[1][fluid])
            else:
                eff_dx, eff_dy = dir_x, dir_y
            gx[fluid] = mag * eff_dx
            gy[fluid] = mag * eff_dy
            gx, gy = _project_out_immediate_wall_normal(gx, gy, fluid, bounds_tuple, dx, dy, contact_factor=1.0)
            gx[~fluid] = 0.0
            gy[~fluid] = 0.0

    taxis_np = np.stack([gx, gy], axis=0).astype(np.float32)  # [2, ny, nx]
    taxis_t = torch.from_numpy(taxis_np).unsqueeze(0)  # [1, 2, ny, nx]
    if device is not None:
        taxis_t = taxis_t.to(device=device)
    return taxis_t


# ---------------------------------------------------------------------------
# Analytical & Complex Microfluidic Maze Presets
# ---------------------------------------------------------------------------


def make_poiseuille_channel_geometry(
    length_um: float = 600.0,
    width_um: float = 120.0,
    nx: int = 96,
    ny: int = 48,
    include_taxis: bool = False,
    device: Optional[Union[torch.device, str]] = None,
    channel_height_um: Optional[Union[float, ArrayLike]] = None,
    brinkman_coeff: float = 12.0,
    taxis_mode: str = "chemotaxis_diffusive",
) -> Geometry2D:
    """
    Straight Poiseuille / Brinkman-Poiseuille microfluidic channel over
    x in [0, length_um], y in [-width_um/2, +width_um/2].

    When channel_height_um is None, uses exact 2D parabolic profile:
        u_x(y) = 1.5 * (1 - (2y / W)^2), u_y = 0.
    When channel_height_um is provided, uses exact 1D analytical Brinkman-Poiseuille profile
        1 - cosh(sqrt(12) * y / H) / cosh(sqrt(12) * W / (2H))
    normalized to unit cross-sectional mean (or full 2.5D Brinkman-Stokes solve if H varies with x).
    """
    bounds_xy = (0.0, -0.5 * width_um, float(length_um), 0.5 * width_um)
    xs = np.linspace(bounds_xy[0], bounds_xy[2], nx, dtype=np.float64)
    ys = np.linspace(bounds_xy[1], bounds_xy[3], ny, dtype=np.float64)
    X, Y = np.meshgrid(xs, ys, indexing="xy")

    fluid_mask = np.ones((ny, nx), dtype=bool)
    fluid_mask[0, :] = False
    fluid_mask[-1, :] = False

    cb = float(brinkman_coeff)
    if not np.isfinite(cb) or cb < 0.0:
        raise ValueError(f"brinkman_coeff must be finite and >= 0, got {brinkman_coeff}.")
    h_2d, is_x_inv = _parse_channel_height_2d(channel_height_um, (ny, nx), fluid_mask=fluid_mask)
    is_uniform_h = (h_2d is None) or (is_x_inv and bool(np.allclose(h_2d, h_2d[ny // 2, 0], rtol=1e-6, atol=1e-6)))

    if h_2d is None or (cb == 0.0 and is_uniform_h):
        ux = np.where(fluid_mask, 1.5 * (1.0 - (2.0 * Y / width_um) ** 2), 0.0)
        uy = np.zeros_like(ux)
        flow_field: ArrayLike = np.stack([ux, uy], axis=0).astype(np.float32)
    elif is_uniform_h:
        lam = 0.5 * np.sqrt(cb) * float(width_um) / h_2d
        s_abs = np.abs(2.0 * Y / float(width_um))
        ux = np.where(fluid_mask, _brinkman_unit_mean_from_s(s_abs, lam), 0.0)
        uy = np.zeros_like(ux)
        flow_field = np.stack([ux, uy], axis=0).astype(np.float32)
    else:
        inlet_mask = np.zeros_like(fluid_mask)
        inlet_mask[:, 0] = fluid_mask[:, 0]
        out_edge = np.zeros_like(fluid_mask)
        out_edge[:, -1] = fluid_mask[:, -1]
        flow_field = solve_stokes_flow_on_mask(
            fluid_mask=fluid_mask,
            inlet_mask=inlet_mask,
            outlet_mask=out_edge,
            bounds_xy=bounds_xy,
            inlet_velocity=(1.0, 0.0),
            max_grid=max(nx, ny, 96),
            device=device,
            channel_height_um=h_2d,
            brinkman_coeff=cb,
        )

    outlet_mask = fluid_mask & (X >= length_um - max(20.0, 0.05 * length_um))
    taxis_field = (
        make_taxis_guidance_field(fluid_mask, outlet_mask, bounds_xy, device=device, mode=taxis_mode)
        if include_taxis
        else None
    )

    return build_sdf_from_binary_mask(
        fluid_mask=fluid_mask,
        bounds_xy=bounds_xy,
        flow_field_grid=flow_field,
        taxis_field_grid=taxis_field,
        target_exit_masks={"outlet": outlet_mask},
        device=device,
        channel_height_um=channel_height_um,
    )


def make_u_bend_maze_geometry(
    width_um: float = 320.0,
    height_um: float = 240.0,
    channel_width_um: float = 50.0,
    nx: int = 96,
    ny: int = 72,
    include_taxis: bool = False,
    device: Optional[Union[torch.device, str]] = None,
    channel_height_um: Optional[Union[float, ArrayLike]] = None,
    brinkman_coeff: float = 12.0,
    taxis_mode: str = "chemotaxis_diffusive",
    waypoints_xy: Optional[Sequence[Tuple[float, float]]] = None,
) -> Geometry2D:
    """
    180-degree serpentine U-bend microfluidic channel with divergence-free 2D/2.5D Brinkman-Stokes flow.

    Inlet enters upper-left arm (+x), turns smoothly around right semicircle, and exits lower-left arm (-x).
    """
    bounds_xy = (0.0, 0.0, float(width_um), float(height_um))
    xs = np.linspace(0.0, float(width_um), nx, dtype=np.float64)
    ys = np.linspace(0.0, float(height_um), ny, dtype=np.float64)
    X, Y = np.meshgrid(xs, ys, indexing="xy")

    half_w = 0.5 * float(channel_width_um)
    margin = max(14.0, 0.08 * float(height_um))
    y_mid = 0.5 * float(height_um)
    R_bend = max(half_w + 10.0, 0.5 * (float(height_um) - 2.0 * margin - float(channel_width_um)))
    x_bend = max(0.35 * float(width_um), float(width_um) - margin - R_bend - half_w)

    upper_arm = (X <= x_bend) & (np.abs(Y - (y_mid + R_bend)) <= half_w)
    lower_arm = (X <= x_bend) & (np.abs(Y - (y_mid - R_bend)) <= half_w)
    r_bend = np.sqrt((X - x_bend) ** 2 + (Y - y_mid) ** 2)
    bend_arc = (X > x_bend) & (np.abs(r_bend - R_bend) <= half_w)

    fluid_mask = upper_arm | lower_arm | bend_arc
    fluid_mask[0, :] = False
    fluid_mask[-1, :] = False
    fluid_mask[:, -1] = False

    inlet_mask = np.zeros_like(fluid_mask)
    inlet_mask[:, 0] = fluid_mask[:, 0] & (Y[:, 0] > y_mid)

    outlet_mask = np.zeros_like(fluid_mask)
    outlet_mask[:, 0] = fluid_mask[:, 0] & (Y[:, 0] < y_mid)

    flow_field = solve_stokes_flow_on_mask(
        fluid_mask=fluid_mask,
        inlet_mask=inlet_mask,
        outlet_mask=outlet_mask,
        bounds_xy=bounds_xy,
        inlet_velocity=(1.0, 0.0),
        max_grid=max(nx, ny, 96),
        device=device,
        channel_height_um=channel_height_um,
        brinkman_coeff=brinkman_coeff,
    )

    exit_region = fluid_mask & (X <= max(24.0, 0.08 * float(width_um))) & (Y < y_mid)
    if include_taxis:
        mode_norm = _normalize_taxis_mode(taxis_mode)
        eff_waypoints = waypoints_xy
        if mode_norm == "optical_switched_waypoints" and eff_waypoints is None:
            eff_waypoints = [
                (float(x_bend), float(y_mid + R_bend)),
                (float(x_bend + R_bend), float(y_mid)),
                (float(x_bend), float(y_mid - R_bend)),
                (16.0, float(y_mid - R_bend)),
            ]
        taxis_field = make_taxis_guidance_field(
            fluid_mask,
            exit_region,
            bounds_xy,
            device=device,
            mode=mode_norm,
            waypoints_xy=eff_waypoints,
        )
    else:
        taxis_field = None

    return build_sdf_from_binary_mask(
        fluid_mask=fluid_mask,
        bounds_xy=bounds_xy,
        flow_field_grid=flow_field,
        taxis_field_grid=taxis_field,
        target_exit_masks={"outlet": exit_region},
        device=device,
        channel_height_um=channel_height_um,
    )


def _dist_to_segment(
    X: np.ndarray,
    Y: np.ndarray,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
) -> np.ndarray:
    """Euclidean distance from grid coordinates (X, Y) to 2D line segment p0->p1."""
    vx = p1[0] - p0[0]
    vy = p1[1] - p0[1]
    len2 = max(vx * vx + vy * vy, 1e-12)
    t = np.clip(((X - p0[0]) * vx + (Y - p0[1]) * vy) / len2, 0.0, 1.0)
    px = p0[0] + t * vx
    py = p0[1] + t * vy
    return np.sqrt((X - px) ** 2 + (Y - py) ** 2)


def make_y_bifurcation_geometry(
    length_um: float = 420.0,
    height_um: float = 260.0,
    stem_width_um: float = 56.0,
    branch_widths_um: Tuple[float, float] = (50.0, 50.0),
    nx: int = 96,
    ny: int = 64,
    include_taxis: bool = False,
    taxis_target: str = "top_exit",
    device: Optional[Union[torch.device, str]] = None,
    channel_height_um: Optional[Union[float, ArrayLike]] = None,
    brinkman_coeff: float = 12.0,
    taxis_mode: str = "chemotaxis_diffusive",
    waypoints_xy: Optional[Sequence[Tuple[float, float]]] = None,
) -> Geometry2D:
    """
    2D / 2.5D Y-bifurcation microfluidic junction with divergence-free Brinkman-Stokes splitting
    across daughter branches.

    Populates target_exit_masks with 'top_exit' and 'bottom_exit'.
    """
    bounds_xy = (0.0, -0.5 * float(height_um), float(length_um), 0.5 * float(height_um))
    xs = np.linspace(bounds_xy[0], bounds_xy[2], nx, dtype=np.float64)
    ys = np.linspace(bounds_xy[1], bounds_xy[3], ny, dtype=np.float64)
    X, Y = np.meshgrid(xs, ys, indexing="xy")

    w_top, w_bot = float(branch_widths_um[0]), float(branch_widths_um[1])
    margin = max(16.0, 0.08 * float(height_um))
    y_top = 0.5 * float(height_um) - margin - 0.5 * w_top
    y_bot = -(0.5 * float(height_um) - margin - 0.5 * w_bot)

    x_split = 0.36 * float(length_um)
    x_bend = 0.78 * float(length_um)

    stem = (X <= x_split) & (np.abs(Y) <= 0.5 * float(stem_width_um))
    top_diag = _dist_to_segment(X, Y, (x_split, 0.0), (x_bend, y_top)) <= 0.5 * w_top
    top_out = (X >= x_bend) & (np.abs(Y - y_top) <= 0.5 * w_top)
    bot_diag = _dist_to_segment(X, Y, (x_split, 0.0), (x_bend, y_bot)) <= 0.5 * w_bot
    bot_out = (X >= x_bend) & (np.abs(Y - y_bot) <= 0.5 * w_bot)

    fluid_mask = stem | top_diag | top_out | bot_diag | bot_out
    fluid_mask[0, :] = False
    fluid_mask[-1, :] = False

    inlet_mask = np.zeros_like(fluid_mask)
    inlet_mask[:, 0] = fluid_mask[:, 0]
    outlet_mask = np.zeros_like(fluid_mask)
    outlet_mask[:, -1] = fluid_mask[:, -1]

    flow_field = solve_stokes_flow_on_mask(
        fluid_mask=fluid_mask,
        inlet_mask=inlet_mask,
        outlet_mask=outlet_mask,
        bounds_xy=bounds_xy,
        inlet_velocity=(1.0, 0.0),
        max_grid=max(nx, ny, 96),
        device=device,
        channel_height_um=channel_height_um,
        brinkman_coeff=brinkman_coeff,
    )

    exit_x_thresh = float(length_um) - max(30.0, 0.08 * float(length_um))
    top_exit = fluid_mask & (X >= exit_x_thresh) & (Y > 0.0)
    bot_exit = fluid_mask & (X >= exit_x_thresh) & (Y < 0.0)
    exit_masks = {"top_exit": top_exit, "bottom_exit": bot_exit}

    if include_taxis:
        if taxis_target not in exit_masks:
            raise ValueError(f"Unknown taxis_target='{taxis_target}'; expected 'top_exit' or 'bottom_exit'.")
        mode_norm = _normalize_taxis_mode(taxis_mode)
        eff_waypoints = waypoints_xy
        if mode_norm == "optical_switched_waypoints" and eff_waypoints is None:
            y_branch = y_top if taxis_target == "top_exit" else y_bot
            eff_waypoints = [(float(x_split), 0.0), (float(x_bend), float(y_branch))]
        taxis_field = make_taxis_guidance_field(
            fluid_mask,
            exit_masks[taxis_target],
            bounds_xy,
            device=device,
            mode=mode_norm,
            waypoints_xy=eff_waypoints,
        )
    else:
        taxis_field = None

    return build_sdf_from_binary_mask(
        fluid_mask=fluid_mask,
        bounds_xy=bounds_xy,
        flow_field_grid=flow_field,
        taxis_field_grid=taxis_field,
        target_exit_masks=exit_masks,
        device=device,
        channel_height_um=channel_height_um,
    )


def make_pillar_array_geometry(
    length_um: float = 440.0,
    width_um: float = 200.0,
    pillar_radius_um: float = 16.0,
    n_cols: int = 4,
    n_rows: int = 3,
    nx: int = 192,
    ny: int = 96,
    include_taxis: bool = False,
    device: Optional[Union[torch.device, str]] = None,
    channel_height_um: Optional[Union[float, ArrayLike]] = None,
    brinkman_coeff: float = 12.0,
    taxis_mode: str = "chemotaxis_diffusive",
    waypoints_xy: Optional[Sequence[Tuple[float, float]]] = None,
) -> Geometry2D:
    """
    Microfluidic channel containing a staggered (n_cols x n_rows) circular micropillar obstacle array
    with divergence-free 2D/2.5D Brinkman-Stokes flow and 'outlet' exit mask.
    """
    bounds_xy = (0.0, -0.5 * float(width_um), float(length_um), 0.5 * float(width_um))
    xs = np.linspace(bounds_xy[0], bounds_xy[2], nx, dtype=np.float64)
    ys = np.linspace(bounds_xy[1], bounds_xy[3], ny, dtype=np.float64)
    X, Y = np.meshgrid(xs, ys, indexing="xy")

    fluid_mask = np.ones((ny, nx), dtype=bool)
    fluid_mask[0, :] = False
    fluid_mask[-1, :] = False

    if n_cols > 0 and n_rows > 0:
        x_cols = np.linspace(0.24 * float(length_um), 0.76 * float(length_um), n_cols)
        max_y = max(0.0, 0.5 * float(width_um) - float(pillar_radius_um) - 18.0)
        if n_rows == 1:
            y_base = np.array([0.0], dtype=np.float64)
            stagger = 0.0
        else:
            y_base = np.linspace(-0.78 * max_y, 0.78 * max_y, n_rows)
            dy_p = float(y_base[1] - y_base[0]) if n_rows > 1 else 0.0
            stagger = min(0.25 * dy_p, 0.20 * max_y)

        r2 = float(pillar_radius_um) ** 2
        for col_idx, cx in enumerate(x_cols):
            shift = stagger if (col_idx % 2 == 1 and n_rows > 1) else -stagger if n_rows > 1 else 0.0
            for cy in y_base:
                fluid_mask[(X - cx) ** 2 + (Y - (cy + shift)) ** 2 <= r2] = False

    inlet_mask = np.zeros_like(fluid_mask)
    inlet_mask[:, 0] = fluid_mask[:, 0]
    outlet_mask = np.zeros_like(fluid_mask)
    outlet_mask[:, -1] = fluid_mask[:, -1]

    flow_field = solve_stokes_flow_on_mask(
        fluid_mask=fluid_mask,
        inlet_mask=inlet_mask,
        outlet_mask=outlet_mask,
        bounds_xy=bounds_xy,
        inlet_velocity=(1.0, 0.0),
        max_grid=max(nx, ny, 96),
        device=device,
        channel_height_um=channel_height_um,
        brinkman_coeff=brinkman_coeff,
    )

    outlet_region = fluid_mask & (X >= float(length_um) - max(30.0, 0.08 * float(length_um)))
    taxis_field = (
        make_taxis_guidance_field(
            fluid_mask,
            outlet_region,
            bounds_xy,
            device=device,
            mode=taxis_mode,
            waypoints_xy=waypoints_xy,
        )
        if include_taxis
        else None
    )

    return build_sdf_from_binary_mask(
        fluid_mask=fluid_mask,
        bounds_xy=bounds_xy,
        flow_field_grid=flow_field,
        taxis_field_grid=taxis_field,
        target_exit_masks={"outlet": outlet_region},
        device=device,
        channel_height_um=channel_height_um,
    )
