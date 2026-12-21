"""Strict zero-leakage tensor contracts, target schemas, and 2D boundary queries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

CONTINUOUS_TARGET_NAMES: Tuple[str, ...] = (
    "confinement_height_um",
    "chamber_major_um",
    "chamber_minor_um",
    "flow_shear_s_inv",
    "temperature_c",
)

DEFAULT_ROOM_TEMP_C: float = 22.0
DEFAULT_CELL_DIAM_UM: float = 10.0
UNCONFINED_HEIGHT_UM: float = 50.0

DISCRETE_TASKS: Dict[str, Tuple[str, ...]] = {
    "confinement_regime": (
        "tight_H10",
        "moderate_H30",
        "circular_40_60",
        "circular_120_200",
        "elliptical",
        "channel_flow",
        "unbounded",
    ),
    "flow_regime": ("no_flow", "poiseuille_flow"),
    "stimulus_regime": (
        "red_light",
        "white_light",
        "blue_light",
        "thermal_cold",
        "thermal_opt",
        "thermal_hot",
        "heat_killed",
        "live_uni",
        "demembranated",
    ),
}

VALID_GEOM_TYPES = frozenset(
    {
        "none",
        "channel_walls",
        "circular_chamber",
        "elliptical_chamber",
        "mixed_analytical",
        "polygon",
        "sdf_mask",
    }
)

FORBIDDEN_OBSERVATION_ATTRS = frozenset(
    {
        "env_labels",
        "condition_id",
        "condition_name",
        "condition_names",
        "flow_rate",
        "flow_shear_s_inv",
        "confinement_height_um",
        "height_um",
        "chamber_major_um",
        "chamber_minor_um",
        "temperature_c",
        "stimulus",
        "dataset_id",
        "dataset_name",
        "dataset_names",
        "confinement_regime",
        "flow_regime",
        "stimulus_regime",
        "cont_targets",
        "disc_targets",
    }
)


@dataclass(frozen=True)
class Geometry2D:
    """2D top-down observable channel/chamber geometry ONLY (restricted to Module 3 dreaming by default)."""

    geom_type: str  # "none" | "channel_walls" | "circular_chamber" | "elliptical_chamber" | "polygon" | "sdf_mask"
    bounds_xy: Optional[torch.Tensor] = None  # FloatTensor[B, 4] -> (x_min, y_min, x_max, y_max) in um
    center_axes: Optional[torch.Tensor] = None  # FloatTensor[B, 4] -> (cx, cy, rx, ry) half-axes in um
    polygon_verts: Optional[torch.Tensor] = None  # FloatTensor[B, P, 2]
    polygon_mask: Optional[torch.Tensor] = None  # BoolTensor[B, P]
    sdf_grid: Optional[torch.Tensor] = None  # FloatTensor[B, 1, H_g, W_g] in um (>0 fluid, <0 wall)
    sdf_bounds_xy: Optional[torch.Tensor] = None  # FloatTensor[B, 4] -> (x_min, y_min, x_max, y_max) in um
    flow_field_grid: Optional[torch.Tensor] = None  # FloatTensor[B, 2, H_g, W_g] normalized flow field
    taxis_field_grid: Optional[torch.Tensor] = None  # FloatTensor[B, 2, H_g, W_g] local guidance gradient
    target_exit_masks: Optional[Dict[str, torch.Tensor]] = None  # {name: Float/BoolTensor[B, 1, H_g, W_g] or [B, 4]}
    geom_type_ids: Optional[torch.Tensor] = None  # LongTensor[B]: 0=none, 1=channel_walls, 2=circular_chamber, 3=elliptical_chamber
    height_grid_um: Optional[torch.Tensor] = None  # FloatTensor[B, 1, H_g, W_g] local vertical depth H(x, y) in um

    def to(self, device: torch.device | str) -> "Geometry2D":
        return Geometry2D(
            geom_type=self.geom_type,
            bounds_xy=self.bounds_xy.to(device) if self.bounds_xy is not None else None,
            center_axes=self.center_axes.to(device) if self.center_axes is not None else None,
            polygon_verts=self.polygon_verts.to(device) if self.polygon_verts is not None else None,
            polygon_mask=self.polygon_mask.to(device) if self.polygon_mask is not None else None,
            sdf_grid=self.sdf_grid.to(device) if self.sdf_grid is not None else None,
            sdf_bounds_xy=self.sdf_bounds_xy.to(device) if self.sdf_bounds_xy is not None else None,
            flow_field_grid=self.flow_field_grid.to(device) if self.flow_field_grid is not None else None,
            taxis_field_grid=self.taxis_field_grid.to(device) if self.taxis_field_grid is not None else None,
            target_exit_masks=(
                {k: v.to(device) for k, v in self.target_exit_masks.items()}
                if self.target_exit_masks is not None
                else None
            ),
            geom_type_ids=self.geom_type_ids.to(device) if self.geom_type_ids is not None else None,
            height_grid_um=self.height_grid_um.to(device) if self.height_grid_um is not None else None,
        )


@dataclass(frozen=True)
class TopDownObservationBatch:
    """
    STRICT ZERO-LEAKAGE INPUT CONTRACT.
    Contains ONLY 2D top-down microscope observables. Must NEVER contain
    ground-truth environment labels, dataset IDs, or oracle condition IDs.
    """

    positions: torch.Tensor  # FloatTensor[B, N, T, 2] in um
    times: torch.Tensor  # FloatTensor[B, N, T] in seconds
    mask: torch.Tensor  # BoolTensor[B, N, T] (True = valid frame)
    traj_mask: torch.Tensor  # BoolTensor[B, N] (True = valid trajectory in FOV set)
    boundary_dist: Optional[torch.Tensor] = None  # FloatTensor[B, N, T, 1]
    wall_normal: Optional[torch.Tensor] = None  # FloatTensor[B, N, T, 2]
    geometry: Optional[Geometry2D] = None  # Restricted to Module 3 dreaming unless known-wall ablation

    def validate(self) -> None:
        # Check for any forbidden attribute attached dynamically or via subclassing.
        for attr in FORBIDDEN_OBSERVATION_ATTRS:
            if hasattr(self, attr):
                raise ValueError(
                    f"Zero-leakage contract violation: forbidden attribute '{attr}' found on TopDownObservationBatch."
                )

        if self.positions.ndim != 4 or self.positions.shape[-1] != 2:
            raise ValueError(f"Expected positions shape [B, N, T, 2], got {tuple(self.positions.shape)}")
        if not self.positions.is_floating_point():
            raise ValueError(f"positions must be floating-point, got {self.positions.dtype}")

        B, N, T, _ = self.positions.shape
        if self.times.shape != (B, N, T) or not self.times.is_floating_point():
            raise ValueError(
                f"Expected floating times shape {(B, N, T)}, got {tuple(self.times.shape)} ({self.times.dtype})"
            )
        if self.mask.shape != (B, N, T) or self.mask.dtype != torch.bool:
            raise ValueError(
                f"Expected bool mask shape {(B, N, T)}, got {tuple(self.mask.shape)} ({self.mask.dtype})"
            )
        if self.traj_mask.shape != (B, N) or self.traj_mask.dtype != torch.bool:
            raise ValueError(
                f"Expected bool traj_mask shape {(B, N)}, got {tuple(self.traj_mask.shape)} ({self.traj_mask.dtype})"
            )

        if self.mask.any():
            valid_pos = self.positions[self.mask]
            valid_t = self.times[self.mask]
            if not torch.isfinite(valid_pos).all():
                raise ValueError("Non-finite values in positions where mask == True.")
            if not torch.isfinite(valid_t).all():
                raise ValueError("Non-finite values in times where mask == True.")

        if self.boundary_dist is not None:
            if self.boundary_dist.shape != (B, N, T, 1) or not self.boundary_dist.is_floating_point():
                raise ValueError(
                    f"Expected floating boundary_dist shape {(B, N, T, 1)}, got {tuple(self.boundary_dist.shape)}"
                )
            if self.mask.any() and not torch.isfinite(self.boundary_dist[self.mask]).all():
                raise ValueError("Non-finite values in boundary_dist where mask == True.")

        if self.wall_normal is not None:
            if self.wall_normal.shape != (B, N, T, 2) or not self.wall_normal.is_floating_point():
                raise ValueError(
                    f"Expected floating wall_normal shape {(B, N, T, 2)}, got {tuple(self.wall_normal.shape)}"
                )
            if self.mask.any() and not torch.isfinite(self.wall_normal[self.mask]).all():
                raise ValueError("Non-finite values in wall_normal where mask == True.")

        if self.geometry is not None:
            if self.geometry.geom_type not in VALID_GEOM_TYPES:
                raise ValueError(f"Unknown Geometry2D.geom_type: {self.geometry.geom_type}")
            if self.geometry.bounds_xy is not None and self.geometry.bounds_xy.shape != (B, 4):
                raise ValueError(
                    f"Expected bounds_xy shape {(B, 4)}, got {tuple(self.geometry.bounds_xy.shape)}"
                )
            if self.geometry.center_axes is not None and self.geometry.center_axes.shape != (B, 4):
                raise ValueError(
                    f"Expected center_axes shape {(B, 4)}, got {tuple(self.geometry.center_axes.shape)}"
                )
            if self.geometry.geom_type_ids is not None and self.geometry.geom_type_ids.shape != (B,):
                raise ValueError(
                    f"Expected geom_type_ids shape {(B,)}, got {tuple(self.geometry.geom_type_ids.shape)}"
                )
            if self.geometry.sdf_bounds_xy is not None:
                if self.geometry.sdf_bounds_xy.shape != (B, 4):
                    raise ValueError(
                        f"Expected sdf_bounds_xy shape {(B, 4)}, got {tuple(self.geometry.sdf_bounds_xy.shape)}"
                    )
                if not torch.isfinite(self.geometry.sdf_bounds_xy).all():
                    raise ValueError("Non-finite values in Geometry2D.sdf_bounds_xy.")
            if self.geometry.sdf_grid is not None:
                if self.geometry.sdf_grid.ndim != 4 or self.geometry.sdf_grid.shape[:2] != (B, 1):
                    raise ValueError(
                        f"Expected sdf_grid shape {(B, 1, 'H_g', 'W_g')}, got {tuple(self.geometry.sdf_grid.shape)}"
                    )
                if not torch.isfinite(self.geometry.sdf_grid).all():
                    raise ValueError("Non-finite values in Geometry2D.sdf_grid.")
            if self.geometry.flow_field_grid is not None:
                if self.geometry.flow_field_grid.ndim != 4 or self.geometry.flow_field_grid.shape[:2] != (B, 2):
                    raise ValueError(
                        f"Expected flow_field_grid shape {(B, 2, 'H_g', 'W_g')}, got {tuple(self.geometry.flow_field_grid.shape)}"
                    )
                if not torch.isfinite(self.geometry.flow_field_grid).all():
                    raise ValueError("Non-finite values in Geometry2D.flow_field_grid.")
            if self.geometry.taxis_field_grid is not None:
                if self.geometry.taxis_field_grid.ndim != 4 or self.geometry.taxis_field_grid.shape[:2] != (B, 2):
                    raise ValueError(
                        f"Expected taxis_field_grid shape {(B, 2, 'H_g', 'W_g')}, got {tuple(self.geometry.taxis_field_grid.shape)}"
                    )
                if not torch.isfinite(self.geometry.taxis_field_grid).all():
                    raise ValueError("Non-finite values in Geometry2D.taxis_field_grid.")
            if self.geometry.target_exit_masks is not None:
                for ex_name, ex_tensor in self.geometry.target_exit_masks.items():
                    if ex_tensor.shape[0] != B:
                        raise ValueError(
                            f"Expected target_exit_masks['{ex_name}'] batch size {B}, got {tuple(ex_tensor.shape)}"
                        )
            if self.geometry.height_grid_um is not None:
                if self.geometry.height_grid_um.ndim != 4 or self.geometry.height_grid_um.shape[:2] != (B, 1):
                    raise ValueError(
                        f"Expected height_grid_um shape {(B, 1, 'H_g', 'W_g')}, got {tuple(self.geometry.height_grid_um.shape)}"
                    )
                if not torch.isfinite(self.geometry.height_grid_um).all():
                    raise ValueError("Non-finite values in Geometry2D.height_grid_um.")

    def blind_copy(self) -> "TopDownObservationBatch":
        """Return a strict blind-geometry copy for Module 1 & Module 2 default probing."""
        return TopDownObservationBatch(
            positions=self.positions,
            times=self.times,
            mask=self.mask,
            traj_mask=self.traj_mask,
            boundary_dist=None,
            wall_normal=None,
            geometry=None,
        )

    def slice_time(self, start: int = 0, end: Optional[int] = None) -> "TopDownObservationBatch":
        """Slice time dimension cleanly (e.g. [:obs_steps] for strict temporal causality)."""
        sl = slice(start, end)
        return TopDownObservationBatch(
            positions=self.positions[:, :, sl, :],
            times=self.times[:, :, sl],
            mask=self.mask[:, :, sl],
            traj_mask=self.traj_mask,
            boundary_dist=self.boundary_dist[:, :, sl, :] if self.boundary_dist is not None else None,
            wall_normal=self.wall_normal[:, :, sl, :] if self.wall_normal is not None else None,
            geometry=self.geometry,
        )

    def to(self, device: torch.device | str) -> "TopDownObservationBatch":
        return TopDownObservationBatch(
            positions=self.positions.to(device),
            times=self.times.to(device),
            mask=self.mask.to(device),
            traj_mask=self.traj_mask.to(device),
            boundary_dist=self.boundary_dist.to(device) if self.boundary_dist is not None else None,
            wall_normal=self.wall_normal.to(device) if self.wall_normal is not None else None,
            geometry=self.geometry.to(device) if self.geometry is not None else None,
        )


@dataclass(frozen=True)
class PhysicalDesignSpec:
    """
    Leak-free CAD / physical microenvironment specification for Module 3 World Model.
    NEVER contains missingness masks (`is_measured` / `cont_mask`) or zero-imputation shortcuts:
      - Unvaried ambient room-temperature datasets use `DEFAULT_ROOM_TEMP_C = 22.0` C.
      - Open/deep chambers use `UNCONFINED_HEIGHT_UM = 50.0` um, saturating dimensionless
        clearance `kappa_H(x) = clip((H(x) - d_cell)/d_cell, 0, 2)` identically to `2.0` (matching H >= 30 um).
      - Quiescent chambers use physical `flow_shear_s_inv = 0.0`.
    """

    height_um: Optional[torch.Tensor] = None              # FloatTensor[B] in um (default 50.0)
    height_grid_um: Optional[torch.Tensor] = None         # FloatTensor[B, 1, H_g, W_g] in um
    temperature_c: Optional[torch.Tensor] = None          # FloatTensor[B] in C (default 22.0)
    flow_shear_s_inv: Optional[torch.Tensor] = None       # FloatTensor[B] in s^-1 (default 0.0)
    carrier_flow_speed_um_s: Optional[torch.Tensor] = None  # Optional FloatTensor[B] in um/s
    blue_photoshock: Optional[torch.Tensor] = None        # Optional FloatTensor[B] in [0, 1]
    # Analytical biophysical What-If sensitivity parameters for pre-fabrication CAD exploration:
    cell_diam_mean_um: Union[float, torch.Tensor] = DEFAULT_CELL_DIAM_UM  # Scalar or FloatTensor[B] (um)
    cell_diam_std_um: float = 0.0                         # Polydisperse diameter std sigma_d (um)
    squeeze_steepness_scale: float = 1.0                  # Parametric steric clearance envelope slope multiplier
    sedimentation_eta: Union[float, torch.Tensor] = 0.0   # Scalar or FloatTensor[B] in [0, 1]
    eyespot_occlusion_eta: Union[float, torch.Tensor] = 0.0  # Scalar or FloatTensor[B] in [0, 1]
    crowding_density_scale: float = 0.0                   # Multi-swimmer excluded-volume crowding scale in [0, 2]

    def to(self, device: torch.device | str) -> "PhysicalDesignSpec":
        return PhysicalDesignSpec(
            height_um=self.height_um.to(device) if self.height_um is not None else None,
            height_grid_um=self.height_grid_um.to(device) if self.height_grid_um is not None else None,
            temperature_c=self.temperature_c.to(device) if self.temperature_c is not None else None,
            flow_shear_s_inv=self.flow_shear_s_inv.to(device) if self.flow_shear_s_inv is not None else None,
            carrier_flow_speed_um_s=(
                self.carrier_flow_speed_um_s.to(device) if self.carrier_flow_speed_um_s is not None else None
            ),
            blue_photoshock=self.blue_photoshock.to(device) if self.blue_photoshock is not None else None,
            cell_diam_mean_um=(
                self.cell_diam_mean_um.to(device)
                if isinstance(self.cell_diam_mean_um, torch.Tensor)
                else float(self.cell_diam_mean_um)
            ),
            cell_diam_std_um=float(self.cell_diam_std_um),
            squeeze_steepness_scale=float(self.squeeze_steepness_scale),
            sedimentation_eta=(
                self.sedimentation_eta.to(device)
                if isinstance(self.sedimentation_eta, torch.Tensor)
                else float(self.sedimentation_eta)
            ),
            eyespot_occlusion_eta=(
                self.eyespot_occlusion_eta.to(device)
                if isinstance(self.eyespot_occlusion_eta, torch.Tensor)
                else float(self.eyespot_occlusion_eta)
            ),
            crowding_density_scale=float(self.crowding_density_scale),
        )


def compute_dimensionless_clearance_kappa_h(
    height_um: torch.Tensor,
    d_cell_um: Union[float, torch.Tensor] = DEFAULT_CELL_DIAM_UM,
) -> torch.Tensor:
    """
    Dimensionless vertical clearance ratio kappa_H(x) = clip((H(x) - d_cell) / d_cell, 0.0, 2.0).
    Supports scalar or per-swimmer polydisperse `d_cell_um` tensor.
    Ensures H >= 3*d_cell and all open/deep wells saturate identically to 2.0.
    """
    if isinstance(d_cell_um, torch.Tensor):
        d_safe = d_cell_um.to(device=height_um.device, dtype=height_um.dtype).clamp(min=1e-3)
        return ((height_um - d_safe) / d_safe).clamp(0.0, 2.0)
    d_f = float(max(float(d_cell_um), 1e-3))
    return ((height_um - d_f) / d_f).clamp(0.0, 2.0)


def build_leak_free_phys_spec(
    raw_cont_targets: torch.Tensor,
    cont_mask: torch.Tensor,
    disc_targets: Optional[Dict[str, torch.Tensor]] = None,
    geometry: Optional[Geometry2D] = None,
) -> PhysicalDesignSpec:
    """
    Construct a leak-free `PhysicalDesignSpec` for Module 3 from physical values without exposing
    `cont_mask` booleans or zero-filling unmeasured dimensions:
      - Unmeasured height -> `UNCONFINED_HEIGHT_UM` (50.0 um -> kappa_H == 2.0, identical to H >= 30 um)
      - Unmeasured temperature -> `DEFAULT_ROOM_TEMP_C` (22.0 C ambient room temperature)
      - Unmeasured shear -> `0.0` s^-1 (quiescent chamber)
    """
    device = raw_cont_targets.device
    dtype = raw_cont_targets.dtype
    B = raw_cont_targets.shape[0]

    h_default = torch.full((B,), UNCONFINED_HEIGHT_UM, device=device, dtype=dtype)
    h_um = torch.where(cont_mask[:, 0] & torch.isfinite(raw_cont_targets[:, 0]), raw_cont_targets[:, 0], h_default)

    t_default = torch.full((B,), DEFAULT_ROOM_TEMP_C, device=device, dtype=dtype)
    temp_c = torch.where(cont_mask[:, 4] & torch.isfinite(raw_cont_targets[:, 4]), raw_cont_targets[:, 4], t_default)

    s_default = torch.zeros((B,), device=device, dtype=dtype)
    shear = torch.where(cont_mask[:, 3] & torch.isfinite(raw_cont_targets[:, 3]), raw_cont_targets[:, 3].clamp(min=0.0), s_default)

    blue = torch.zeros((B,), device=device, dtype=dtype)
    if disc_targets is not None and "stimulus_regime" in disc_targets:
        stim_names = DISCRETE_TASKS["stimulus_regime"]
        if "blue_light" in stim_names:
            blue_idx = stim_names.index("blue_light")
            blue = (disc_targets["stimulus_regime"].to(device=device) == blue_idx).to(dtype)

    h_grid = geometry.height_grid_um if (geometry is not None and geometry.height_grid_um is not None) else None
    return PhysicalDesignSpec(
        height_um=h_um,
        height_grid_um=h_grid,
        temperature_c=temp_c,
        flow_shear_s_inv=shear,
        carrier_flow_speed_um_s=None,
        blue_photoshock=blue,
    )


@dataclass(frozen=True)
class EnvironmentTargets:
    """Training/evaluation-only target container. NEVER passed to model.forward()."""

    cont_targets: torch.Tensor  # FloatTensor[B, 5] standardized targets (masked where unmeasured)
    cont_mask: torch.Tensor  # BoolTensor[B, 5] (True where dataset measures target k)
    disc_targets: Dict[str, torch.Tensor]  # {task_name: LongTensor[B]} (-1 where not measured)
    dataset_names: List[str]  # Length B, used ONLY for logging/split stratification
    condition_names: List[str]  # Length B, used ONLY for logging/atlas grouping

    def to(self, device: torch.device | str) -> "EnvironmentTargets":
        return EnvironmentTargets(
            cont_targets=self.cont_targets.to(device),
            cont_mask=self.cont_mask.to(device),
            disc_targets={k: v.to(device) for k, v in self.disc_targets.items()},
            dataset_names=self.dataset_names,
            condition_names=self.condition_names,
        )


@dataclass
class PerceptionOutput:
    z_mot: torch.Tensor  # FloatTensor[B, N, T, D_mot]
    mode_logits: torch.Tensor  # FloatTensor[B, N, T, 4]
    mode_probs: torch.Tensor  # FloatTensor[B, N, T, 4]
    kin_pred: Optional[torch.Tensor] = None  # FloatTensor[B, N, T-1, 16]


@dataclass
class SpatialFieldProbeOutput:
    grid_bounds_xy: torch.Tensor  # FloatTensor[B, 4] -> (x_min, y_min, x_max, y_max)
    grid_shape: Tuple[int, int]  # (G_y, G_x)
    z_env_field: torch.Tensor  # FloatTensor[B, G_y, G_x, D_env]
    cont_mean_field: torch.Tensor  # FloatTensor[B, G_y, G_x, 5]
    cont_std_field: torch.Tensor  # FloatTensor[B, G_y, G_x, 5]
    flow_prob_field: torch.Tensor  # FloatTensor[B, G_y, G_x]
    patch_coverage: torch.Tensor  # FloatTensor[B, G_y, G_x]
    identifiability_field: Optional[torch.Tensor] = None  # FloatTensor[B, G_y, G_x, 5]
    branch_summaries: Optional[Dict[str, Dict[str, torch.Tensor]]] = None


@dataclass
class ProbeOutput:
    z_trait: torch.Tensor  # FloatTensor[B, N, D_trait]
    u_env_local: torch.Tensor  # FloatTensor[B, N, D_env]
    z_env: torch.Tensor  # FloatTensor[B, D_env]
    env_logvar: torch.Tensor  # FloatTensor[B, D_env]
    cont_mean: torch.Tensor  # FloatTensor[B, 5]
    cont_std: torch.Tensor  # FloatTensor[B, 5]
    disc_logits: Dict[str, torch.Tensor]  # {task_name: FloatTensor[B, C_k]}
    probe_confidence: torch.Tensor  # FloatTensor[B, 1] in (0, 1]
    identifiability_index: Optional[torch.Tensor] = None  # FloatTensor[B, 5] in [0, 1]
    applicability_mask: Optional[torch.Tensor] = None  # BoolTensor[B, 5]
    raw_cont_mean: Optional[torch.Tensor] = None  # FloatTensor[B, 5]
    raw_cont_std: Optional[torch.Tensor] = None  # FloatTensor[B, 5]
    rel_logits: Optional[torch.Tensor] = None  # FloatTensor[B, N]
    spatial_field: Optional[SpatialFieldProbeOutput] = None
    z_batch: Optional[torch.Tensor] = None  # FloatTensor[B, 4] -> (delta_log_v, signed_omega0, chiral_abs_omega0, delta_log_dr)
    conformal_halfwidth_90: Optional[torch.Tensor] = None  # FloatTensor[B, 5] locally adaptive split-conformal 90% half-width
    observability_mask: Optional[torch.Tensor] = None  # BoolTensor[B, 5] true physical kinematic/geometric observability
    vigor_shift_index: Optional[torch.Tensor] = None  # FloatTensor[B, 1] unanchored motility vigor shift index when no control ref is supplied
    has_batch_reference: bool = False  # True iff same-batch room-temperature reference z_batch_ref was supplied


@dataclass
class RolloutOutput:
    pred_positions: torch.Tensor  # FloatTensor[B, N, H, 2]
    pred_disp_mean: torch.Tensor  # FloatTensor[B, N, H, 2]
    pred_disp_std: torch.Tensor  # FloatTensor[B, N, H, 2]
    pred_mode_logits: torch.Tensor  # FloatTensor[B, N, H, 4]
    spatial_density: Optional[torch.Tensor] = None  # FloatTensor[B, G_y, G_x]
    passage_rate: Optional[torch.Tensor] = None  # FloatTensor[B, 1]
    trapping_rate: Optional[torch.Tensor] = None  # FloatTensor[B, 1]
    sampled_positions: Optional[torch.Tensor] = None  # FloatTensor[B, K, N, H, 2]


def _points_in_polygon(
    pts: torch.Tensor,
    v_b: torch.Tensor,
    v_next: torch.Tensor,
) -> torch.Tensor:
    """Ray-cast point-in-polygon check for arbitrary (including non-convex) simple polygons."""
    px = pts[:, 0:1]
    py = pts[:, 1:2]
    x1 = v_b[:, 0].unsqueeze(0)
    y1 = v_b[:, 1].unsqueeze(0)
    x2 = v_next[:, 0].unsqueeze(0)
    y2 = v_next[:, 1].unsqueeze(0)
    cond = (y1 > py) != (y2 > py)
    dy = y2 - y1
    safe_dy = torch.where(dy.abs() > 1e-12, dy, torch.full_like(dy, 1e-12))
    x_intersect = x1 + (py - y1) * (x2 - x1) / safe_dy
    return ((cond & (px < x_intersect)).sum(dim=-1) % 2) == 1


def _resolve_grid_bounds(geometry: Geometry2D, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    bounds = geometry.sdf_bounds_xy if geometry.sdf_bounds_xy is not None else geometry.bounds_xy
    if bounds is None:
        raise ValueError("Geometry2D grid query requires sdf_bounds_xy (or bounds_xy).")
    bounds = bounds.to(device=device, dtype=dtype)
    if bounds.shape[0] == 1 and batch_size > 1:
        bounds = bounds.expand(batch_size, 4)
    return bounds


def _sample_grid_field(
    grid: torch.Tensor,
    pos_flat: torch.Tensor,
    bounds: torch.Tensor,
) -> torch.Tensor:
    """
    Bilinear grid_sample with row 0 = y_min, align_corners=True, padding_mode='border'.
    grid: [B_g, C, H_g, W_g], pos_flat: [B, M, 2], bounds: [B, 4] -> [B, M, C].
    """
    B, M, _ = pos_flat.shape
    grid_dev = grid.to(device=pos_flat.device, dtype=pos_flat.dtype)
    if grid_dev.shape[0] == 1 and B > 1:
        grid_dev = grid_dev.expand(B, -1, -1, -1)
    x_min = bounds[:, 0:1]
    y_min = bounds[:, 1:2]
    span_x = (bounds[:, 2:3] - x_min).clamp(min=1e-6)
    span_y = (bounds[:, 3:4] - y_min).clamp(min=1e-6)
    gx = 2.0 * (pos_flat[..., 0] - x_min) / span_x - 1.0
    gy = 2.0 * (pos_flat[..., 1] - y_min) / span_y - 1.0
    norm_coords = torch.stack([gx, gy], dim=-1).unsqueeze(1)  # [B, 1, M, 2]
    sampled = F.grid_sample(
        grid_dev, norm_coords, mode="bilinear", padding_mode="border", align_corners=True
    )  # [B, C, 1, M]
    return sampled.squeeze(2).transpose(1, 2)  # [B, M, C]


def query_sdf_and_normal(
    pos_um: torch.Tensor,
    geometry: Optional[Geometry2D],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Pure-PyTorch differentiable 2D signed distance field & inward unit normal query.

    Supports all Geometry2D modes including arbitrary non-convex `polygon` (ray-cast
    oriented normals) and `sdf_mask` (`F.grid_sample` with `row 0 = y_min`,
    `align_corners=True`, `padding_mode='border'`, and exact out-of-bounds analytic
    fallback pointing back into `sdf_bounds_xy`).

    Args:
        pos_um: FloatTensor[B, ..., 2] in um.
        geometry: Optional Geometry2D.

    Returns:
        signed_d: FloatTensor[B, ..., 1] in um (>0 fluid interior, <0 solid/outside).
        n_wall: FloatTensor[B, ..., 2] unit inward normal pointing into fluid interior.
    """
    lead_shape = pos_um.shape[:-1]
    device = pos_um.device
    dtype = pos_um.dtype

    if geometry is None or geometry.geom_type == "none":
        return (
            torch.full((*lead_shape, 1), 1e4, device=device, dtype=dtype),
            torch.zeros((*lead_shape, 2), device=device, dtype=dtype),
        )

    B = pos_um.shape[0]
    flat_pos = pos_um.reshape(B, -1, 2)
    M = flat_pos.shape[1]
    eps = 1e-6

    if geometry.geom_type == "channel_walls":
        if geometry.bounds_xy is None:
            raise ValueError("Geometry2D(geom_type='channel_walls') requires bounds_xy.")
        bounds = geometry.bounds_xy.to(device=device, dtype=dtype)
        if bounds.shape[0] == 1 and B > 1:
            bounds = bounds.expand(B, 4)
        y_min = bounds[:, 1:2]
        y_max = bounds[:, 3:4]
        y = flat_pos[..., 1]
        d_bot = y - y_min
        d_top = y_max - y
        use_bot = d_bot <= d_top
        signed_d = torch.where(use_bot, d_bot, d_top).unsqueeze(-1)
        nx = torch.zeros((B, M), device=device, dtype=dtype)
        ny = torch.where(use_bot, torch.ones_like(y), -torch.ones_like(y))
        n_wall = torch.stack([nx, ny], dim=-1)

    elif geometry.geom_type in ("circular_chamber", "elliptical_chamber"):
        if geometry.center_axes is None:
            raise ValueError(f"Geometry2D(geom_type='{geometry.geom_type}') requires center_axes.")
        ca = geometry.center_axes.to(device=device, dtype=dtype)
        if ca.shape[0] == 1 and B > 1:
            ca = ca.expand(B, 4)
        cx, cy = ca[:, 0:1], ca[:, 1:2]
        rx = ca[:, 2:3].clamp(min=1e-3)
        ry = ca[:, 3:4].clamp(min=1e-3)

        dx = flat_pos[..., 0] - cx
        dy = flat_pos[..., 1] - cy
        u = dx / rx
        v = dy / ry
        rho = torch.sqrt(u * u + v * v + 1e-12)

        gx = u / rx
        gy = v / ry
        g_norm = torch.sqrt(gx * gx + gy * gy + 1e-12)

        d_raw = (1.0 - rho) * (rho / g_norm)
        near_center = rho < 1e-4
        d_center = torch.minimum(rx, ry).expand_as(d_raw)
        signed_d = torch.where(near_center, d_center, d_raw).unsqueeze(-1)

        nx = torch.where(near_center, torch.zeros_like(gx), -gx / g_norm)
        ny = torch.where(near_center, torch.zeros_like(gy), -gy / g_norm)
        n_wall = torch.stack([nx, ny], dim=-1)

    elif geometry.geom_type == "mixed_analytical":
        if geometry.geom_type_ids is None:
            raise ValueError("Geometry2D(geom_type='mixed_analytical') requires geom_type_ids.")
        gids = geometry.geom_type_ids.to(device=device, dtype=torch.long)
        if gids.shape[0] == 1 and B > 1:
            gids = gids.expand(B)
        bounds = (
            geometry.bounds_xy.to(device=device, dtype=dtype)
            if geometry.bounds_xy is not None
            else torch.zeros((B, 4), device=device, dtype=dtype)
        )
        if bounds.shape[0] == 1 and B > 1:
            bounds = bounds.expand(B, 4)
        ca = (
            geometry.center_axes.to(device=device, dtype=dtype)
            if geometry.center_axes is not None
            else torch.zeros((B, 4), device=device, dtype=dtype)
        )
        if ca.shape[0] == 1 and B > 1:
            ca = ca.expand(B, 4)

        # Channel walls (gid == 1)
        y_min = bounds[:, 1:2]
        y_max = bounds[:, 3:4]
        y = flat_pos[..., 1]
        d_bot = y - y_min
        d_top = y_max - y
        use_bot = d_bot <= d_top
        sd_chan = torch.where(use_bot, d_bot, d_top).unsqueeze(-1)
        nw_chan = torch.stack(
            [torch.zeros((B, M), device=device, dtype=dtype), torch.where(use_bot, torch.ones_like(y), -torch.ones_like(y))],
            dim=-1,
        )

        # Circular / elliptical chambers (gid >= 2)
        cx, cy = ca[:, 0:1], ca[:, 1:2]
        rx = ca[:, 2:3].clamp(min=1e-3)
        ry = ca[:, 3:4].clamp(min=1e-3)
        u = (flat_pos[..., 0] - cx) / rx
        v = (flat_pos[..., 1] - cy) / ry
        rho = torch.sqrt(u * u + v * v + 1e-12)
        gx = u / rx
        gy = v / ry
        g_norm = torch.sqrt(gx * gx + gy * gy + 1e-12)
        d_raw = (1.0 - rho) * (rho / g_norm)
        near_center = rho < 1e-4
        sd_ell = torch.where(near_center, torch.minimum(rx, ry).expand_as(d_raw), d_raw).unsqueeze(-1)
        nw_ell = torch.stack(
            [
                torch.where(near_center, torch.zeros_like(gx), -gx / g_norm),
                torch.where(near_center, torch.zeros_like(gy), -gy / g_norm),
            ],
            dim=-1,
        )

        is_chan = (gids == 1).view(B, 1, 1)
        is_ell = (gids >= 2).view(B, 1, 1)
        sd_none = torch.full((B, M, 1), 1e4, device=device, dtype=dtype)
        nw_none = torch.zeros((B, M, 2), device=device, dtype=dtype)
        signed_d = torch.where(is_chan, sd_chan, torch.where(is_ell, sd_ell, sd_none))
        n_wall = torch.where(is_chan, nw_chan, torch.where(is_ell, nw_ell, nw_none))

    elif geometry.geom_type == "polygon":
        if geometry.polygon_verts is None:
            raise ValueError("Geometry2D(geom_type='polygon') requires polygon_verts.")
        verts = geometry.polygon_verts.to(device=device, dtype=dtype)
        if verts.shape[0] == 1 and B > 1:
            verts = verts.expand(B, -1, -1)
        P = verts.shape[1]
        if geometry.polygon_mask is not None:
            pmask = geometry.polygon_mask.to(device=device, dtype=torch.bool)
            if pmask.shape[0] == 1 and B > 1:
                pmask = pmask.expand(B, -1)
        else:
            pmask = torch.ones((B, P), device=device, dtype=torch.bool)

        d_list = []
        n_list = []
        for b in range(B):
            v_b = verts[b][pmask[b]]  # [K, 2]
            if v_b.shape[0] < 3:
                d_list.append(torch.full((M, 1), 1e4, device=device, dtype=dtype))
                n_list.append(torch.zeros((M, 2), device=device, dtype=dtype))
                continue
            v_next = torch.roll(v_b, shifts=-1, dims=0)
            edge = v_next - v_b
            edge_len2 = (edge * edge).sum(dim=-1, keepdim=True).clamp(min=eps)
            edge_len = torch.sqrt(edge_len2)

            p_b = flat_pos[b].unsqueeze(1)  # [M, 1, 2]
            rel = p_b - v_b.unsqueeze(0)
            proj = ((rel * edge.unsqueeze(0)).sum(dim=-1, keepdim=True) / edge_len2.unsqueeze(0)).clamp(0.0, 1.0)
            closest = v_b.unsqueeze(0) + proj * edge.unsqueeze(0)  # [M, K, 2]
            diff = p_b - closest
            dists = torch.sqrt((diff * diff).sum(dim=-1) + 1e-12)  # [M, K]
            min_dist, min_idx = dists.min(dim=-1)  # [M]

            # Exact ray-cast inside/outside check for non-convex polygons
            inside = _points_in_polygon(flat_pos[b], v_b, v_next)
            sign = torch.where(inside, torch.ones_like(min_dist), -torch.ones_like(min_dist))

            # Ray-cast verified inward edge normal (replaces broken centroid heuristic on non-convex shapes)
            edge_n = torch.stack([-edge[:, 1], edge[:, 0]], dim=-1)
            edge_n = edge_n / torch.sqrt((edge_n * edge_n).sum(dim=-1, keepdim=True) + 1e-12)
            mid = 0.5 * (v_b + v_next)
            probe_step = (0.01 * edge_len).clamp(min=1e-4, max=0.5)
            in_plus = _points_in_polygon(mid + probe_step * edge_n, v_b, v_next)
            in_minus = _points_in_polygon(mid - probe_step * edge_n, v_b, v_next)
            flip = (~in_plus) & in_minus
            edge_n = torch.where(flip.unsqueeze(-1), -edge_n, edge_n)
            chosen_n = edge_n[min_idx]

            # Outside points point directly back toward nearest boundary point when away from edge interior
            closest_min = closest[torch.arange(M, device=device), min_idx]
            to_boundary = closest_min - flat_pos[b]
            tb_norm = torch.sqrt((to_boundary * to_boundary).sum(dim=-1, keepdim=True) + 1e-12)
            outside_n = to_boundary / tb_norm
            n_b = torch.where((inside | (min_dist < 1e-4)).unsqueeze(-1), chosen_n, outside_n)

            d_list.append((min_dist * sign).unsqueeze(-1))
            n_list.append(n_b)

        signed_d = torch.stack(d_list, dim=0)
        n_wall = torch.stack(n_list, dim=0)

    elif geometry.geom_type == "sdf_mask":
        if geometry.sdf_grid is None:
            raise ValueError("Geometry2D(geom_type='sdf_mask') requires sdf_grid.")
        bounds = _resolve_grid_bounds(geometry, B, device, dtype)
        x_min, y_min, x_max, y_max = bounds[:, 0:1], bounds[:, 1:2], bounds[:, 2:3], bounds[:, 3:4]
        span_x = (x_max - x_min).clamp(min=1e-6)
        span_y = (y_max - y_min).clamp(min=1e-6)

        x = flat_pos[..., 0]
        y = flat_pos[..., 1]
        x_c = torch.minimum(torch.maximum(x, x_min), x_max)
        y_c = torch.minimum(torch.maximum(y, y_min), y_max)
        clamped_pos = torch.stack([x_c, y_c], dim=-1)

        oob = (x < x_min) | (x > x_max) | (y < y_min) | (y > y_max)
        dist_to_box = torch.sqrt((x - x_c) ** 2 + (y - y_c) ** 2 + 1e-12)

        sdf_c = _sample_grid_field(geometry.sdf_grid, clamped_pos, bounds)[..., 0]
        signed_d = torch.where(oob, sdf_c - dist_to_box, sdf_c).unsqueeze(-1)

        _, _, H_g, W_g = geometry.sdf_grid.shape
        hx = 0.5 * span_x / max(W_g - 1, 1)
        hy = 0.5 * span_y / max(H_g - 1, 1)
        sdf_xp = _sample_grid_field(geometry.sdf_grid, torch.stack([x_c + hx, y_c], dim=-1), bounds)[..., 0]
        sdf_xm = _sample_grid_field(geometry.sdf_grid, torch.stack([x_c - hx, y_c], dim=-1), bounds)[..., 0]
        sdf_yp = _sample_grid_field(geometry.sdf_grid, torch.stack([x_c, y_c + hy], dim=-1), bounds)[..., 0]
        sdf_ym = _sample_grid_field(geometry.sdf_grid, torch.stack([x_c, y_c - hy], dim=-1), bounds)[..., 0]

        gx = (sdf_xp - sdf_xm) / (2.0 * hx).clamp(min=1e-6)
        gy = (sdf_yp - sdf_ym) / (2.0 * hy).clamp(min=1e-6)
        g_norm = torch.sqrt(gx * gx + gy * gy + 1e-12)

        # Fallback toward domain center if local gradient vanishes at a ridge/plateau
        cx = 0.5 * (x_min + x_max)
        cy = 0.5 * (y_min + y_max)
        fcx = cx - x_c
        fcy = cy - y_c
        f_norm = torch.sqrt(fcx * fcx + fcy * fcy + 1e-12)
        low_grad = g_norm < 1e-6
        n_int_x = torch.where(low_grad, fcx / f_norm, gx / g_norm)
        n_int_y = torch.where(low_grad, fcy / f_norm, gy / g_norm)
        n_int = torch.stack([n_int_x, n_int_y], dim=-1)

        n_oob = (clamped_pos - flat_pos) / (dist_to_box.unsqueeze(-1) + 1e-8)
        n_wall = torch.where(oob.unsqueeze(-1), n_oob, n_int)

    else:
        raise ValueError(f"Unsupported Geometry2D.geom_type: {geometry.geom_type}")

    return signed_d.reshape(*lead_shape, 1), n_wall.reshape(*lead_shape, 2)


def query_flow_and_taxis(
    pos_um: torch.Tensor,
    geometry: Optional[Geometry2D],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Pure-PyTorch bilinear query of spatially varying background flow field u(x, y)
    and optional directed taxis guidance field g_taxis(x, y) on Geometry2D grids.

    Args:
        pos_um: FloatTensor[B, ..., 2] in um.
        geometry: Optional Geometry2D.

    Returns:
        flow_vec: FloatTensor[B, ..., 2] (zeros if flow_field_grid is None).
        taxis_vec: FloatTensor[B, ..., 2] (zeros if taxis_field_grid is None).
    """
    lead_shape = pos_um.shape[:-1]
    device = pos_um.device
    dtype = pos_um.dtype
    zeros_out = torch.zeros((*lead_shape, 2), device=device, dtype=dtype)

    if geometry is None or (geometry.flow_field_grid is None and geometry.taxis_field_grid is None):
        return zeros_out, zeros_out.clone()

    B = pos_um.shape[0]
    flat_pos = pos_um.reshape(B, -1, 2)
    bounds = _resolve_grid_bounds(geometry, B, device, dtype)

    if geometry.flow_field_grid is not None:
        flow_flat = _sample_grid_field(geometry.flow_field_grid, flat_pos, bounds)
        flow_out = flow_flat.reshape(*lead_shape, 2)
    else:
        flow_out = zeros_out

    if geometry.taxis_field_grid is not None:
        taxis_flat = _sample_grid_field(geometry.taxis_field_grid, flat_pos, bounds)
        taxis_out = taxis_flat.reshape(*lead_shape, 2)
    else:
        taxis_out = torch.zeros((*lead_shape, 2), device=device, dtype=dtype)

    return flow_out, taxis_out


def query_local_height_um(
    pos_um: torch.Tensor,
    geometry: Optional[Geometry2D] = None,
    phys_spec: Optional[PhysicalDesignSpec] = None,
    default_height_um: float = UNCONFINED_HEIGHT_UM,
) -> torch.Tensor:
    """
    Query local vertical channel depth H(x, y) [B, ..., 1] in micrometers.
    Priority: `phys_spec.height_grid_um` -> `geometry.height_grid_um` -> `phys_spec.height_um` -> `default_height_um`.
    """
    lead_shape = pos_um.shape[:-1]
    B = pos_um.shape[0]
    device = pos_um.device
    dtype = pos_um.dtype

    h_grid = None
    if phys_spec is not None and phys_spec.height_grid_um is not None:
        h_grid = phys_spec.height_grid_um
    elif geometry is not None and geometry.height_grid_um is not None:
        h_grid = geometry.height_grid_um

    if h_grid is not None and geometry is not None and (geometry.sdf_bounds_xy is not None or geometry.bounds_xy is not None):
        bounds = _resolve_grid_bounds(geometry, B, device, dtype)
        flat_pos = pos_um.reshape(B, -1, 2)
        h_sampled = _sample_grid_field(h_grid, flat_pos, bounds)  # [B, M, 1]
        return h_sampled.clamp(min=2.0).reshape(*lead_shape, 1)

    if phys_spec is not None and phys_spec.height_um is not None:
        h_s = phys_spec.height_um.to(device=device, dtype=dtype)
        if h_s.shape[0] == 1 and B > 1:
            h_s = h_s.expand(B)
        view_shape = (B,) + (1,) * (len(lead_shape) - 1) + (1,)
        return h_s.clamp(min=2.0).view(view_shape).expand(*lead_shape, 1)

    return torch.full((*lead_shape, 1), float(default_height_um), device=device, dtype=dtype)


def compute_2d_boundary_features(
    positions: torch.Tensor,
    geometry: Optional[Geometry2D],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Differentiable 2D boundary distance & inward unit wall normal query.

    Args:
        positions: FloatTensor[B, ..., 2] in um (supports [B, N, T, 2] and [B, N, 2]).
        geometry: Optional Geometry2D describing observable walls/chambers.

    Returns:
        boundary_dist: FloatTensor[B, ..., 1] non-negative distance to nearest wall in um.
        wall_normal: FloatTensor[B, ..., 2] unit inward normal pointing from nearest wall into interior.
    """
    lead_shape = positions.shape[:-1]
    device = positions.device
    dtype = positions.dtype

    if geometry is None or geometry.geom_type == "none":
        return (
            torch.zeros((*lead_shape, 1), device=device, dtype=dtype),
            torch.zeros((*lead_shape, 2), device=device, dtype=dtype),
        )

    signed_d, n_wall = query_sdf_and_normal(positions, geometry)
    return signed_d.clamp(min=0.0), n_wall
