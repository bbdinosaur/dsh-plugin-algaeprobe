"""Unified AlgaeProbeWM combining Module 1 (Perception), Module 2 (Probe), and Module 3 (World Model)."""

from __future__ import annotations

import inspect
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from algae_probe.contracts import (
    Geometry2D,
    PerceptionOutput,
    PhysicalDesignSpec,
    ProbeOutput,
    RolloutOutput,
    SpatialFieldProbeOutput,
    TopDownObservationBatch,
)
from algae_probe.data.kinematics import compute_kinematic_features
from algae_probe.models.perception import MotionModalityPerception
from algae_probe.models.probe import InContextDualAxisProbe
from algae_probe.models.world_model import ConditionalWorldModel


class AlgaeProbeWM(nn.Module):
    """
    Unified `AlgaeProbe-WM` (V2) architecture.

    Enforces:
      1) Strict `obs.validate()` input & zero-leakage validation.
      2) Strict temporal causality: context slicing `[:obs_steps]` BEFORE Module 1 & Module 2.
      3) Default Blind-Geometry Probing: `obs.blind_copy()` for Module 1 & Module 2
         (`geometry=None, boundary_dist=None, wall_normal=None`), restricting `Geometry2D`
         strictly to Module 3 forward rollout & dreaming.
      4) Strict Module 2 -> Module 3 gradient isolation (`stop_gradient` / `detach()`), preventing
         stochastic trajectory rollout gradients from interfering with blind environment probing.
      5) Purely learned Consensus Set Attention (`use_ebreak_prior=False` by default) and
         geometry-preserving anisotropic cargo calibration `(beta_v, beta_omega)`.
    """

    def __init__(
        self,
        d_mot: int = 128,
        d_trait: int = 64,
        d_env: int = 128,
        d_hid: int = 128,
        obs_steps: int = 100,
        horizon_steps: int = 40,
        n_heads: int = 4,
        n_set_layers: int = 2,
        window_radius: int = 8,
        dropout: float = 0.1,
        known_wall_probing: bool = False,
        single_scale_perception: bool = False,
        hard_threshold_modes: bool = False,
        use_set_attention: bool = True,
        use_disentanglement: bool = True,
        use_wm_conditioning: bool = True,
        grid_size: int = 32,
        dt: float = 0.05,
        use_ebreak_prior: bool = False,
        learned_rel_scale: float = 6.0,
        p_dream_prior: float = 0.50,
        num_train_samples: int = 4,
    ) -> None:
        super().__init__()
        self.d_mot = d_mot
        self.d_trait = d_trait
        self.d_env = d_env
        self.d_hid = d_hid
        self.obs_steps = obs_steps
        self.horizon_steps = horizon_steps
        self.n_heads = n_heads
        self.n_set_layers = n_set_layers
        self.window_radius = window_radius
        self.dropout = dropout
        self.known_wall_probing = known_wall_probing
        self.single_scale_perception = single_scale_perception
        self.hard_threshold_modes = hard_threshold_modes
        self.use_set_attention = use_set_attention
        self.use_disentanglement = use_disentanglement
        self.use_wm_conditioning = use_wm_conditioning
        self.grid_size = grid_size
        self.dt = dt
        self.use_ebreak_prior = use_ebreak_prior
        self.learned_rel_scale = learned_rel_scale
        self.p_dream_prior = p_dream_prior
        self.num_train_samples = num_train_samples

        self.perception = MotionModalityPerception(
            d_in=16,
            d_mot=d_mot,
            num_modes=4,
            window_radius=window_radius,
            num_heads=n_heads,
            dropout=dropout,
            single_scale=single_scale_perception,
            hard_threshold=hard_threshold_modes,
        )
        self.probe = InContextDualAxisProbe(
            d_mot=d_mot,
            d_trait=d_trait,
            d_env=d_env,
            n_heads=n_heads,
            n_set_layers=n_set_layers,
            dropout=dropout,
            use_set_attention=use_set_attention,
            use_disentanglement=use_disentanglement,
            use_ebreak_prior=use_ebreak_prior,
            learned_rel_scale=learned_rel_scale,
        )
        wm_kwargs: Dict[str, Any] = {
            "d_mot": d_mot,
            "d_env": d_env,
            "d_trait": d_trait,
            "d_hid": d_hid,
            "use_conditioning": use_wm_conditioning,
            "grid_size": grid_size,
            "dropout": dropout,
        }
        wm_init_params = inspect.signature(ConditionalWorldModel.__init__).parameters
        if "p_dream_prior" in wm_init_params:
            wm_kwargs["p_dream_prior"] = p_dream_prior
        if "num_train_samples" in wm_init_params:
            wm_kwargs["num_train_samples"] = num_train_samples
        self.world_model = ConditionalWorldModel(**wm_kwargs)

    def config_dict(self) -> Dict[str, Any]:
        """Serializable constructor configuration for deterministic checkpoint restoration."""
        return {
            "d_mot": self.d_mot,
            "d_trait": self.d_trait,
            "d_env": self.d_env,
            "d_hid": self.d_hid,
            "obs_steps": self.obs_steps,
            "horizon_steps": self.horizon_steps,
            "n_heads": self.n_heads,
            "n_set_layers": self.n_set_layers,
            "window_radius": self.window_radius,
            "dropout": self.dropout,
            "known_wall_probing": self.known_wall_probing,
            "single_scale_perception": self.single_scale_perception,
            "hard_threshold_modes": self.hard_threshold_modes,
            "use_set_attention": self.use_set_attention,
            "use_disentanglement": self.use_disentanglement,
            "use_wm_conditioning": self.use_wm_conditioning,
            "grid_size": self.grid_size,
            "dt": self.dt,
            "use_ebreak_prior": self.use_ebreak_prior,
            "learned_rel_scale": self.learned_rel_scale,
            "p_dream_prior": self.p_dream_prior,
            "num_train_samples": self.num_train_samples,
        }

    def probe_context(
        self,
        obs: TopDownObservationBatch,
        obs_steps: Optional[int] = None,
        beta_v: Optional[torch.Tensor] = None,
        beta_omega: Optional[torch.Tensor] = None,
        known_geometry: Optional[bool] = None,
        ref_z_batch: Optional[torch.Tensor] = None,
    ) -> Tuple[PerceptionOutput, ProbeOutput, torch.Tensor, TopDownObservationBatch]:
        """
        Execute strictly causal, blind-geometry (by default) or Geometry-Given (`known_geometry=True`)
        Module 1 + Module 2 on `[:obs_steps]`, optionally anchored to a same-batch room-temperature
        control `ref_z_batch` (Item 3).
        """
        obs.validate()
        t_ctx = min(obs.positions.shape[2], self.obs_steps if obs_steps is None else obs_steps)
        obs_ctx = obs.slice_time(0, t_ctx)

        use_known_geom = self.known_wall_probing if known_geometry is None else bool(known_geometry)
        obs_blind_kin = obs_ctx.blind_copy()
        obs_probe = obs_ctx if use_known_geom else obs_blind_kin
        x_kin_ctx = compute_kinematic_features(
            obs_blind_kin, canonical_dt=self.dt, beta_v=beta_v, beta_omega=beta_omega
        )
        effective_mask = obs_blind_kin.mask & obs_blind_kin.traj_mask.unsqueeze(-1)

        perception_out = self.perception(x_kin_ctx, effective_mask)
        probe_out = self.probe(
            perception_out,
            obs_probe.mask,
            obs_probe.traj_mask,
            x_kin=x_kin_ctx,
            obs_blind=obs_probe,
            beta_v=beta_v,
            beta_omega=beta_omega,
            ref_z_batch=ref_z_batch,
        )
        return perception_out, probe_out, x_kin_ctx, obs_ctx

    def forward_spatial_field(
        self,
        obs: TopDownObservationBatch,
        grid_shape: Tuple[int, int] = (4, 4),
        grid_bounds_xy: Optional[torch.Tensor] = None,
        branch_masks: Optional[Dict[str, torch.Tensor]] = None,
        min_frames_per_patch: int = 10,
        kernel_sigma_um: Optional[float] = None,
        subsegment_steps: int = 25,
        obs_steps: Optional[int] = None,
    ) -> SpatialFieldProbeOutput:
        """
        Infer spatially heterogeneous microenvironment field z_env(x, y) over a (G_y, G_x) grid
        strictly from blind-geometry `[:obs_steps]` sub-segments.
        """
        obs.validate()
        t_ctx = min(obs.positions.shape[2], self.obs_steps if obs_steps is None else obs_steps)
        obs_ctx = obs.slice_time(0, t_ctx)
        obs_probe = obs_ctx if self.known_wall_probing else obs_ctx.blind_copy()
        return self.probe.forward_spatial_field(
            perception=self.perception,
            obs_blind=obs_probe,
            grid_shape=grid_shape,
            grid_bounds_xy=grid_bounds_xy,
            branch_masks=branch_masks,
            min_frames_per_patch=min_frames_per_patch,
            kernel_sigma_um=kernel_sigma_um,
            subsegment_steps=subsegment_steps,
            dt=self.dt,
        )

    @torch.no_grad()
    def infer_with_reference(
        self,
        obs_query: TopDownObservationBatch,
        obs_ref: TopDownObservationBatch,
        ref_baseline_obs: Optional[TopDownObservationBatch] = None,
        ref_expected_speed_um_s: Optional[float] = None,
        obs_steps: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Geometry-preserving anisotropic reference-anchored cargo/batch calibration:
        decouples translational (`beta_v`) and rotational (`beta_omega`) cargo mobility in
        kinematic rate space without rescaling spatial `(x, y)` coordinates or chamber walls,
        while preserving raw individual phenotypes `z_trait`.
        """
        obs_query.validate()
        obs_ref.validate()
        t_q = min(obs_query.positions.shape[2], self.obs_steps if obs_steps is None else obs_steps)
        t_r = min(obs_ref.positions.shape[2], self.obs_steps if obs_steps is None else obs_steps)
        obs_q_ctx = obs_query.slice_time(0, t_q)
        obs_r_ctx = obs_ref.slice_time(0, t_r)
        ref_base_ctx = (
            ref_baseline_obs.slice_time(0, min(ref_baseline_obs.positions.shape[2], t_r))
            if ref_baseline_obs is not None
            else None
        )

        obs_q_untouched, anchor_info = self.probe.apply_reference_anchor(
            obs_query=obs_q_ctx,
            obs_ref=obs_r_ctx,
            ref_baseline_obs=ref_base_ctx,
            ref_expected_speed_um_s=ref_expected_speed_um_s,
        )
        perc_raw, probe_raw, _, _ = self.probe_context(obs_q_ctx, obs_steps=t_q)
        _, probe_ref_ctrl, _, _ = self.probe_context(obs_r_ctx, obs_steps=t_r)
        ref_zb_mean = (
            probe_ref_ctrl.z_batch.mean(dim=0, keepdim=True)
            if probe_ref_ctrl.z_batch is not None
            else None
        )
        perc_anc, probe_anc, _, _ = self.probe_context(
            obs_q_untouched,
            obs_steps=t_q,
            beta_v=anchor_info["beta_v"],
            beta_omega=anchor_info["beta_omega"],
            ref_z_batch=ref_zb_mean,
        )

        merged_probe = ProbeOutput(
            z_trait=probe_raw.z_trait,
            u_env_local=probe_anc.u_env_local,
            z_env=probe_anc.z_env,
            env_logvar=probe_anc.env_logvar,
            cont_mean=probe_anc.cont_mean,
            cont_std=probe_anc.cont_std,
            disc_logits=probe_anc.disc_logits,
            probe_confidence=probe_anc.probe_confidence,
            identifiability_index=probe_anc.identifiability_index,
            applicability_mask=probe_anc.applicability_mask,
            raw_cont_mean=probe_anc.raw_cont_mean,
            raw_cont_std=probe_anc.raw_cont_std,
            rel_logits=probe_anc.rel_logits,
            spatial_field=probe_anc.spatial_field,
            z_batch=probe_raw.z_batch,
            conformal_halfwidth_90=probe_anc.conformal_halfwidth_90,
            observability_mask=probe_anc.observability_mask,
            vigor_shift_index=probe_anc.vigor_shift_index,
            has_batch_reference=True,
        )
        return {
            "perception": perc_raw,
            "perception_anchored": perc_anc,
            "probe": merged_probe,
            "probe_unanchored": probe_raw,
            "anchor_info": anchor_info,
        }

    @torch.no_grad()
    def compute_future_mode_targets(
        self,
        obs: TopDownObservationBatch,
        obs_steps: Optional[int] = None,
        horizon_steps: Optional[int] = None,
    ) -> Optional[torch.Tensor]:
        """
        Training-only helper: extract detached Module 1 soft mode probabilities on future frames
        `[obs_steps : obs_steps + horizon_steps]` for `L_wm` supervision without affecting `forward()`.
        """
        t_ctx = min(obs.positions.shape[2], self.obs_steps if obs_steps is None else obs_steps)
        H = self.horizon_steps if horizon_steps is None else horizon_steps
        if obs.positions.shape[2] <= t_ctx:
            return None
        obs_blind = obs.blind_copy()
        x_kin_full = compute_kinematic_features(obs_blind, canonical_dt=self.dt)
        eff_mask = obs_blind.mask & obs_blind.traj_mask.unsqueeze(-1)
        perc_full = self.perception(x_kin_full, eff_mask)
        return perc_full.mode_probs[:, :, t_ctx : t_ctx + H, :].detach()

    def forward(
        self,
        obs: TopDownObservationBatch,
        obs_steps: Optional[int] = None,
        horizon_steps: Optional[int] = None,
        taxis_field: Optional[torch.Tensor] = None,
        phys_spec: Optional[PhysicalDesignSpec] = None,
        partner_z_batch: Optional[torch.Tensor] = None,
        known_geometry: Optional[bool] = None,
        ref_z_batch: Optional[torch.Tensor] = None,
        cached_perception: Optional[Tuple[PerceptionOutput, torch.Tensor, TopDownObservationBatch, torch.Tensor, Dict[str, torch.Tensor]]] = None,
    ) -> Dict[str, Any]:
        """
        End-to-end forward pass:
          Module 1 & 2 strictly on `[:obs_steps]` (Blind-Geometry by default, or Geometry-Given when `known_geometry=True`),
          Module 3 conditioned on detached `(z_env, z_trait, obs.geometry, phys_spec)` rolling out `H` steps.
        """
        if cached_perception is not None:
            perception_out, x_kin_ctx, obs_ctx, perc_loss, perc_loss_dict = cached_perception
            use_known_geom = self.known_wall_probing if known_geometry is None else bool(known_geometry)
            obs_probe = obs_ctx if use_known_geom else obs_ctx.blind_copy()
            probe_out = self.probe(
                perception_out,
                obs_probe.mask,
                obs_probe.traj_mask,
                x_kin=x_kin_ctx,
                obs_blind=obs_probe,
                ref_z_batch=ref_z_batch,
            )
        else:
            perception_out, probe_out, x_kin_ctx, obs_ctx = self.probe_context(
                obs, obs_steps=obs_steps, known_geometry=known_geometry, ref_z_batch=ref_z_batch
            )
            effective_mask = obs_ctx.mask & obs_ctx.traj_mask.unsqueeze(-1)
            perc_loss, perc_loss_dict = self.perception.compute_switching_loss(
                perception_out, x_kin_ctx, effective_mask
            )
        H = self.horizon_steps if horizon_steps is None else horizon_steps

        # Strict stop-gradient isolation: Module 3 generative rollout never interferes with Module 1/2 probing
        z_env_wm = probe_out.z_env.detach()
        z_trait_wm = probe_out.z_trait.detach()
        perc_wm = PerceptionOutput(
            z_mot=perception_out.z_mot.detach(),
            mode_logits=perception_out.mode_logits.detach(),
            mode_probs=perception_out.mode_probs.detach(),
            kin_pred=perception_out.kin_pred,
        )

        wm_fwd_params = inspect.signature(self.world_model.forward).parameters
        wm_fwd_kwargs: Dict[str, Any] = {
            "positions_ctx": obs_ctx.positions,
            "mask_ctx": obs_ctx.mask,
            "traj_mask": obs_ctx.traj_mask,
            "z_env": z_env_wm,
            "z_trait": z_trait_wm,
            "perception_ctx": perc_wm,
            "geometry": obs.geometry,
            "horizon_steps": H,
            "dt": self.dt,
        }
        if taxis_field is not None and "taxis_field" in wm_fwd_params:
            wm_fwd_kwargs["taxis_field"] = taxis_field
        if phys_spec is not None and "phys_spec" in wm_fwd_params:
            wm_fwd_kwargs["phys_spec"] = phys_spec
        if partner_z_batch is not None and "partner_z_batch" in wm_fwd_params:
            wm_fwd_kwargs["partner_z_batch"] = partner_z_batch
        rollout_out = self.world_model(**wm_fwd_kwargs)

        return {
            "perception": perception_out,
            "probe": probe_out,
            "rollout": rollout_out,
            "x_kin_ctx": x_kin_ctx,
            "obs_steps": obs_ctx.positions.shape[2],
            "wm_aux_loss": self.world_model.last_aux_loss,
            "perception_loss": perc_loss,
            "perception_loss_dict": perc_loss_dict,
            "single_trait_aux_loss": self.probe.last_single_trait_aux_loss,
            "probe_head_means": self.probe.last_head_means,
            "probe_head_stds": self.probe.last_head_stds,
        }

    def dream_from_design(
        self,
        target_geometry: Optional[Geometry2D],
        phys_spec: Optional[PhysicalDesignSpec] = None,
        source_obs: Optional[TopDownObservationBatch] = None,
        source_phys_spec: Optional[PhysicalDesignSpec] = None,
        horizon_steps: int = 40,
        num_virtual_algae: int = 64,
        obs_steps: Optional[int] = None,
        seed: Optional[int] = 42,
        taxis_field: Optional[torch.Tensor] = None,
        inlet_spawn: bool = False,
        carrier_flow_speed_um_s: Optional[float] = None,
        cargo_speed_scale: float = 1.0,
        cargo_turn_scale: float = 1.0,
        cargo_chiral_bias_rad_s: float = 0.0,
    ) -> RolloutOutput:
        """
        Zero-Target-Video CAD Design-to-Sim Pre-Screening:
        Predicts ensemble spatial density, passage rate, and trapping rate in a candidate CAD
        `target_geometry` + `phys_spec` (`H(x,y), gamma_dot, T_env`), optionally calibrated from
        a baseline culture recording `source_obs` without requiring ANY video of the target chip.
        """
        if source_obs is not None:
            _, probe_src, _, obs_ctx = self.probe_context(source_obs, obs_steps=obs_steps)
            z_batch_src, v_benign, ts_benign, om_src = self.world_model.extract_source_benign_priors(
                positions_ctx=obs_ctx.positions,
                mask_ctx=obs_ctx.mask,
                z_trait=probe_src.z_trait,
                traj_mask=obs_ctx.traj_mask,
                dt=self.dt,
                geometry=source_obs.geometry,
                phys_spec=source_phys_spec,
                z_env=(probe_src.z_env if source_phys_spec is None else None),
            )
            return self.world_model.dream_from_design(
                geometry=target_geometry,
                phys_spec=phys_spec,
                z_batch=z_batch_src,
                z_trait_samples=probe_src.z_trait,
                source_benign_priors=(v_benign, ts_benign, om_src),
                horizon_steps=horizon_steps,
                num_virtual_algae=num_virtual_algae,
                dt=self.dt,
                traj_mask=obs_ctx.traj_mask,
                seed=seed,
                taxis_field=taxis_field,
                inlet_spawn=inlet_spawn,
                carrier_flow_speed_um_s=carrier_flow_speed_um_s,
                cargo_speed_scale=cargo_speed_scale,
                cargo_turn_scale=cargo_turn_scale,
                cargo_chiral_bias_rad_s=cargo_chiral_bias_rad_s,
            )

        return self.world_model.dream_from_design(
            geometry=target_geometry,
            phys_spec=phys_spec,
            horizon_steps=horizon_steps,
            num_virtual_algae=num_virtual_algae,
            dt=self.dt,
            seed=seed,
            taxis_field=taxis_field,
            inlet_spawn=inlet_spawn,
            carrier_flow_speed_um_s=carrier_flow_speed_um_s,
            cargo_speed_scale=cargo_speed_scale,
            cargo_turn_scale=cargo_turn_scale,
            cargo_chiral_bias_rad_s=cargo_chiral_bias_rad_s,
        )

    def dream_in_geometry(
        self,
        obs: TopDownObservationBatch,
        target_geometry: Optional[Geometry2D],
        horizon_steps: int = 40,
        num_virtual_algae: int = 64,
        obs_steps: Optional[int] = None,
        taxis_field: Optional[torch.Tensor] = None,
        use_context_priors: bool = False,
    ) -> RolloutOutput:
        """Probe context blind-to-geometry, then dream virtual algae ensemble in `target_geometry`."""
        _, probe_out, _, obs_ctx = self.probe_context(obs, obs_steps=obs_steps)
        dream_kwargs: Dict[str, Any] = {
            "z_env": probe_out.z_env,
            "z_trait_samples": probe_out.z_trait,
            "geometry": target_geometry,
            "horizon_steps": horizon_steps,
            "num_virtual_algae": num_virtual_algae,
            "dt": self.dt,
            "traj_mask": obs_ctx.traj_mask,
            "positions_ctx": obs_ctx.positions,
            "mask_ctx": obs_ctx.mask,
        }
        dream_params = inspect.signature(self.world_model.dream_ensemble).parameters
        if taxis_field is not None and "taxis_field" in dream_params:
            dream_kwargs["taxis_field"] = taxis_field
        if "use_context_priors" in dream_params:
            dream_kwargs["use_context_priors"] = use_context_priors
        return self.world_model.dream_ensemble(**dream_kwargs)
