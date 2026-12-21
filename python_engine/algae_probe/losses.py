"""Homoscedastic-uncertainty-weighted multi-module training losses for AlgaeProbe-WM."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from algae_probe.contracts import (
    CONTINUOUS_TARGET_NAMES,
    DISCRETE_TASKS,
    EnvironmentTargets,
    PerceptionOutput,
    ProbeOutput,
    RolloutOutput,
    TopDownObservationBatch,
)
from algae_probe.models.world_model import (
    compute_soft_spatial_density,
    infer_spatial_grid_bounds,
)


class _GradientReversalFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.alpha * grad_output, None


class GradientReversalLayer(nn.Module):
    """Gradient Reversal Layer (GRL) for domain/environment-invariant phenotype learning."""

    def __init__(self, alpha: float = 1.0) -> None:
        super().__init__()
        self.alpha = alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _GradientReversalFunction.apply(x, self.alpha)


def compute_outlier_robustness_loss(
    probe_out_corr: ProbeOutput,
    z_env_clean: torch.Tensor,
    is_outlier: torch.Tensor,
    traj_mask: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Self-supervised outlier reliability & environmental invariance loss:
      1) BCE on raw `rel_logits` pushing inliers -> 1 and soft/hard outliers -> 0.
      2) Margin ranking against each FOV's inlier mean reliability logit.
      3) Cosine + SmoothL1 invariance consistency between `z_env_clean.detach()` and `z_env_corr`.
    """
    device = z_env_clean.device
    z_corr = probe_out_corr.z_env
    z_ref = z_env_clean.detach()

    cos_inv = (1.0 - F.cosine_similarity(z_corr, z_ref, dim=-1)).mean()
    l1_inv = F.smooth_l1_loss(z_corr, z_ref)
    loss_inv = cos_inv + l1_inv

    rel_logits = probe_out_corr.rel_logits
    valid_traj = traj_mask.to(device=device, dtype=torch.bool)
    out_mask = is_outlier.to(device=device, dtype=torch.bool)

    if rel_logits is None or not valid_traj.any():
        zero = 0.0 * z_corr.sum()
        return loss_inv + zero, {
            "rob_bce": zero.detach(),
            "rob_margin": zero.detach(),
            "rob_inv": loss_inv.detach(),
        }

    y_inlier = (~out_mask).to(rel_logits.dtype)
    loss_bce = F.binary_cross_entropy_with_logits(rel_logits[valid_traj], y_inlier[valid_traj])

    margin_terms = []
    B = rel_logits.shape[0]
    for b in range(B):
        in_b = valid_traj[b] & (~out_mask[b])
        out_b = valid_traj[b] & out_mask[b]
        if in_b.any() and out_b.any():
            inlier_mean_b = rel_logits[b][in_b].mean()
            margin_b = F.relu(2.0 - (inlier_mean_b - rel_logits[b][out_b])).mean()
            margin_terms.append(margin_b)
    if margin_terms:
        loss_margin = torch.stack(margin_terms).mean()
    else:
        loss_margin = 0.0 * rel_logits.sum()

    loss_rob = 0.5 * loss_bce + 0.5 * loss_margin + 1.0 * loss_inv
    return loss_rob, {
        "rob_bce": loss_bce.detach(),
        "rob_margin": loss_margin.detach(),
        "rob_inv": loss_inv.detach(),
    }


class AlgaeProbeLoss(nn.Module):
    """
    De-heuristized, uncertainty-weighted multi-module objective (V2):
      - Zero hand-coded prototype speed/angle thresholds (uses variational switching MoE objective).
      - Zero InfoNCE L2-normalization pressure on `u_env_local`, eliminating radial amplitude distortion.
      - Gradient-isolated architecture: `L_dis` updates only the phenotype branch, `L_wm` updates only
        Module 3, and learnable homoscedastic task log-variances (`task_log_vars`, Kendall et al. 2018)
        automatically calibrate multi-module loss scales without 20 hand-tuned weights.
    """

    def __init__(
        self,
        d_trait: int = 64,
        cont_dim: int = len(CONTINUOUS_TARGET_NAMES),
        disc_tasks: Optional[Dict[str, Tuple[str, ...]]] = None,
        lambda_perc: float = 1.0,
        lambda_env: float = 2.0,
        lambda_dis: float = 0.5,
        lambda_wm: float = 0.75,
        grl_alpha: float = 2.5,
        infonce_temp: float = 0.1,
        grid_size: int = 32,
        use_uncertainty_weighting: bool = True,
    ) -> None:
        super().__init__()
        self.d_trait = d_trait
        self.cont_dim = cont_dim
        self.disc_tasks = dict(disc_tasks) if disc_tasks is not None else dict(DISCRETE_TASKS)
        self.lambda_perc = lambda_perc
        self.lambda_env = lambda_env
        self.lambda_dis = lambda_dis
        self.lambda_wm = lambda_wm
        self.infonce_temp = infonce_temp
        self.grid_size = grid_size
        self.use_uncertainty_weighting = bool(use_uncertainty_weighting)

        # Learnable homoscedastic log-variances s_j for [L_perc, L_env, L_wm]
        self.task_log_vars = nn.Parameter(torch.zeros(3, dtype=torch.float32))

        # Nonlinear 2-layer MLP GRL adversary on [z_trait, z_trait^2, pairwise cross-products]
        self._has_cross_poly = d_trait >= 32
        grl_in_dim = d_trait * 2 + (16 if self._has_cross_poly else 0)
        self.grl = GradientReversalLayer(alpha=grl_alpha)
        self.grl_cont_head = nn.Sequential(
            nn.Linear(grl_in_dim, d_trait * 2),
            nn.LayerNorm(grl_in_dim if False else d_trait * 2),
            nn.GELU(),
            nn.Linear(d_trait * 2, d_trait),
            nn.GELU(),
            nn.Linear(d_trait, cont_dim),
        )
        self.grl_disc_heads = nn.ModuleDict(
            {
                task_name: nn.Sequential(
                    nn.Linear(grl_in_dim, d_trait * 2),
                    nn.LayerNorm(d_trait * 2),
                    nn.GELU(),
                    nn.Linear(d_trait * 2, d_trait),
                    nn.GELU(),
                    nn.Linear(d_trait, len(classes)),
                )
                for task_name, classes in self.disc_tasks.items()
            }
        )

        # Standardized dimensionless individual switching-phenotype head (vigor, chirality, switching hazard)
        self.trait_resid_head = nn.Sequential(
            nn.Linear(d_trait, d_trait),
            nn.LayerNorm(d_trait),
            nn.GELU(),
            nn.Linear(d_trait, 3),
        )

    def compute_perception_loss(
        self,
        perception_out: PerceptionOutput,
        x_kin_ctx: torch.Tensor,
        mask_ctx: torch.Tensor,
        traj_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Threshold-free fallback self-supervised switching loss (used when `outputs` does not
        already supply `perception_loss` from `MotionModalityPerception.compute_switching_loss`):
        next-step kinematic prediction + marginal state-balance entropy + temporal TV persistence.
        """
        device = x_kin_ctx.device
        dtype = x_kin_ctx.dtype
        valid_frame = mask_ctx & traj_mask.unsqueeze(-1)
        T_ctx = x_kin_ctx.shape[2]

        if T_ctx > 1 and perception_out.kin_pred is not None:
            valid_pair = valid_frame[:, :, :-1] & valid_frame[:, :, 1:]
            if valid_pair.any():
                pred_next = perception_out.kin_pred[:, :, : T_ctx - 1, :]
                tgt_next = x_kin_ctx[:, :, 1:, :].detach()
                huber = F.smooth_l1_loss(pred_next, tgt_next, reduction="none").mean(dim=-1)
                loss_kin = huber[valid_pair].mean()
            else:
                loss_kin = 0.0 * perception_out.kin_pred.sum()
        else:
            loss_kin = torch.zeros((), device=device, dtype=dtype)

        if valid_frame.any():
            p_valid = perception_out.mode_probs[valid_frame]
            p_bar = p_valid.mean(dim=0).clamp(min=1e-6)
            num_m = float(perception_out.mode_probs.shape[-1])
            loss_proto = (p_bar * (torch.log(p_bar) + math.log(num_m))).sum() * 0.15
        else:
            loss_proto = 0.0 * perception_out.mode_probs.sum()

        if T_ctx > 1:
            valid_pair = valid_frame[:, :, :-1] & valid_frame[:, :, 1:]
            if valid_pair.any():
                diff_l1 = (perception_out.mode_probs[:, :, 1:, :] - perception_out.mode_probs[:, :, :-1, :]).abs().sum(dim=-1)
                loss_smooth = diff_l1[valid_pair].mean() * 0.12
            else:
                loss_smooth = 0.0 * perception_out.mode_probs.sum()
        else:
            loss_smooth = torch.zeros((), device=device, dtype=dtype)

        loss_perc = loss_kin + loss_proto + loss_smooth
        return loss_perc, {
            "perc_kin": loss_kin.detach(),
            "perc_proto": loss_proto.detach(),
            "perc_smooth": loss_smooth.detach(),
        }

    def compute_env_loss(
        self,
        probe_out: ProbeOutput,
        targets: EnvironmentTargets,
        head_means: Optional[torch.Tensor] = None,
        head_stds: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """L_env: Multi-head heteroscedastic Gaussian NLL + Smooth-L1 + physical clearance lower-bound + discrete CE."""
        device = probe_out.cont_mean.device
        dtype = probe_out.cont_mean.dtype

        cont_mask = targets.cont_mask.to(device=device, dtype=torch.bool)
        use_ens_heads = (
            head_means is not None
            and head_stds is not None
            and head_means.ndim == 3
            and head_means.shape[1:] == probe_out.cont_mean.shape
        )
        if cont_mask.any():
            tgt = targets.cont_targets.to(device=device, dtype=dtype)
            safe_tgt = torch.where(cont_mask, tgt, probe_out.cont_mean.detach())
            per_target_losses = []
            per_target_l1 = []
            for k in range(cont_mask.shape[1]):
                mk = cont_mask[:, k]
                if mk.any():
                    if use_ens_heads and head_means is not None and head_stds is not None:
                        hm_k = head_means[:, mk, k]  # [M_head, N_mk]
                        hs_k = head_stds[:, mk, k].clamp(min=0.08)
                        yt_k = safe_tgt[mk, k].unsqueeze(0).expand_as(hm_k)
                        nll_m = 0.5 * (2.0 * torch.log(hs_k) + ((yt_k - hm_k) / hs_k) ** 2)
                        l1_m = F.smooth_l1_loss(hm_k, yt_k, reduction="none")
                        lk = (0.45 * nll_m + 1.55 * l1_m).mean()
                        l1_k = F.smooth_l1_loss(probe_out.cont_mean[mk, k], safe_tgt[mk, k])
                    else:
                        std_k = probe_out.cont_std[mk, k].clamp(min=0.08)
                        nll_k = 0.5 * (2.0 * torch.log(std_k) + ((safe_tgt[mk, k] - probe_out.cont_mean[mk, k]) / std_k) ** 2)
                        l1_k = F.smooth_l1_loss(probe_out.cont_mean[mk, k], safe_tgt[mk, k])
                        lk = 0.45 * nll_k.mean() + 1.55 * l1_k
                    per_target_losses.append(lk)
                    per_target_l1.append(l1_k)
            loss_cont = torch.stack(per_target_losses).mean()
            loss_point_l1 = torch.stack(per_target_l1).mean()
        else:
            loss_cont = 0.0 * (probe_out.cont_mean.sum() + probe_out.cont_std.sum())
            loss_point_l1 = loss_cont.detach()

        # One-sided physical unconfined-clearance hinge on deep/open recordings (~cont_mask[:, 0], all H_true >= 30 um):
        # prevents false thin-gap steric-squeeze predictions (z_H < +0.90, i.e. H_hat < 29 um) on thermal/open-channel data
        # without requiring any dataset-missingness gate at test time.
        if cont_mask.shape[1] >= 1 and (~cont_mask[:, 0]).any():
            unconf_m = ~cont_mask[:, 0]
            if use_ens_heads and head_means is not None:
                loss_clear_hinge = 0.35 * (F.relu(0.95 - head_means[:, unconf_m, 0]) ** 2).mean()
            else:
                loss_clear_hinge = 0.35 * (F.relu(0.95 - probe_out.cont_mean[unconf_m, 0]) ** 2).mean()
            loss_cont = loss_cont + loss_clear_hinge

        disc_losses = []
        for task_name, logits in probe_out.disc_logits.items():
            if task_name not in targets.disc_targets:
                continue
            y = targets.disc_targets[task_name].to(device=device, dtype=torch.long)
            valid = y >= 0
            if valid.any():
                disc_losses.append(F.cross_entropy(logits[valid], y[valid], label_smoothing=0.03))

        if disc_losses:
            loss_disc = torch.stack(disc_losses).mean()
        else:
            loss_disc = 0.0 * sum(v.sum() for v in probe_out.disc_logits.values())

        loss_env = loss_cont + 0.85 * loss_disc
        return loss_env, {
            "env_cont_nll": loss_cont.detach(),
            "env_point_l1": loss_point_l1.detach(),
            "env_disc_ce": loss_disc.detach(),
        }

    def compute_disentanglement_loss(
        self,
        probe_out: ProbeOutput,
        targets: EnvironmentTargets,
        x_kin_ctx: torch.Tensor,
        mask_ctx: torch.Tensor,
        traj_mask: torch.Tensor,
        perception_out: Optional[PerceptionOutput] = None,
        single_trait_aux_loss: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Zero-conflict non-tautological disentanglement loss L_dis strictly on `z_trait`:
          1) Cross-covariance orthogonality between single-cell `[z_trait, z_trait^2, zt_cross]` and `z_env.detach()`
          2) Nonlinear 2-layer MLP GRL adversarial heads on `[z_trait, z_trait^2, zt_cross]`
          3) Within-FOV standardized individual phenotype supervision (vigor, chirality, switching hazard)
             + N=1 environment-conditioned baseline normalizer consistency (`single_trait_aux_loss`).
        Never applies L2-normalizing InfoNCE pressure on `u_env_local`, keeping `z_env` radial geometry intact!
        """
        B, N, _ = probe_out.z_trait.shape
        D_env = probe_out.u_env_local.shape[-1]
        device = probe_out.z_trait.device
        dtype = probe_out.z_trait.dtype
        zero = torch.zeros((), device=device, dtype=dtype)

        if self.lambda_dis <= 0.0:
            return zero, {
                "dis_infonce": zero,
                "dis_ortho": zero,
                "dis_grl": zero,
                "dis_resid": zero,
            }

        valid_traj = traj_mask.to(device=device, dtype=torch.bool)
        if not valid_traj.any():
            z0 = 0.0 * probe_out.z_trait.sum()
            return z0, {
                "dis_infonce": z0.detach(),
                "dis_ortho": z0.detach(),
                "dis_grl": z0.detach(),
                "dis_resid": z0.detach(),
            }

        M_tot = int(valid_traj.sum().item())
        z_env_det = probe_out.z_env.detach()
        z_env_exp = z_env_det.unsqueeze(1).expand(B, N, D_env)
        if self._has_cross_poly:
            zt_cross = probe_out.z_trait[:, :, :16] * probe_out.z_trait[:, :, 16:32]
            zt_poly = torch.cat([probe_out.z_trait, probe_out.z_trait ** 2, zt_cross], dim=-1)
        else:
            zt_poly = torch.cat([probe_out.z_trait, probe_out.z_trait ** 2], dim=-1)

        if M_tot >= 2:
            zt = zt_poly[valid_traj]
            ze = z_env_exp[valid_traj]
            zt_c = (zt - zt.mean(dim=0, keepdim=True)) / (zt.std(dim=0, keepdim=True, unbiased=False) + 1e-4)
            ze_c = (ze - ze.mean(dim=0, keepdim=True)) / (ze.std(dim=0, keepdim=True, unbiased=False) + 1e-4)
            cross_corr = torch.matmul(zt_c.T, ze_c) / float(M_tot)
            loss_ortho = (cross_corr ** 2).mean()
        else:
            loss_ortho = 0.0 * probe_out.z_trait.sum()

        zt_rev = self.grl(zt_poly)
        zt_rev_valid = zt_rev[valid_traj]

        grl_losses = []
        cont_mask_b = targets.cont_mask.to(device=device, dtype=torch.bool)
        cont_tgt_b = targets.cont_targets.to(device=device, dtype=dtype)
        cont_mask = cont_mask_b.unsqueeze(1).expand(B, N, self.cont_dim)
        cont_mask_valid = cont_mask[valid_traj]
        if cont_mask_valid.any():
            cont_tgt_exp = cont_tgt_b.unsqueeze(1).expand(B, N, self.cont_dim)
            pred_grl_cont = self.grl_cont_head(zt_rev_valid)
            safe_grl_tgt = torch.where(cont_mask_valid, cont_tgt_exp[valid_traj], pred_grl_cont.detach())
            grl_losses.append(F.smooth_l1_loss(pred_grl_cont[cont_mask_valid], safe_grl_tgt[cont_mask_valid]))

        for task_name, head in self.grl_disc_heads.items():
            if task_name not in targets.disc_targets:
                continue
            y_b = targets.disc_targets[task_name].to(device=device, dtype=torch.long)
            y_exp = y_b.unsqueeze(1).expand(B, N)
            y_valid = y_exp[valid_traj]
            active = y_valid >= 0
            if active.any():
                grl_losses.append(F.cross_entropy(head(zt_rev_valid[active]), y_valid[active]))

        loss_grl = torch.stack(grl_losses).mean() if grl_losses else (0.0 * zt_rev_valid.sum())

        T_ctx = x_kin_ctx.shape[2]
        if T_ctx > 1:
            step_valid = mask_ctx[:, :, 1:] & mask_ctx[:, :, :-1] & valid_traj.unsqueeze(-1)
            has_steps = step_valid.sum(dim=-1) > 0
            multi_traj_fov = has_steps.sum(dim=1, keepdim=True) >= 2
            eval_resid_mask = has_steps & multi_traj_fov
            if eval_resid_mask.any():
                sv_f = step_valid.to(dtype)
                denom = sv_f.sum(dim=-1).clamp(min=1.0)
                mean_speed_n = (x_kin_ctx[:, :, 1:, 0] * sv_f).sum(dim=-1) / denom
                mean_omega_n = (x_kin_ctx[:, :, 1:, 5] * sv_f).sum(dim=-1) / denom
                if perception_out is not None:
                    mp = perception_out.mode_probs.detach().to(dtype)
                    sw_tv = (0.5 * (mp[:, :, 1:, :] - mp[:, :, :-1, :]).abs().sum(dim=-1) * sv_f).sum(dim=-1) / denom
                else:
                    sw_tv = (x_kin_ctx[:, :, 1:, 4].abs() * sv_f).sum(dim=-1) / denom

                hs_f = has_steps.to(dtype)
                fov_denom = hs_f.sum(dim=1, keepdim=True).clamp(min=1.0)

                def _fov_z(val: torch.Tensor) -> torch.Tensor:
                    mu = (val * hs_f).sum(dim=1, keepdim=True) / fov_denom
                    sd = torch.sqrt((((val - mu) ** 2) * hs_f).sum(dim=1, keepdim=True) / fov_denom + 1e-6)
                    return ((val - mu) / (sd + 0.03)).clamp(-3.0, 3.0)

                resid_tgt = torch.stack([_fov_z(mean_speed_n), _fov_z(mean_omega_n), _fov_z(sw_tv)], dim=-1).detach()
                resid_pred = self.trait_resid_head(probe_out.z_trait)
                loss_resid = F.smooth_l1_loss(resid_pred[eval_resid_mask], resid_tgt[eval_resid_mask])
            else:
                loss_resid = 0.0 * probe_out.z_trait.sum()
        else:
            loss_resid = 0.0 * probe_out.z_trait.sum()

        if isinstance(single_trait_aux_loss, torch.Tensor) and torch.isfinite(single_trait_aux_loss):
            loss_resid = loss_resid + 0.5 * single_trait_aux_loss

        loss_dis = 4.0 * loss_ortho + 4.5 * loss_grl + 2.5 * loss_resid
        return loss_dis, {
            "dis_infonce": zero.detach(),
            "dis_ortho": loss_ortho.detach(),
            "dis_grl": loss_grl.detach(),
            "dis_resid": loss_resid.detach(),
        }

    def compute_outlier_robustness_loss(
        self,
        probe_out_corr: ProbeOutput,
        z_env_clean: torch.Tensor,
        is_outlier: torch.Tensor,
        traj_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        return compute_outlier_robustness_loss(
            probe_out_corr=probe_out_corr,
            z_env_clean=z_env_clean,
            is_outlier=is_outlier,
            traj_mask=traj_mask,
        )

    def compute_world_model_loss(
        self,
        rollout_out: RolloutOutput,
        obs: TopDownObservationBatch,
        obs_steps: int,
        future_mode_probs: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        L_wm: proper distributional Energy Score + step/position SmoothL1 + Gaussian NLL + spatial density JSD.
        Explicitly guarded when `valid_future_mask.sum() == 0` so zero future frames never produce NaN.
        """
        device = rollout_out.pred_disp_mean.device
        dtype = rollout_out.pred_disp_mean.dtype
        T_total = obs.positions.shape[2]
        H = rollout_out.pred_disp_mean.shape[2]

        if T_total <= obs_steps:
            zero = 0.0 * (
                rollout_out.pred_disp_mean.sum()
                + rollout_out.pred_disp_std.sum()
                + rollout_out.pred_mode_logits.sum()
            )
            return zero, {
                "wm_disp_nll": zero.detach(),
                "wm_disp_l1": zero.detach(),
                "wm_speed_l1": zero.detach(),
                "wm_pos_l1": zero.detach(),
                "wm_mode_ce": zero.detach(),
                "wm_density": zero.detach(),
                "wm_energy_score": zero.detach(),
            }

        pos_fut = obs.positions[:, :, obs_steps : obs_steps + H, :]
        mask_fut = obs.mask[:, :, obs_steps : obs_steps + H]
        T_fut = pos_fut.shape[2]

        if T_fut == 0:
            zero = 0.0 * rollout_out.pred_disp_mean.sum()
            return zero, {
                "wm_disp_nll": zero.detach(),
                "wm_disp_l1": zero.detach(),
                "wm_speed_l1": zero.detach(),
                "wm_pos_l1": zero.detach(),
                "wm_mode_ce": zero.detach(),
                "wm_density": zero.detach(),
                "wm_energy_score": zero.detach(),
            }

        pos_prev0 = obs.positions[:, :, obs_steps - 1 : obs_steps, :]
        mask_prev0 = obs.mask[:, :, obs_steps - 1 : obs_steps]

        if T_fut > 1:
            pos_prev = torch.cat([pos_prev0, pos_fut[:, :, :-1, :]], dim=2)
            mask_prev = torch.cat([mask_prev0, mask_fut[:, :, :-1]], dim=2)
        else:
            pos_prev = pos_prev0
            mask_prev = mask_prev0

        gt_disp = pos_fut - pos_prev
        valid_future_mask = mask_fut & mask_prev & obs.traj_mask.unsqueeze(-1)

        if valid_future_mask.sum() == 0:
            zero = 0.0 * (
                rollout_out.pred_disp_mean.sum()
                + rollout_out.pred_disp_std.sum()
                + rollout_out.pred_mode_logits.sum()
            )
            return zero, {
                "wm_disp_nll": zero.detach(),
                "wm_disp_l1": zero.detach(),
                "wm_speed_l1": zero.detach(),
                "wm_pos_l1": zero.detach(),
                "wm_mode_ce": zero.detach(),
                "wm_density": zero.detach(),
                "wm_energy_score": zero.detach(),
            }

        mu = rollout_out.pred_disp_mean[:, :, :T_fut, :]
        std = rollout_out.pred_disp_std[:, :, :T_fut, :].clamp(min=0.05)
        safe_gt = torch.where(valid_future_mask.unsqueeze(-1), gt_disp, mu.detach())
        disp_nll = 0.5 * (2.0 * torch.log(std) + ((safe_gt - mu) / std) ** 2).mean(dim=-1)
        loss_disp_nll = disp_nll[valid_future_mask].mean()
        disp_l1 = F.smooth_l1_loss(mu / 5.0, safe_gt / 5.0, reduction="none").mean(dim=-1)
        loss_disp_l1 = disp_l1[valid_future_mask].mean()
        pred_speed_step = torch.sqrt((mu * mu).sum(dim=-1) + 1e-8)
        gt_speed_step = torch.sqrt((safe_gt * safe_gt).sum(dim=-1) + 1e-8)
        speed_l1 = F.smooth_l1_loss(pred_speed_step / 5.0, gt_speed_step / 5.0, reduction="none")
        loss_speed_l1 = speed_l1[valid_future_mask].mean()

        valid_mode_mask = mask_fut & obs.traj_mask.unsqueeze(-1)
        pred_pos_fut = rollout_out.pred_positions[:, :, :T_fut, :]
        safe_pos_gt = torch.where(valid_mode_mask.unsqueeze(-1), pos_fut, pred_pos_fut.detach())
        if valid_mode_mask.any():
            pos_l1 = F.smooth_l1_loss(pred_pos_fut / 20.0, safe_pos_gt / 20.0, reduction="none").mean(dim=-1)
            loss_pos_l1 = pos_l1[valid_mode_mask].mean()
        else:
            loss_pos_l1 = 0.0 * pred_pos_fut.sum()

        if future_mode_probs is not None and valid_mode_mask.any():
            log_p = F.log_softmax(rollout_out.pred_mode_logits[:, :, :T_fut, :], dim=-1)
            tgt_p = future_mode_probs[:, :, :T_fut, :].detach()
            ce = -(tgt_p * log_p).sum(dim=-1)
            loss_mode = ce[valid_mode_mask].mean()
        else:
            loss_mode = 0.0 * rollout_out.pred_mode_logits.sum()

        has_k_samples = (
            rollout_out.sampled_positions is not None and rollout_out.sampled_positions.shape[1] > 1
        )
        if has_k_samples and valid_mode_mask.any():
            sp_fut = rollout_out.sampled_positions[:, :, :, :T_fut, :]
            K_s = sp_fut.shape[1]
            term1 = torch.sqrt(((sp_fut - safe_pos_gt.unsqueeze(1)) ** 2).sum(dim=-1) + 1e-8).mean(dim=1)
            sp_perm = sp_fut.permute(0, 2, 3, 1, 4)
            diff_kk = sp_perm.unsqueeze(3) - sp_perm.unsqueeze(4)
            dist_kk = torch.sqrt((diff_kk * diff_kk).sum(dim=-1) + 1e-8)
            eye_k = torch.eye(K_s, device=device, dtype=torch.bool).view(1, 1, 1, K_s, K_s)
            term2 = dist_kk.masked_fill(eye_k, 0.0).sum(dim=(-2, -1)) / float(K_s * (K_s - 1))
            es_map = (term1 - 0.5 * term2) / 20.0
            loss_es = es_map[valid_mode_mask].mean()
        else:
            loss_es = 0.0 * rollout_out.pred_positions.sum()

        B, N = obs.traj_mask.shape
        has_batch_fut = valid_mode_mask.reshape(B, -1).any(dim=-1)
        if has_batch_fut.any():
            combined_pos = torch.cat([pos_fut, pred_pos_fut], dim=2)
            pred_valid = obs.traj_mask.unsqueeze(-1).expand(B, N, T_fut)
            combined_mask = torch.cat([valid_mode_mask, pred_valid], dim=2)
            bounds = infer_spatial_grid_bounds(combined_pos, geometry=obs.geometry, valid_mask=combined_mask)
            gt_dens = compute_soft_spatial_density(
                pos_fut, bounds, grid_size=self.grid_size, valid_mask=valid_mode_mask
            )
            if has_k_samples:
                sp_fut = rollout_out.sampled_positions[:, :, :, :T_fut, :]
                K_s = sp_fut.shape[1]
                pred_cloud = sp_fut.reshape(B, K_s * N, T_fut, 2)
                pred_cloud_mask = pred_valid.unsqueeze(1).expand(B, K_s, N, T_fut).reshape(B, K_s * N, T_fut)
            else:
                cum_std_fut = torch.sqrt(torch.cumsum(std ** 2, dim=2) + 1e-6)
                offsets = torch.tensor(
                    [[0.0, 0.0], [1.5811388, 0.0], [-1.5811388, 0.0], [0.0, 1.5811388], [0.0, -1.5811388]],
                    device=device,
                    dtype=dtype,
                )
                pred_cloud = (pred_pos_fut.unsqueeze(1) + cum_std_fut.unsqueeze(1) * offsets.view(1, 5, 1, 1, 2)).reshape(
                    B, 5 * N, T_fut, 2
                )
                pred_cloud_mask = pred_valid.unsqueeze(1).expand(B, 5, N, T_fut).reshape(B, 5 * N, T_fut)
            pred_dens = compute_soft_spatial_density(
                pred_cloud, bounds, grid_size=self.grid_size, valid_mask=pred_cloud_mask
            )
            m_dens = 0.5 * (gt_dens + pred_dens)
            jsd = 0.5 * (
                (gt_dens * (torch.log(gt_dens.clamp(min=1e-8)) - torch.log(m_dens.clamp(min=1e-8)))).sum(dim=(-2, -1))
                + (pred_dens * (torch.log(pred_dens.clamp(min=1e-8)) - torch.log(m_dens.clamp(min=1e-8)))).sum(dim=(-2, -1))
            )
            loss_dens = jsd[has_batch_fut].mean()
        else:
            loss_dens = 0.0 * rollout_out.pred_positions.sum()

        loss_wm = (
            0.35 * loss_disp_nll
            + 1.0 * loss_disp_l1
            + 0.75 * loss_speed_l1
            + 1.0 * loss_pos_l1
            + 0.40 * loss_mode
            + 0.60 * loss_dens
            + 0.65 * loss_es
        )
        return loss_wm, {
            "wm_disp_nll": loss_disp_nll.detach(),
            "wm_disp_l1": loss_disp_l1.detach(),
            "wm_speed_l1": loss_speed_l1.detach(),
            "wm_pos_l1": loss_pos_l1.detach(),
            "wm_mode_ce": loss_mode.detach(),
            "wm_density": loss_dens.detach(),
            "wm_energy_score": loss_es.detach(),
        }

    def _uncertainty_weight(self, idx: int, loss_val: torch.Tensor, base_scale: float, active: bool = True) -> torch.Tensor:
        if not self.use_uncertainty_weighting or not active:
            return base_scale * loss_val
        s = self.task_log_vars[idx].to(dtype=loss_val.dtype).clamp(-1.5, 1.5)
        return base_scale * (0.5 * torch.exp(-s) * loss_val + 0.5 * (s + 1.5))

    def forward(
        self,
        obs: TopDownObservationBatch,
        targets: EnvironmentTargets,
        outputs: Dict[str, object],
        obs_steps: int = 100,
        future_mode_probs: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        perception_out: PerceptionOutput = outputs["perception"]  # type: ignore[assignment]
        probe_out: ProbeOutput = outputs["probe"]  # type: ignore[assignment]
        rollout_out: RolloutOutput = outputs["rollout"]  # type: ignore[assignment]
        x_kin_ctx: torch.Tensor = outputs["x_kin_ctx"]  # type: ignore[assignment]
        t_ctx = int(outputs.get("obs_steps", obs_steps))

        mask_ctx = obs.mask[:, :, :t_ctx]

        ext_perc_loss = outputs.get("perception_loss", None)
        ext_perc_dict = outputs.get("perception_loss_dict", None)
        if isinstance(ext_perc_loss, torch.Tensor) and isinstance(ext_perc_dict, dict):
            l_perc = ext_perc_loss
            perc_dict = ext_perc_dict
        else:
            l_perc, perc_dict = self.compute_perception_loss(
                perception_out, x_kin_ctx, mask_ctx, obs.traj_mask
            )

        l_env, env_dict = self.compute_env_loss(
            probe_out,
            targets,
            head_means=outputs.get("probe_head_means", None),  # type: ignore[arg-type]
            head_stds=outputs.get("probe_head_stds", None),  # type: ignore[arg-type]
        )
        l_dis, dis_dict = self.compute_disentanglement_loss(
            probe_out,
            targets,
            x_kin_ctx,
            mask_ctx,
            obs.traj_mask,
            perception_out=perception_out,
            single_trait_aux_loss=outputs.get("single_trait_aux_loss", None),  # type: ignore[arg-type]
        )
        l_wm, wm_dict = self.compute_world_model_loss(
            rollout_out, obs, obs_steps=t_ctx, future_mode_probs=future_mode_probs
        )
        wm_aux = outputs.get("wm_aux_loss", None)
        if isinstance(wm_aux, torch.Tensor) and torch.isfinite(wm_aux):
            wm_aux_term = 0.15 * wm_aux
            wm_dict["wm_aux_align"] = wm_aux.detach()
        else:
            wm_aux_term = 0.0

        has_wm = bool(obs.positions.shape[2] > t_ctx) and float(l_wm.detach().abs().item()) > 0.0
        total = (
            self._uncertainty_weight(0, l_perc, self.lambda_perc, active=True)
            + self._uncertainty_weight(1, l_env, self.lambda_env, active=True)
            + self.lambda_dis * l_dis
            + self._uncertainty_weight(2, l_wm + wm_aux_term, self.lambda_wm, active=has_wm)
        )

        metrics: Dict[str, torch.Tensor] = {
            "loss_total": total.detach(),
            "loss_perc": l_perc.detach(),
            "loss_env": l_env.detach(),
            "loss_dis": l_dis.detach(),
            "loss_wm": l_wm.detach(),
        }
        metrics.update(perc_dict)
        metrics.update(env_dict)
        metrics.update(dis_dict)
        metrics.update(wm_dict)
        return total, metrics
