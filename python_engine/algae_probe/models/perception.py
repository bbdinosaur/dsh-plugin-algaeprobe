"""Module 1: Self-Supervised Multi-Scale Switching Motion Modality Perception."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from algae_probe.contracts import PerceptionOutput, TopDownObservationBatch
from algae_probe.data.kinematics import compute_kinematic_features


class _PartialDilatedConv1d(nn.Module):
    """
    Mask-aware partial depthwise-separable dilated 1D convolution.
    Normalizes receptive-field sums by valid frame count so Z-defocus dropout gaps
    and short tracklet boundaries never attenuate kinematic feature amplitudes.
    """

    def __init__(self, channels: int, kernel_size: int, dilation: int) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.padding = dilation * (kernel_size - 1) // 2
        self.dilation = dilation
        self.depthwise = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=self.padding,
            dilation=dilation,
            groups=channels,
            bias=False,
        )
        self.pointwise = nn.Conv1d(channels, channels, kernel_size=1)
        self.act = nn.GELU()
        self.register_buffer(
            "_mask_kernel",
            torch.ones((1, 1, kernel_size), dtype=torch.float32) / float(kernel_size),
            persistent=False,
        )

    def forward(self, x: torch.Tensor, mask_bn: torch.Tensor) -> torch.Tensor:
        # x: [BN, C, T], mask_bn: [BN, T] bool
        m_f = mask_bn.to(x.dtype).unsqueeze(1)  # [BN, 1, T]
        x_masked = x * m_f
        with torch.no_grad():
            mk = self._mask_kernel.to(device=x.device, dtype=x.dtype)
            cov = F.conv1d(m_f, mk, padding=self.padding, dilation=self.dilation)
            gain = torch.where(cov > 1e-5, 1.0 / cov.clamp(min=1.0 / float(self.kernel_size)), torch.zeros_like(cov))
        h = self.depthwise(x_masked) * gain
        out = self.act(self.pointwise(h))
        return out * m_f


class OrderedGaussianEmissionHead(nn.Module):
    """
    Threshold-free, identifiably ordered 4-state Gaussian Switching Emission Model (SVAE/HMM).

    Breaks discrete state permutation symmetry purely via monotone positive softplus increments
    on the 4 invariant kinematic emission axes y_t = [speed, |omega|, lag1_persistence, straightness]:
      - Mode 0 (`straight_run`):            highest speed & directional persistence, lowest turn rate
      - Mode 1 (`sharp_turn_tumble`):       active turning state with highest angular rate & lowest persistence
      - Mode 2 (`wall_gliding_scattering`): intermediate speed & moderate smooth curvature
      - Mode 3 (`obstructed_stall`):        lowest propulsion speed & near-zero noise-gated angular rate
    """

    def __init__(self) -> None:
        super().__init__()
        # Speed ordering parameters: mu_v3 < mu_v2 < mu_v0, and mu_v3 < mu_v1
        self.v3_raw = nn.Parameter(torch.tensor(-2.6))       # ~0.07 (7 um/s)
        self.dv_2_raw = nn.Parameter(torch.tensor(-0.7))     # +0.40 -> ~0.47
        self.dv_0_raw = nn.Parameter(torch.tensor(-0.3))     # +0.55 -> ~1.02
        self.dv_1_raw = nn.Parameter(torch.tensor(-0.8))     # +0.37 -> ~0.44

        # Angular-rate ordering parameters: mu_w0 < mu_w2 < mu_w1, and small mu_w3
        self.w0_raw = nn.Parameter(torch.tensor(-1.8))       # ~0.15 (1.5 rad/s)
        self.dw_2_raw = nn.Parameter(torch.tensor(-1.1))     # +0.29 -> ~0.44
        self.dw_1_raw = nn.Parameter(torch.tensor(0.2))      # +0.80 -> ~1.24 (12.4 rad/s)
        self.w3_raw = nn.Parameter(torch.tensor(-2.4))       # ~0.09

        # Persistence & straightness ordering: mu_p1 < mu_p2 < mu_p0
        self.p1_raw = nn.Parameter(torch.tensor(-0.2))
        self.dp_2_raw = nn.Parameter(torch.tensor(0.4))
        self.dp_0_raw = nn.Parameter(torch.tensor(0.5))
        self.p3_raw = nn.Parameter(torch.tensor(-2.2))       # near 0 when stalled

        self.s1_raw = nn.Parameter(torch.tensor(-0.1))
        self.ds_2_raw = nn.Parameter(torch.tensor(0.1))
        self.ds_0_raw = nn.Parameter(torch.tensor(0.9))
        self.s3_raw = nn.Parameter(torch.tensor(-1.4))

        # Per-mode, per-channel log standard deviations [4, 4]
        init_log_std = torch.tensor(
            [
                [-0.55, -1.10, -1.20, -1.20],  # Mode 0: run
                [-0.55, -0.35, -0.55, -0.70],  # Mode 1: tumble
                [-0.60, -0.85, -0.85, -0.85],  # Mode 2: curved / wall-gliding
                [-1.70, -1.30, -0.80, -0.90],  # Mode 3: stall (tight speed peak near 0)
            ],
            dtype=torch.float32,
        )
        self.log_std = nn.Parameter(init_log_std)

        # Learnable 4x4 Markov transition logits for temporal state persistence
        init_trans = torch.eye(4, dtype=torch.float32) * 2.2
        self.trans_logits = nn.Parameter(init_trans)

    def ordered_centers_and_stds(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ordered Gaussian centers [4, 4] and stds [4, 4]."""
        v3 = 0.25 * F.softplus(self.v3_raw)
        v2 = v3 + F.softplus(self.dv_2_raw) + 0.05
        v0 = v2 + F.softplus(self.dv_0_raw) + 0.05
        v1 = v3 + F.softplus(self.dv_1_raw) + 0.05

        w0 = 0.5 * F.softplus(self.w0_raw)
        w2 = w0 + F.softplus(self.dw_2_raw) + 0.05
        w1 = w2 + F.softplus(self.dw_1_raw) + 0.15
        w3 = 0.4 * F.softplus(self.w3_raw)

        p1 = torch.tanh(self.p1_raw) * 0.5
        p2 = (p1 + 0.45 * torch.sigmoid(self.dp_2_raw) + 0.05).clamp(-0.95, 0.92)
        p0 = (p2 + 0.45 * torch.sigmoid(self.dp_0_raw) + 0.03).clamp(-0.90, 0.99)
        p3 = torch.sigmoid(self.p3_raw) * 0.25

        s1 = 0.15 + 0.40 * torch.sigmoid(self.s1_raw)
        s2 = (s1 + 0.25 * torch.sigmoid(self.ds_2_raw) + 0.02).clamp(0.0, 0.88)
        s0 = (s2 + 0.35 * torch.sigmoid(self.ds_0_raw) + 0.04).clamp(0.0, 0.99)
        s3 = 0.30 * torch.sigmoid(self.s3_raw)

        centers = torch.stack(
            [
                torch.stack([v0, w0, p0, s0]),
                torch.stack([v1, w1, p1, s1]),
                torch.stack([v2, w2, p2, s2]),
                torch.stack([v3, w3, p3, s3]),
            ],
            dim=0,
        )  # [4, 4]
        stds = F.softplus(self.log_std).clamp(min=0.06, max=2.5)
        return centers, stds

    @staticmethod
    def extract_invariant_obs(x_kin: torch.Tensor) -> torch.Tensor:
        """Extract 4D invariant kinematic observation [speed, |omega|, pers_lag1, straightness]."""
        speed = x_kin[..., 0].clamp(0.0, 4.0)
        abs_omega = x_kin[..., 5].abs().clamp(0.0, 4.0)
        pers1 = x_kin[..., 6].clamp(-1.0, 1.0)
        straight = x_kin[..., 10].clamp(0.0, 1.0)
        return torch.stack([speed, abs_omega, pers1, straight], dim=-1)

    def emission_log_probs(self, x_kin: torch.Tensor) -> torch.Tensor:
        """Compute per-frame Gaussian log-likelihoods [B, N, T, 4] across the 4 ordered states."""
        y = self.extract_invariant_obs(x_kin)  # [B, N, T, 4]
        centers, stds = self.ordered_centers_and_stds()
        c_view = centers.to(dtype=y.dtype, device=y.device).view(1, 1, 1, 4, 4)
        s_view = stds.to(dtype=y.dtype, device=y.device).view(1, 1, 1, 4, 4)
        diff = (y.unsqueeze(-2) - c_view) / s_view
        log_p = -0.5 * (diff * diff + 2.0 * torch.log(s_view)).sum(dim=-1)
        return log_p


class MotionModalityPerception(nn.Module):
    """
    Module 1: Self-supervised multi-scale switching motion modality perception.

    Maps 16-dim translation-invariant kinematic features -> behavioral tokens `z_mot [B, N, T, D_mot]`,
    4 identifiably ordered variational behavioral modes (`straight_run`, `sharp_turn_tumble`,
    `wall_gliding_scattering`, `obstructed_stall`), and Mixture-of-Experts next-step kinematic
    prediction `kin_pred [B, N, T-1, 16]` with zero hand-coded speed/angle thresholds.

    Supports ablations:
      - `single_scale=True` (A1_NoMultiScalePerception): single-scale k=3 conv without multi-scale dilated TCN.
      - `hard_threshold=True` (A2_HardThresholdModes): deterministic rule-based kinematic thresholds for modes.
    """

    def __init__(
        self,
        d_in: int = 16,
        d_mot: int = 128,
        num_modes: int = 4,
        window_radius: int = 8,
        num_heads: int = 4,
        dropout: float = 0.1,
        single_scale: bool = False,
        hard_threshold: bool = False,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_mot = d_mot
        self.num_modes = num_modes
        self.window_radius = window_radius
        self.single_scale = single_scale
        self.hard_threshold = hard_threshold

        self.frame_proj = nn.Sequential(
            nn.Linear(d_in, d_mot),
            nn.LayerNorm(d_mot),
            nn.GELU(),
        )

        if single_scale:
            self.single_conv = _PartialDilatedConv1d(d_mot, kernel_size=3, dilation=1)
            self.single_norm = nn.LayerNorm(d_mot)
        else:
            # Parameter-efficient mask-normalized multi-scale dilated TCN:
            # dilations (1, 3, 8) at k=3 span (2d+1)*0.05s = 0.15s, 0.35s, and 0.85s at 20 Hz, bridging Z-defocus gaps
            d_br = max(32, d_mot // 2)
            self.branch_down = nn.Linear(d_mot, d_br)
            self.conv_branches = nn.ModuleList(
                [
                    _PartialDilatedConv1d(d_br, kernel_size=3, dilation=1),
                    _PartialDilatedConv1d(d_br, kernel_size=3, dilation=3),
                    _PartialDilatedConv1d(d_br, kernel_size=3, dilation=8),
                ]
            )
            self.gate_proj = nn.Linear(3 * d_br, 3 * d_br)
            self.fuse_proj = nn.Linear(3 * d_br, d_mot)
            self.conv_norm = nn.LayerNorm(d_mot)
            self.conv_drop = nn.Dropout(dropout)

        # Scale-preserving linear skip (no LayerNorm) to retain exact speed/angular-velocity amplitude
        self.amp_proj = nn.Linear(d_in, d_mot)

        # Variational switching emission + neural context amortizer + 4-expert next-step predictor
        self.emission_head = OrderedGaussianEmissionHead()
        self.ctx_mode_head = nn.Linear(d_mot, num_modes)
        nn.init.zeros_(self.ctx_mode_head.weight)
        nn.init.zeros_(self.ctx_mode_head.bias)

        self.expert_kin_heads = nn.Linear(d_mot, num_modes * d_in)

    @staticmethod
    def _hard_threshold_mode_logits(x_kin: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Rule-based hard threshold assignment ONLY for ablation A2_HardThresholdModes:
          0: straight_run
          1: sharp_turn_tumble
          2: wall_gliding_scattering
          3: obstructed_stall
        """
        speed_norm = x_kin[..., 0]
        dtheta_norm = x_kin[..., 4].abs()
        omega_norm = x_kin[..., 5].abs()
        straightness = x_kin[..., 10]
        wall_prox = x_kin[..., 12]
        has_geom = x_kin[..., 15]

        is_stall = speed_norm < 0.15
        is_tumble = (~is_stall) & ((dtheta_norm > 0.25) | (omega_norm > 0.30) | (straightness < 0.55))
        is_wall = (~is_stall) & (~is_tumble) & (has_geom > 0.5) & (wall_prox > 0.223)

        mode_idx = torch.zeros(x_kin.shape[:-1], dtype=torch.long, device=x_kin.device)
        mode_idx = torch.where(is_wall, torch.full_like(mode_idx, 2), mode_idx)
        mode_idx = torch.where(is_tumble, torch.full_like(mode_idx, 1), mode_idx)
        mode_idx = torch.where(is_stall, torch.full_like(mode_idx, 3), mode_idx)

        one_hot = F.one_hot(mode_idx, num_classes=4).to(x_kin.dtype)
        logits = one_hot * 20.0 - 10.0
        return torch.where(mask.unsqueeze(-1), logits, torch.zeros_like(logits))

    def compute_switching_loss(
        self,
        perception_out: PerceptionOutput,
        x_kin: torch.Tensor,
        valid_frame: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Purely self-supervised variational switching state-space objective (zero prototype magic thresholds):
          1) MoE next-step kinematic prediction SmoothL1 (`perc_kin`)
          2) Variational Gaussian emission marginal negative log-likelihood (`perc_emit`)
          3) Learned Markov transition KL consistency + mode-usage entropy regularization (`perc_markov`)
        """
        device = x_kin.device
        dtype = x_kin.dtype
        T = x_kin.shape[2]

        if T > 1 and perception_out.kin_pred is not None:
            valid_pair = valid_frame[:, :, :-1] & valid_frame[:, :, 1:]
            if valid_pair.any():
                pred_next = perception_out.kin_pred[:, :, : T - 1, :]
                tgt_next = x_kin[:, :, 1:, :].detach()
                loss_kin = F.smooth_l1_loss(pred_next, tgt_next, reduction="none").mean(dim=-1)[valid_pair].mean()
            else:
                loss_kin = 0.0 * perception_out.kin_pred.sum()
        else:
            loss_kin = torch.zeros((), device=device, dtype=dtype)

        if valid_frame.any() and not self.hard_threshold:
            emit_log_p = self.emission_head.emission_log_probs(x_kin.detach())  # [B, N, T, 4]
            log_mix = torch.logsumexp(
                torch.log(perception_out.mode_probs.clamp(min=1e-7)) + emit_log_p, dim=-1
            )
            loss_emit = (-log_mix[valid_frame]).mean() * 0.25

            # Marginal mode balance entropy: prevents collapse of any of the 4 latent states
            p_valid = perception_out.mode_probs[valid_frame]
            p_bar = p_valid.mean(dim=0).clamp(min=1e-6)
            uniform_kl = (p_bar * (torch.log(p_bar) + math.log(float(self.num_modes)))).sum()
            loss_emit = loss_emit + 0.15 * uniform_kl
        else:
            loss_emit = 0.0 * perception_out.mode_probs.sum()

        if T > 1 and not self.hard_threshold:
            valid_pair = valid_frame[:, :, :-1] & valid_frame[:, :, 1:]
            if valid_pair.any():
                trans_mat = F.softmax(self.emission_head.trans_logits, dim=-1)  # [4, 4]
                pred_next_prob = torch.matmul(perception_out.mode_probs[:, :, :-1, :].detach(), trans_mat)
                cur_next_prob = perception_out.mode_probs[:, :, 1:, :]
                kl_trans = (
                    cur_next_prob
                    * (torch.log(cur_next_prob.clamp(min=1e-7)) - torch.log(pred_next_prob.clamp(min=1e-7)))
                ).sum(dim=-1)
                loss_markov = kl_trans[valid_pair].mean() * 0.20
            else:
                loss_markov = 0.0 * perception_out.mode_probs.sum()
        else:
            loss_markov = torch.zeros((), device=device, dtype=dtype)

        total = loss_kin + loss_emit + loss_markov
        return total, {
            "perc_kin": loss_kin.detach(),
            "perc_proto": loss_emit.detach(),
            "perc_smooth": loss_markov.detach(),
        }

    def forward(
        self,
        x_kin: Union[torch.Tensor, TopDownObservationBatch],
        mask: Optional[torch.Tensor] = None,
    ) -> PerceptionOutput:
        if isinstance(x_kin, TopDownObservationBatch):
            obs = x_kin
            mask = obs.mask & obs.traj_mask.unsqueeze(-1)
            x_kin_tensor = compute_kinematic_features(obs)
        else:
            x_kin_tensor = x_kin
            if mask is None:
                mask = torch.ones(x_kin_tensor.shape[:-1], dtype=torch.bool, device=x_kin_tensor.device)

        B, N, T, D_in = x_kin_tensor.shape
        if D_in != self.d_in:
            raise ValueError(f"Expected kinematic dim {self.d_in}, got {D_in}.")

        x_masked = torch.where(mask.unsqueeze(-1), x_kin_tensor, torch.zeros_like(x_kin_tensor))
        h = self.frame_proj(x_masked)  # [B, N, T, D_mot]
        h = torch.where(mask.unsqueeze(-1), h, torch.zeros_like(h))

        BN = B * N
        h_bn = h.reshape(BN, T, self.d_mot)
        m_bn = mask.reshape(BN, T)

        if T > 0:
            if self.single_scale:
                c_in = h_bn.permute(0, 2, 1)  # [BN, D_mot, T]
                c_out = self.single_conv(c_in, m_bn).permute(0, 2, 1)
                h_bn = self.single_norm(h_bn + c_out)
                h_bn = torch.where(m_bn.unsqueeze(-1), h_bn, torch.zeros_like(h_bn))
            else:
                h_low = self.branch_down(h_bn).permute(0, 2, 1)  # [BN, D_br, T]
                branches = [branch(h_low, m_bn).permute(0, 2, 1) for branch in self.conv_branches]
                cat = torch.cat(branches, dim=-1)  # [BN, T, 3*D_br]
                gates = torch.sigmoid(self.gate_proj(cat))
                fused = self.fuse_proj(cat * gates)
                h_bn = self.conv_norm(h_bn + self.conv_drop(fused))
                h_bn = torch.where(m_bn.unsqueeze(-1), h_bn, torch.zeros_like(h_bn))

        z_mot = h_bn.reshape(B, N, T, self.d_mot) + 0.5 * self.amp_proj(x_masked)
        z_mot = torch.where(mask.unsqueeze(-1), z_mot, torch.zeros_like(z_mot))

        if self.hard_threshold:
            mode_logits = self._hard_threshold_mode_logits(x_masked, mask)
        else:
            emit_ll = self.emission_head.emission_log_probs(x_masked)
            ctx_prior = 2.5 * torch.tanh(self.ctx_mode_head(z_mot) / 2.5)
            mode_logits = emit_ll + ctx_prior
            mode_logits = torch.where(mask.unsqueeze(-1), mode_logits, torch.zeros_like(mode_logits))

        mode_probs = F.softmax(mode_logits, dim=-1)
        mode_probs = torch.where(mask.unsqueeze(-1), mode_probs, torch.zeros_like(mode_probs))

        if T > 1:
            expert_preds = self.expert_kin_heads(z_mot[:, :, :-1, :]).view(
                B, N, T - 1, self.num_modes, self.d_in
            )
            kin_pred = (expert_preds * mode_probs[:, :, :-1, :].unsqueeze(-1)).sum(dim=-2)
        else:
            kin_pred = torch.zeros((B, N, 0, self.d_in), device=z_mot.device, dtype=z_mot.dtype)

        return PerceptionOutput(
            z_mot=z_mot,
            mode_logits=mode_logits,
            mode_probs=mode_probs,
            kin_pred=kin_pred,
        )
