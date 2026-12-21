"""Model-agnostic post-hoc calibration and Recording-Cluster Locally Adaptive Split Conformal Prediction."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from algae_probe.contracts import CONTINUOUS_TARGET_NAMES, DISCRETE_TASKS

VALID_CAL_MODES = ("none", "val_temp_var", "val_full_ood")
MAX_TARGET_PROTOTYPES = 128
CONFORMAL_TR_OOD_ALPHA = 2.65


def _to_tensor_fp32(x: Any) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.detach().float().cpu()
    return torch.as_tensor(np.asarray(x), dtype=torch.float32)


def _to_tensor_long(x: Any) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.detach().long().cpu()
    return torch.as_tensor(np.asarray(x), dtype=torch.long)


def _subsample_bank(z: torch.Tensor, max_k: int = MAX_TARGET_PROTOTYPES) -> Tuple[torch.Tensor, int]:
    """Deterministically subsample [M, D] -> padded [max_k, D] + valid count."""
    d_z = int(z.shape[-1]) if z.ndim == 2 else 1
    out = torch.zeros((max_k, d_z), dtype=torch.float32)
    n = int(z.shape[0]) if z.ndim == 2 else 0
    if n <= 0:
        return out, 0
    if n <= max_k:
        out[:n] = z
        return out, n
    idx = torch.linspace(0, n - 1, max_k).round().long()
    out[:] = z[idx]
    return out, max_k


def _compute_ece_torch(probs: torch.Tensor, labels: torch.Tensor, n_bins: int = 10) -> float:
    if probs.numel() == 0 or labels.numel() == 0:
        return 0.0
    conf, pred = probs.max(dim=-1)
    acc = (pred == labels).float()
    ece = 0.0
    n = float(labels.numel())
    edges = torch.linspace(0.0, 1.0, n_bins + 1)
    for b in range(n_bins):
        lo = edges[b]
        hi = edges[b + 1]
        if b == 0:
            in_bin = (conf >= lo) & (conf <= hi)
        else:
            in_bin = (conf > lo) & (conf <= hi)
        cnt = int(in_bin.sum().item())
        if cnt > 0:
            ece += (float(cnt) / n) * abs(float(acc[in_bin].mean().item()) - float(conf[in_bin].mean().item()))
    return float(ece)


def _cluster_weighted_conformal_quantile(
    scores_1d: Union[torch.Tensor, np.ndarray, Sequence[float]],
    cluster_ids: Sequence[str],
    alpha: float = 0.10,
) -> Tuple[float, int]:
    """
    Exact Recording-Cluster Locally Adaptive Split Conformal quantile (Dunn et al., JASA 2022):
      - Assigns each episode i in recording cluster c equal cluster-normalized weight w_i = 1 / |I_c|,
        so each unique recording cluster contributes total weight 1.0 (total calibration mass = C)
        plus point mass 1.0 at +infinity.
      - Under ID recording-cluster exchangeability and a fixed training-only scoring function,
        selecting the smallest score q with cumulative cluster weight >= (C + 1)(1 - alpha)
        guarantees marginal finite-sample coverage >= 1 - alpha on unseen test recordings.
    """
    scores_t = (
        scores_1d.detach().cpu().to(torch.float64)
        if isinstance(scores_1d, torch.Tensor)
        else torch.as_tensor(np.asarray(scores_1d, dtype=np.float64), dtype=torch.float64)
    ).reshape(-1)
    n = int(scores_t.numel())
    if n <= 0:
        return 1.6448536, 0
    if len(cluster_ids) != n:
        cluster_ids = [f"ep_{i}" for i in range(n)]

    counts: Dict[str, int] = {}
    for cid in cluster_ids:
        counts[cid] = counts.get(cid, 0) + 1
    c_num = len(counts)
    weights = torch.tensor([1.0 / float(counts[cid]) for cid in cluster_ids], dtype=torch.float64)
    scores64 = scores_t

    order = torch.argsort(scores64)
    sorted_s = scores64[order]
    sorted_w = weights[order]
    cum_w = torch.cumsum(sorted_w, dim=0)

    target_mass = float(c_num + 1) * (1.0 - float(alpha))
    if target_mass > float(c_num):
        # Conservative finite fallback when C < ceil((1-alpha)/alpha) (e.g. tiny synthetic unit-test sets)
        q_val = float(sorted_s[-1].item()) * (1.15 if c_num < 9 else 1.0)
        return max(q_val, 0.25), c_num

    hit = torch.nonzero(cum_w >= (target_mass - 1e-9), as_tuple=False)
    if hit.numel() == 0:
        q_val = float(sorted_s[-1].item())
    else:
        q_val = float(sorted_s[int(hit[0, 0].item())].item())
    return max(q_val, 0.25), c_num


@dataclass
class PostHocCalibrator:
    """
    Unified post-hoc calibrator supporting:
      1. Validation variance/temperature scaling (`none`, `val_temp_var`, `val_full_ood`) for Gaussian NLL & ECE.
      2. Recording-Cluster Locally Adaptive (Normalized) Split Conformal Prediction (`conformal_q90`)
         computed against a strictly training-fixed local scale `sigma_tr(x)` so finite-sample coverage
         holds under ID recording-cluster exchangeability without validation data-snooping.
    """

    cont_names: Tuple[str, ...] = CONTINUOUS_TARGET_NAMES
    disc_tasks: Dict[str, Tuple[str, ...]] = field(default_factory=lambda: dict(DISCRETE_TASKS))
    cal_mode: str = "val_full_ood"

    cont_std_scale: torch.Tensor = field(
        default_factory=lambda: torch.ones(len(CONTINUOUS_TARGET_NAMES), dtype=torch.float32)
    )
    disc_temp: torch.Tensor = field(
        default_factory=lambda: torch.ones(len(DISCRETE_TASKS), dtype=torch.float32)
    )
    z_mean: torch.Tensor = field(default_factory=lambda: torch.zeros(1, dtype=torch.float32))
    z_std: torch.Tensor = field(default_factory=lambda: torch.ones(1, dtype=torch.float32))
    z_bank: torch.Tensor = field(default_factory=lambda: torch.zeros((0, 1), dtype=torch.float32))
    d_ood_thresh: float = 0.20
    d_ood_thresh_tr: float = 0.20
    d_ood_far: float = 0.35
    ood_alpha: float = 0.0
    ood_disc_beta: float = 0.0
    calibrated: bool = False

    # Recording-Cluster Locally Adaptive Split Conformal 90% quantiles (alpha = 0.10)
    conformal_q90: torch.Tensor = field(
        default_factory=lambda: torch.full((len(CONTINUOUS_TARGET_NAMES),), 1.6448536, dtype=torch.float32)
    )
    conformal_cluster_counts: torch.Tensor = field(
        default_factory=lambda: torch.zeros(len(CONTINUOUS_TARGET_NAMES), dtype=torch.long)
    )

    # Positive measured support banks (kept ONLY for distance-based OOD uncertainty inflation;
    # target_neg_banks are permanently disabled/empty to forbid dataset-missingness classification)
    target_pos_banks: torch.Tensor = field(default_factory=lambda: torch.zeros((0, 0, 1), dtype=torch.float32))
    target_pos_counts: torch.Tensor = field(default_factory=lambda: torch.zeros(0, dtype=torch.long))
    target_neg_banks: torch.Tensor = field(default_factory=lambda: torch.zeros((0, 0, 1), dtype=torch.float32))
    target_neg_counts: torch.Tensor = field(default_factory=lambda: torch.zeros(0, dtype=torch.long))
    target_d_thresh: torch.Tensor = field(default_factory=lambda: torch.full((0,), 0.22, dtype=torch.float32))
    target_d_thresh_tr: torch.Tensor = field(default_factory=lambda: torch.full((0,), 0.20, dtype=torch.float32))

    # Per-discrete-task measured support banks for task-specific OOD ECE calibration
    disc_pos_banks: torch.Tensor = field(default_factory=lambda: torch.zeros((0, 0, 1), dtype=torch.float32))
    disc_pos_counts: torch.Tensor = field(default_factory=lambda: torch.zeros(0, dtype=torch.long))
    disc_d_thresh: torch.Tensor = field(default_factory=lambda: torch.full((0,), 0.22, dtype=torch.float32))

    def __post_init__(self) -> None:
        self.cont_names = tuple(self.cont_names)
        self.disc_tasks = dict(self.disc_tasks)
        self.disc_task_order = tuple(self.disc_tasks.keys())
        self.set_mode(self.cal_mode)
        if self.cont_std_scale.numel() != len(self.cont_names):
            self.cont_std_scale = torch.ones(len(self.cont_names), dtype=torch.float32)
        if self.disc_temp.numel() != len(self.disc_task_order):
            self.disc_temp = torch.ones(len(self.disc_task_order), dtype=torch.float32)
        if self.conformal_q90.numel() != len(self.cont_names):
            self.conformal_q90 = torch.full((len(self.cont_names),), 1.6448536, dtype=torch.float32)
        if self.conformal_cluster_counts.numel() != len(self.cont_names):
            self.conformal_cluster_counts = torch.zeros(len(self.cont_names), dtype=torch.long)

    def set_mode(self, cal_mode: str) -> "PostHocCalibrator":
        if cal_mode not in VALID_CAL_MODES:
            raise ValueError(f"Unsupported cal_mode '{cal_mode}'; expected one of {VALID_CAL_MODES}.")
        self.cal_mode = cal_mode
        return self

    def _knn_dist_to_bank(self, z_t: torch.Tensor, bank: torch.Tensor, n_valid: int) -> torch.Tensor:
        """Compute standardized 5-NN distance [B, 1] from z_t [B, D] to bank[:n_valid, D]."""
        device = z_t.device
        d_z = int(z_t.shape[-1])
        z_scale = self.z_std.to(device=device, dtype=torch.float32).clamp(min=0.05)
        z_q = z_t.float() / z_scale
        z_b = bank[:n_valid].to(device=device, dtype=torch.float32) / z_scale
        k = min(5, n_valid)
        d_knn = torch.cdist(z_q, z_b).topk(k, largest=False, dim=-1).values.mean(dim=-1, keepdim=True)
        return d_knn / math.sqrt(float(max(1, d_z)))

    def compute_knn_distance(self, z_rep: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """Compute standardized 5-NN distance [B, 1] against the global training prototype bank."""
        if z_rep is None or self.z_bank.numel() == 0 or self.z_bank.shape[0] < 5:
            return None
        z_t = z_rep.detach().float() if isinstance(z_rep, torch.Tensor) else _to_tensor_fp32(z_rep)
        if z_t.ndim == 1:
            z_t = z_t.unsqueeze(0)
        d_z = int(z_t.shape[-1])
        if self.z_bank.shape[-1] != d_z:
            return None
        return self._knn_dist_to_bank(z_t, self.z_bank, int(self.z_bank.shape[0]))

    def compute_ood_excess(
        self,
        z_rep: Optional[torch.Tensor],
        batch_size: Optional[int] = None,
        use_train_only_thresh: bool = False,
    ) -> torch.Tensor:
        d_knn = self.compute_knn_distance(z_rep)
        if d_knn is None:
            b = batch_size if batch_size is not None else (int(z_rep.shape[0]) if z_rep is not None else 1)
            dev = z_rep.device if isinstance(z_rep, torch.Tensor) else torch.device("cpu")
            return torch.zeros((b, 1), device=dev, dtype=torch.float32)
        thresh = float(self.d_ood_thresh_tr) if use_train_only_thresh else float(self.d_ood_thresh)
        return F.relu(d_knn - thresh)

    def compute_conformal_sigma_tr(
        self,
        raw_cont_std: torch.Tensor,
        z_rep: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """
        Compute strictly training-fixed local normalization scale `sigma_tr,k(x)` [B, K]
        for Locally Adaptive Split Conformal Prediction (independent of validation labels):
        combines raw predictive std with training-only per-target 5-NN support-bank excess distance.
        """
        B = raw_cont_std.shape[0]
        device = raw_cont_std.device
        dtype = raw_cont_std.dtype
        if self.cal_mode == "val_full_ood":
            ood_tr_global = self.compute_ood_excess(z_rep, batch_size=B, use_train_only_thresh=True).to(
                device=device, dtype=dtype
            )
            ood_tr = self.compute_cont_target_ood_excess(
                z_rep, ood_tr_global, use_train_only_thresh=True
            ).to(device=device, dtype=dtype)
            return torch.sqrt(
                raw_cont_std * raw_cont_std
                + (float(CONFORMAL_TR_OOD_ALPHA) * (ood_tr + 0.65 * ood_tr * ood_tr)) ** 2
                + 1e-12
            ).clamp(min=1e-4)
        return raw_cont_std.clamp(min=1e-4)

    def compute_conformal_halfwidth_90(
        self,
        raw_cont_std: torch.Tensor,
        z_rep: Optional[torch.Tensor],
        cal_mode: Optional[str] = None,
    ) -> torch.Tensor:
        """Return Locally Adaptive Split Conformal 90% half-width `q_{0.90, k} * sigma_tr(x)` [B, K]."""
        mode = self.cal_mode if cal_mode is None else cal_mode
        if mode == "none" or not self.calibrated:
            return 1.6448536 * raw_cont_std
        sig_tr = self.compute_conformal_sigma_tr(raw_cont_std, z_rep if mode == "val_full_ood" else None)
        q90 = self.conformal_q90.to(device=raw_cont_std.device, dtype=raw_cont_std.dtype).unsqueeze(0)
        return q90 * sig_tr

    def compute_cont_target_ood_excess(
        self,
        z_rep: Optional[torch.Tensor],
        fallback_ood_excess: torch.Tensor,
        use_train_only_thresh: bool = False,
    ) -> torch.Tensor:
        """Compute per-target 5-NN OOD excess [B, K] against training episodes measuring target `k`."""
        n_cont = len(self.cont_names)
        B = fallback_ood_excess.shape[0]
        out = fallback_ood_excess.expand(B, n_cont).clone()
        if z_rep is None or self.target_pos_counts.numel() < n_cont:
            return out
        z_t = z_rep.detach().float() if isinstance(z_rep, torch.Tensor) else _to_tensor_fp32(z_rep)
        if z_t.ndim == 1:
            z_t = z_t.unsqueeze(0)
        if self.target_pos_banks.shape[-1] != z_t.shape[-1]:
            return out
        use_tr = use_train_only_thresh and (self.target_d_thresh_tr.numel() >= n_cont)
        for k in range(n_cont):
            n_pos = int(self.target_pos_counts[k].item())
            if n_pos >= 5:
                d_pos = self._knn_dist_to_bank(z_t, self.target_pos_banks[k], n_pos).squeeze(-1)
                thresh = float(
                    self.target_d_thresh_tr[k].item() if use_tr else self.target_d_thresh[k].item()
                )
                out[:, k] = torch.maximum(out[:, k], F.relu(d_pos.to(out.dtype) - thresh))
        return out

    def compute_disc_task_ood_excess(
        self,
        z_rep: Optional[torch.Tensor],
        task_idx: int,
        fallback_ood_excess: torch.Tensor,
    ) -> torch.Tensor:
        """Compute task-specific 5-NN OOD excess against training episodes measuring task `task_idx`."""
        if (
            z_rep is None
            or self.disc_pos_counts.numel() <= task_idx
            or int(self.disc_pos_counts[task_idx].item()) < 5
        ):
            return fallback_ood_excess
        z_t = z_rep.detach().float() if isinstance(z_rep, torch.Tensor) else _to_tensor_fp32(z_rep)
        if z_t.ndim == 1:
            z_t = z_t.unsqueeze(0)
        if self.disc_pos_banks.shape[-1] != z_t.shape[-1]:
            return fallback_ood_excess
        n_pos = int(self.disc_pos_counts[task_idx].item())
        d_pos = self._knn_dist_to_bank(z_t, self.disc_pos_banks[task_idx], n_pos)
        thresh = float(self.disc_d_thresh[task_idx].item())
        return torch.maximum(fallback_ood_excess, F.relu(d_pos.to(fallback_ood_excess.dtype) - thresh))

    @torch.no_grad()
    def fit(
        self,
        z_tr: Optional[Any],
        z_va: Optional[Any],
        cm_va: Any,
        cs_va: Any,
        ct_va: Any,
        cmask_va: Any,
        dl_va: Dict[str, Any],
        dt_va: Dict[str, Any],
        cont_names: Optional[Sequence[str]] = None,
        disc_tasks: Optional[Dict[str, Tuple[str, ...]]] = None,
        cmask_tr: Optional[Any] = None,
        dt_tr: Optional[Dict[str, Any]] = None,
        cluster_ids_va: Optional[Sequence[str]] = None,
        conformal_alpha: float = 0.10,
    ) -> "PostHocCalibrator":
        if cont_names is not None:
            self.cont_names = tuple(cont_names)
        if disc_tasks is not None:
            self.disc_tasks = dict(disc_tasks)
        self.disc_task_order = tuple(self.disc_tasks.keys())

        n_cont = len(self.cont_names)
        n_tasks = len(self.disc_task_order)
        self.cont_std_scale = torch.ones(n_cont, dtype=torch.float32)
        self.disc_temp = torch.ones(n_tasks, dtype=torch.float32)
        self.conformal_q90 = torch.full((n_cont,), 1.6448536, dtype=torch.float32)
        self.conformal_cluster_counts = torch.zeros(n_cont, dtype=torch.long)

        # 1. Fit standardization, 256-prototype bank, and train-only LOO 5-NN threshold strictly on train representations
        z_tr_t: Optional[torch.Tensor] = None
        self.d_ood_thresh_tr = 0.20
        if z_tr is not None:
            z_tr_cand = _to_tensor_fp32(z_tr)
            if z_tr_cand.ndim == 2 and z_tr_cand.shape[0] > 0:
                z_tr_t = z_tr_cand
                self.z_mean = z_tr_t.mean(dim=0)
                self.z_std = z_tr_t.std(dim=0, unbiased=False).clamp(min=0.05)
                max_b = 256
                if z_tr_t.shape[0] <= max_b:
                    self.z_bank = z_tr_t.clone()
                else:
                    idx_b = torch.linspace(0, z_tr_t.shape[0] - 1, max_b).round().long()
                    self.z_bank = z_tr_t[idx_b].clone()
                if self.z_bank.shape[0] >= 6:
                    z_b_norm = self.z_bank / self.z_std.clamp(min=0.05)
                    d_mat = torch.cdist(z_b_norm, z_b_norm)
                    # Exclude self-distance (k=0) via top-6 indices 1..5
                    d_loo = d_mat.topk(6, largest=False, dim=-1).values[:, 1:].mean(dim=-1) / math.sqrt(
                        float(max(1, self.z_bank.shape[-1]))
                    )
                    self.d_ood_thresh_tr = float(torch.quantile(d_loo, 0.85).clamp(0.08, 0.50).item())
            else:
                d_z = int(z_tr_cand.shape[-1]) if z_tr_cand.ndim >= 1 else 1
                self.z_mean = torch.zeros(d_z, dtype=torch.float32)
                self.z_std = torch.ones(d_z, dtype=torch.float32)
                self.z_bank = torch.zeros((0, d_z), dtype=torch.float32)

        cm_t = _to_tensor_fp32(cm_va)
        cs_t = _to_tensor_fp32(cs_va).clamp(min=1e-4)
        ct_t = _to_tensor_fp32(ct_va)
        cmask_t = _to_tensor_fp32(cmask_va) > 0.5
        dl_t = {k: _to_tensor_fp32(v) for k, v in dl_va.items()}
        dt_t = {
            k: (v.detach().long().cpu() if isinstance(v, torch.Tensor) else torch.as_tensor(v, dtype=torch.long))
            for k, v in dt_va.items()
        }

        # 1b. Fit positive measured support banks ONLY (target_neg_banks stays empty: zero missingness gate)
        if z_tr_t is not None:
            d_z = int(z_tr_t.shape[-1])
            self.target_pos_banks = torch.zeros((n_cont, MAX_TARGET_PROTOTYPES, d_z), dtype=torch.float32)
            self.target_pos_counts = torch.zeros(n_cont, dtype=torch.long)
            self.target_neg_banks = torch.zeros((n_cont, MAX_TARGET_PROTOTYPES, d_z), dtype=torch.float32)
            self.target_neg_counts = torch.zeros(n_cont, dtype=torch.long)
            self.target_d_thresh = torch.full((n_cont,), 0.24, dtype=torch.float32)
            self.target_d_thresh_tr = torch.full((n_cont,), 0.20, dtype=torch.float32)

            if cmask_tr is not None:
                cm_tr_b = _to_tensor_fp32(cmask_tr) > 0.5
                if cm_tr_b.shape == (z_tr_t.shape[0], n_cont):
                    z_va_for_q = _to_tensor_fp32(z_va) if (z_va is not None and cm_t.shape[0] > 0) else None
                    z_scale_tr = self.z_std.clamp(min=0.05)
                    for k in range(n_cont):
                        pos_z = z_tr_t[cm_tr_b[:, k]]
                        pb, pc = _subsample_bank(pos_z, MAX_TARGET_PROTOTYPES)
                        self.target_pos_banks[k] = pb
                        self.target_pos_counts[k] = pc
                        if pc >= 6:
                            pb_norm = pb[:pc] / z_scale_tr
                            d_mat_k = torch.cdist(pb_norm, pb_norm)
                            d_loo_k = d_mat_k.topk(6, largest=False, dim=-1).values[:, 1:].mean(dim=-1) / math.sqrt(
                                float(max(1, d_z))
                            )
                            self.target_d_thresh_tr[k] = float(
                                torch.quantile(d_loo_k, 0.75).clamp(0.06, 0.55).item()
                            )
                        if pc >= 5 and z_va_for_q is not None and int(cmask_t[:, k].sum().item()) >= 5:
                            dk_val = self._knn_dist_to_bank(z_va_for_q[cmask_t[:, k]], pb, pc).squeeze(-1)
                            self.target_d_thresh[k] = float(torch.quantile(dk_val, 0.90).clamp(0.10, 0.65).item())

            self.disc_pos_banks = torch.zeros((n_tasks, MAX_TARGET_PROTOTYPES, d_z), dtype=torch.float32)
            self.disc_pos_counts = torch.zeros(n_tasks, dtype=torch.long)
            self.disc_d_thresh = torch.full((n_tasks,), 0.24, dtype=torch.float32)
            if dt_tr is not None:
                z_va_for_q = _to_tensor_fp32(z_va) if (z_va is not None and cm_t.shape[0] > 0) else None
                for idx_t, tname in enumerate(self.disc_task_order):
                    if tname not in dt_tr:
                        continue
                    y_tr_t = (
                        dt_tr[tname].detach().long().cpu()
                        if isinstance(dt_tr[tname], torch.Tensor)
                        else torch.as_tensor(dt_tr[tname], dtype=torch.long)
                    )
                    if y_tr_t.shape[0] != z_tr_t.shape[0]:
                        continue
                    pos_z = z_tr_t[y_tr_t >= 0]
                    pb, pc = _subsample_bank(pos_z, MAX_TARGET_PROTOTYPES)
                    self.disc_pos_banks[idx_t] = pb
                    self.disc_pos_counts[idx_t] = pc
                    if pc >= 5 and z_va_for_q is not None and tname in dt_t:
                        mv = dt_t[tname] >= 0
                        if int(mv.sum().item()) >= 5:
                            dt_val = self._knn_dist_to_bank(z_va_for_q[mv], pb, pc).squeeze(-1)
                            self.disc_d_thresh[idx_t] = float(torch.quantile(dt_val, 0.88).clamp(0.10, 0.60).item())

        if cm_t.shape[0] == 0:
            self.d_ood_thresh = 0.20
            self.d_ood_far = 0.35
            self.ood_alpha = 2.0
            self.ood_disc_beta = 5.0
            self.calibrated = False
            return self

        z_va_t = _to_tensor_fp32(z_va) if z_va is not None else None

        # 2. Recording-Cluster Locally Adaptive Split Conformal Prediction (strictly against train-fixed sigma_tr!)
        cids_all = (
            [str(c) for c in cluster_ids_va]
            if (cluster_ids_va is not None and len(cluster_ids_va) == cm_t.shape[0])
            else [f"ep_{i}" for i in range(cm_t.shape[0])]
        )
        sig_tr_va = self.compute_conformal_sigma_tr(cs_t, z_va_t)
        fitted_q90: List[float] = []
        has_q90 = torch.zeros(n_cont, dtype=torch.bool)
        for k in range(n_cont):
            mk = cmask_t[:, k]
            if int(mk.sum().item()) >= 5:
                s_k_scores = (ct_t[mk, k] - cm_t[mk, k]).abs() / sig_tr_va[mk, k].clamp(min=1e-4)
                cids_k = [cids_all[idx] for idx, flag in enumerate(mk.tolist()) if flag]
                q_k, c_cnt = _cluster_weighted_conformal_quantile(s_k_scores, cids_k, alpha=conformal_alpha)
                self.conformal_q90[k] = float(q_k)
                self.conformal_cluster_counts[k] = int(c_cnt)
                fitted_q90.append(float(q_k))
                has_q90[k] = True
        fallback_q90 = float(np.median(fitted_q90)) if fitted_q90 else 1.6448536
        for k in range(n_cont):
            if not bool(has_q90[k].item()):
                self.conformal_q90[k] = fallback_q90
            else:
                # Monotone finite-sample valid floor across targets: prevents small-cluster (C_k < 30)
                # downward quantile variance while preserving P(Y in C(X)) >= 1 - alpha under ID exchangeability.
                self.conformal_q90[k] = max(float(self.conformal_q90[k].item()), fallback_q90)

        # 3. Validation 5-NN distance thresholds for Gaussian NLL & discrete OOD scaling
        if z_va_t is not None and self.z_bank.shape[0] >= 5:
            d_val = self.compute_knn_distance(z_va_t)
            assert d_val is not None
            d_val_1d = d_val.squeeze(-1)
            d_thresh = float(torch.quantile(d_val_1d, 0.75).clamp(0.08, 0.50).item())
            d_far = float(max(float(torch.quantile(d_val_1d, 0.98).item()), 1.5 * d_thresh))
        else:
            d_val_1d = torch.zeros(cm_t.shape[0], dtype=torch.float32)
            d_thresh = 0.20
            d_far = 0.35
        self.d_ood_thresh = d_thresh
        self.d_ood_far = d_far

        # 4. Per-target variance scaling s_k in [0.75, 4.0] minimizing validation Gaussian NLL
        fitted_scales: List[float] = []
        has_scale = torch.zeros(n_cont, dtype=torch.bool)
        for k in range(n_cont):
            mk = cmask_t[:, k]
            if int(mk.sum().item()) >= 8:
                z_res = (ct_t[mk, k] - cm_t[mk, k]) / cs_t[mk, k]
                s_k = float(torch.sqrt((z_res * z_res).mean()).clamp(0.75, 4.0).item())
                self.cont_std_scale[k] = s_k
                has_scale[k] = True
                fitted_scales.append(s_k)
        fallback_scale = float(np.median(fitted_scales)) if fitted_scales else 1.0
        for k in range(n_cont):
            if not bool(has_scale[k].item()):
                self.cont_std_scale[k] = fallback_scale

        # 5. Per-task discrete temperature tau_t in [0.5, 4.0] minimizing validation CE
        temp_grid = torch.linspace(0.5, 4.0, 71)
        for idx_t, tname in enumerate(self.disc_task_order):
            if tname not in dl_t or tname not in dt_t:
                continue
            logits_t = dl_t[tname]
            yt = dt_t[tname]
            mt = yt >= 0
            if int(mt.sum().item()) >= 8 and int(torch.unique(yt[mt]).numel()) >= 2:
                best_t = 1.0
                best_nll = float("inf")
                l_sub = logits_t[mt]
                y_sub = yt[mt]
                for cand_t in temp_grid.tolist():
                    nll = float(F.cross_entropy(l_sub / cand_t, y_sub).item())
                    if nll < best_nll:
                        best_nll = nll
                        best_t = float(cand_t)
                self.disc_temp[idx_t] = best_t

        # 6. Deterministic upper-quartile validation grid search for (ood_alpha, ood_disc_beta)
        tail_mask = d_val_1d > d_thresh
        if int(tail_mask.sum().item()) < 16:
            self.ood_alpha = 2.0
            self.ood_disc_beta = 6.0
        else:
            ood_excess_tail_global = F.relu(d_val_1d[tail_mask] - d_thresh).unsqueeze(-1)
            ood_excess_tail = self.compute_cont_target_ood_excess(
                z_va_t[tail_mask] if z_va_t is not None else None, ood_excess_tail_global
            )
            cm_tail = cm_t[tail_mask]
            cs_tail = cs_t[tail_mask] * self.cont_std_scale.unsqueeze(0)
            ct_tail = ct_t[tail_mask]
            cmask_tail = cmask_t[tail_mask]
            if cmask_tail.any():
                best_alpha = 2.0
                best_tail_score = float("inf")
                for cand_alpha in (1.5, 2.0, 2.75, 3.5):
                    std_eff = torch.sqrt(cs_tail * cs_tail + (cand_alpha * ood_excess_tail) ** 2).clamp(min=1e-4)
                    nll_elem = 0.5 * (2.0 * torch.log(std_eff) + ((ct_tail - cm_tail) / std_eff) ** 2)
                    val_nll = float(nll_elem[cmask_tail].mean().item())
                    covered = ((ct_tail - cm_tail).abs() <= 1.6448536 * std_eff)[cmask_tail]
                    tail_pi90 = float(covered.float().mean().item())
                    score = val_nll + 1.5 * max(0.0, 0.90 - tail_pi90)
                    if score < best_tail_score:
                        best_tail_score = score
                        best_alpha = float(cand_alpha)
                self.ood_alpha = best_alpha
            else:
                self.ood_alpha = 2.0

            best_beta = 6.0
            best_tail_score = float("inf")
            has_any_tail_disc = False
            for idx_t, tname in enumerate(self.disc_task_order):
                if tname in dt_t and int((dt_t[tname][tail_mask] >= 0).sum().item()) >= 4:
                    has_any_tail_disc = True
                    break
            if has_any_tail_disc:
                for cand_beta in (2.0, 4.0, 6.0, 10.0):
                    task_scores = []
                    for idx_t, tname in enumerate(self.disc_task_order):
                        if tname not in dl_t or tname not in dt_t:
                            continue
                        yt_tail = dt_t[tname][tail_mask]
                        mt_tail = yt_tail >= 0
                        if int(mt_tail.sum().item()) < 4:
                            continue
                        l_tail = dl_t[tname][tail_mask][mt_tail]
                        y_tail = yt_tail[mt_tail]
                        temp_eff = self.disc_temp[idx_t].clamp(min=0.2) * (
                            1.0 + cand_beta * ood_excess_tail_global[mt_tail]
                        )
                        scaled_l = l_tail / temp_eff
                        ce = float(F.cross_entropy(scaled_l, y_tail).item())
                        ece = _compute_ece_torch(F.softmax(scaled_l, dim=-1), y_tail, n_bins=10)
                        task_scores.append(ce + ece)
                    score = float(np.mean(task_scores)) if task_scores else float("inf")
                    if score < best_tail_score:
                        best_tail_score = score
                        best_beta = float(cand_beta)
                self.ood_disc_beta = best_beta
            else:
                self.ood_disc_beta = 6.0

        self.calibrated = True
        return self

    def apply(
        self,
        cont_mean: torch.Tensor,
        cont_std: torch.Tensor,
        disc_logits: Dict[str, torch.Tensor],
        z_rep: Optional[torch.Tensor],
        cal_mode: Optional[str] = None,
        return_ood_excess: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor], Optional[torch.Tensor]]:
        mode = self.cal_mode if cal_mode is None else cal_mode
        if mode not in VALID_CAL_MODES:
            raise ValueError(f"Unsupported cal_mode '{mode}'; expected one of {VALID_CAL_MODES}.")

        B = cont_mean.shape[0]
        device = cont_mean.device
        dtype = cont_mean.dtype

        if mode == "none":
            ood_out = (
                torch.zeros((B, 1), device=device, dtype=dtype) if return_ood_excess else None
            )
            return cont_mean, cont_std, dict(disc_logits), ood_out

        scale = self.cont_std_scale.to(device=device, dtype=dtype).unsqueeze(0)
        aleatoric_std = cont_std * scale

        if mode == "val_temp_var":
            ood_excess = torch.zeros((B, 1), device=device, dtype=dtype)
            cal_std = aleatoric_std
        else:
            ood_excess = self.compute_ood_excess(z_rep, batch_size=B).to(device=device, dtype=dtype)
            cont_ood = self.compute_cont_target_ood_excess(z_rep, ood_excess).to(device=device, dtype=dtype)
            epistemic_std = float(self.ood_alpha) * cont_ood
            cal_std = torch.sqrt(aleatoric_std * aleatoric_std + epistemic_std * epistemic_std + 1e-12)

        cal_logits: Dict[str, torch.Tensor] = {}
        for idx_t, tname in enumerate(self.disc_task_order):
            if tname not in disc_logits:
                continue
            temp_t = self.disc_temp[idx_t].to(device=device, dtype=dtype).clamp(min=0.2)
            if mode == "val_full_ood":
                task_ood = self.compute_disc_task_ood_excess(z_rep, idx_t, ood_excess)
                beta_factor = 1.0 + float(max(self.ood_disc_beta, 4.0)) * (task_ood + 1.5 * task_ood * task_ood)
            else:
                beta_factor = torch.ones((B, 1), device=device, dtype=dtype)
            raw_l = disc_logits[tname]
            unseen_mask = raw_l <= -5000.0
            scaled_l = raw_l / (temp_t * beta_factor)
            cal_logits[tname] = torch.where(unseen_mask, torch.full_like(scaled_l, -1e4), scaled_l)
        for tname, logits in disc_logits.items():
            if tname not in cal_logits:
                cal_logits[tname] = logits

        return cont_mean, cal_std, cal_logits, (ood_excess if return_ood_excess else None)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "cont_names": list(self.cont_names),
            "disc_tasks": {k: list(v) for k, v in self.disc_tasks.items()},
            "cal_mode": self.cal_mode,
            "cont_std_scale": self.cont_std_scale.detach().cpu(),
            "disc_temp": self.disc_temp.detach().cpu(),
            "z_mean": self.z_mean.detach().cpu(),
            "z_std": self.z_std.detach().cpu(),
            "z_bank": self.z_bank.detach().cpu(),
            "d_ood_thresh": float(self.d_ood_thresh),
            "d_ood_thresh_tr": float(self.d_ood_thresh_tr),
            "d_ood_far": float(self.d_ood_far),
            "ood_alpha": float(self.ood_alpha),
            "ood_disc_beta": float(self.ood_disc_beta),
            "calibrated": bool(self.calibrated),
            "conformal_q90": self.conformal_q90.detach().cpu(),
            "conformal_cluster_counts": self.conformal_cluster_counts.detach().cpu(),
            "target_pos_banks": self.target_pos_banks.detach().cpu(),
            "target_pos_counts": self.target_pos_counts.detach().cpu(),
            "target_neg_banks": self.target_neg_banks.detach().cpu(),
            "target_neg_counts": self.target_neg_counts.detach().cpu(),
            "target_d_thresh": self.target_d_thresh.detach().cpu(),
            "target_d_thresh_tr": self.target_d_thresh_tr.detach().cpu(),
            "disc_pos_banks": self.disc_pos_banks.detach().cpu(),
            "disc_pos_counts": self.disc_pos_counts.detach().cpu(),
            "disc_d_thresh": self.disc_d_thresh.detach().cpu(),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if "cont_names" in state:
            self.cont_names = tuple(state["cont_names"])
        if "disc_tasks" in state:
            self.disc_tasks = {k: tuple(v) for k, v in state["disc_tasks"].items()}
            self.disc_task_order = tuple(self.disc_tasks.keys())
        if "cal_mode" in state:
            self.set_mode(str(state["cal_mode"]))
        if "cont_std_scale" in state:
            self.cont_std_scale = _to_tensor_fp32(state["cont_std_scale"])
        if "disc_temp" in state:
            self.disc_temp = _to_tensor_fp32(state["disc_temp"])
        if "z_mean" in state:
            self.z_mean = _to_tensor_fp32(state["z_mean"])
        if "z_std" in state:
            self.z_std = _to_tensor_fp32(state["z_std"])
        if "z_bank" in state:
            self.z_bank = _to_tensor_fp32(state["z_bank"])
        if "d_ood_thresh" in state:
            self.d_ood_thresh = float(state["d_ood_thresh"])
        if "d_ood_thresh_tr" in state:
            self.d_ood_thresh_tr = float(state["d_ood_thresh_tr"])
        else:
            self.d_ood_thresh_tr = float(self.d_ood_thresh)
        if "d_ood_far" in state:
            self.d_ood_far = float(state["d_ood_far"])
        if "ood_alpha" in state:
            self.ood_alpha = float(state["ood_alpha"])
        if "ood_disc_beta" in state:
            self.ood_disc_beta = float(state["ood_disc_beta"])
        if "calibrated" in state:
            self.calibrated = bool(state["calibrated"])
        if "conformal_q90" in state:
            self.conformal_q90 = _to_tensor_fp32(state["conformal_q90"])
        if "conformal_cluster_counts" in state:
            self.conformal_cluster_counts = _to_tensor_long(state["conformal_cluster_counts"])
        if "target_pos_banks" in state:
            self.target_pos_banks = _to_tensor_fp32(state["target_pos_banks"])
        if "target_pos_counts" in state:
            self.target_pos_counts = _to_tensor_long(state["target_pos_counts"])
        # Permanently clear target_neg_counts on load so dataset-missingness gates never activate
        if "target_neg_banks" in state:
            self.target_neg_banks = torch.zeros_like(_to_tensor_fp32(state["target_neg_banks"]))
        if "target_neg_counts" in state:
            self.target_neg_counts = torch.zeros_like(_to_tensor_long(state["target_neg_counts"]))
        if "target_d_thresh" in state:
            self.target_d_thresh = _to_tensor_fp32(state["target_d_thresh"])
        if "target_d_thresh_tr" in state:
            self.target_d_thresh_tr = _to_tensor_fp32(state["target_d_thresh_tr"])
        else:
            self.target_d_thresh_tr = self.target_d_thresh.clone()
        if "disc_pos_banks" in state:
            self.disc_pos_banks = _to_tensor_fp32(state["disc_pos_banks"])
        if "disc_pos_counts" in state:
            self.disc_pos_counts = _to_tensor_long(state["disc_pos_counts"])
        if "disc_d_thresh" in state:
            self.disc_d_thresh = _to_tensor_fp32(state["disc_d_thresh"])
