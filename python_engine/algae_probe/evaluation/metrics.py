"""Evaluation metrics for AlgaeProbe-WM, baselines B1..B4, and ablations A1..A6."""

from __future__ import annotations

import re
import warnings
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats

try:
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import f1_score, normalized_mutual_info_score
    from sklearn.model_selection import GroupKFold, KFold
    from sklearn.neural_network import MLPClassifier, MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
except ImportError:  # Optional benchmark evaluation dependency; not required for WetLab runtime
    ConvergenceWarning = UserWarning  # type: ignore[misc,assignment]

from algae_probe.contracts import (
    CONTINUOUS_TARGET_NAMES,
    DISCRETE_TASKS,
    Geometry2D,
    query_sdf_and_normal,
)

ArrayLike = Union[np.ndarray, torch.Tensor]

_Z_90_PI = 1.6448536269514722  # Phi^{-1}(0.95) for two-sided 90% prediction interval


def _to_numpy(x: ArrayLike) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _safe_pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.std(x) < 1e-6 or np.std(y) < 1e-6:
        return float("nan")
    r = stats.pearsonr(x, y).statistic
    return float(r) if np.isfinite(r) else float("nan")


def _safe_spearman_r(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.std(x) < 1e-6 or np.std(y) < 1e-6:
        return float("nan")
    r = stats.spearmanr(x, y).statistic
    return float(r) if np.isfinite(r) else float("nan")


def _safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2 or np.std(y_true) < 1e-6:
        return float("nan")
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot < 1e-12:
        return float("nan")
    return 1.0 - ss_res / ss_tot


def compute_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error (ECE) over multi-class predicted probabilities."""
    if len(targets) == 0:
        return 0.0
    confidences = np.max(probs, axis=-1)
    predictions = np.argmax(probs, axis=-1)
    accuracies = (predictions == targets).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(targets))
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            in_bin = (confidences >= lo) & (confidences <= hi)
        else:
            in_bin = (confidences > lo) & (confidences <= hi)
        count = int(np.sum(in_bin))
        if count > 0:
            acc_bin = float(np.mean(accuracies[in_bin]))
            conf_bin = float(np.mean(confidences[in_bin]))
            ece += (count / n) * abs(acc_bin - conf_bin)
    return float(ece)


def compute_continuous_probe_metrics(
    pred_mean: ArrayLike,
    pred_std: ArrayLike,
    target: ArrayLike,
    mask: ArrayLike,
    target_mean: Optional[ArrayLike] = None,
    target_std: Optional[ArrayLike] = None,
    target_names: Sequence[str] = CONTINUOUS_TARGET_NAMES,
    min_std: float = 1e-4,
    conformal_halfwidth_90: Optional[ArrayLike] = None,
) -> Dict[str, Any]:
    """
    Compute continuous environment probing metrics in physical units when scalers are supplied.

    Metrics per target: rmse, mae, r2, pearson_r, gaussian_nll, pi90_coverage (using Split Conformal
    `conformal_halfwidth_90` when provided, else Gaussian 1.645 * std), error_std_spearman, n_valid.
    """
    pm_norm = _to_numpy(pred_mean).astype(np.float64)
    ps_norm = np.clip(_to_numpy(pred_std).astype(np.float64), min_std, None)
    tgt_norm = _to_numpy(target).astype(np.float64)
    m = _to_numpy(mask).astype(bool)
    chw_norm = (
        np.clip(_to_numpy(conformal_halfwidth_90).astype(np.float64), min_std, None)
        if conformal_halfwidth_90 is not None
        else (_Z_90_PI * ps_norm)
    )

    if target_mean is not None and target_std is not None:
        t_mean = _to_numpy(target_mean).astype(np.float64).reshape(1, -1)
        t_std = np.clip(_to_numpy(target_std).astype(np.float64).reshape(1, -1), 1e-8, None)
        pm_phys = pm_norm * t_std + t_mean
        ps_phys = np.clip(ps_norm * t_std, min_std, None)
        chw_phys = np.clip(chw_norm * t_std, min_std, None)
        tgt_phys = tgt_norm * t_std + t_mean
    else:
        pm_phys = pm_norm
        ps_phys = ps_norm
        chw_phys = chw_norm
        tgt_phys = tgt_norm

    MULTILEVEL_CONTINUOUS_TARGETS = {"chamber_major_um", "chamber_minor_um", "temperature_c"}
    GEOM_TARGETS = {"chamber_major_um", "chamber_minor_um"}
    NON_GEOM_TARGETS = {"confinement_height_um", "flow_shear_s_inv", "temperature_c"}
    TWO_REGIME_MIDPOINTS = {"confinement_height_um": 20.0, "flow_shear_s_inv": 1.25}

    per_target: Dict[str, Dict[str, float]] = {}
    valid_r2s: List[float] = []
    well_posed_r2s: List[float] = []
    multilevel_r2s: List[float] = []
    multilevel_norm_rmses: List[float] = []
    multilevel_rs: List[float] = []
    geom_r2s: List[float] = []
    geom_norm_rmses: List[float] = []
    geom_rmses_um: List[float] = []
    geom_nlls: List[float] = []
    geom_covs: List[float] = []
    non_geom_r2s_wp: List[float] = []
    non_geom_norm_rmses: List[float] = []
    non_geom_nlls: List[float] = []
    non_geom_covs: List[float] = []
    two_regime_r2s: List[float] = []
    two_regime_accs: List[float] = []
    two_regime_norm_rmses: List[float] = []
    valid_rs: List[float] = []
    valid_nlls_phys: List[float] = []
    valid_nlls_norm: List[float] = []
    valid_covs: List[float] = []
    valid_spears: List[float] = []
    norm_rmses: List[float] = []
    norm_maes: List[float] = []

    for k, name in enumerate(target_names):
        mk = m[:, k]
        n_valid = int(np.sum(mk))
        if n_valid == 0:
            per_target[name] = {
                "n_valid": 0,
                "rmse": float("nan"),
                "mae": float("nan"),
                "r2": float("nan"),
                "pearson_r": float("nan"),
                "gaussian_nll": float("nan"),
                "pi90_coverage": float("nan"),
                "error_std_spearman": float("nan"),
            }
            continue

        p_k = pm_phys[mk, k]
        s_k = ps_phys[mk, k]
        hw_k = chw_phys[mk, k]
        y_k = tgt_phys[mk, k]
        err_k = p_k - y_k
        abs_err_k = np.abs(err_k)

        rmse = float(np.sqrt(np.mean(err_k ** 2)))
        mae = float(np.mean(abs_err_k))
        r2 = _safe_r2(y_k, p_k)
        pearson_r = _safe_pearson_r(p_k, y_k)
        nll_phys = float(
            np.mean(0.5 * (np.log(2.0 * np.pi * (s_k ** 2)) + (err_k / s_k) ** 2))
        )
        cov90 = float(np.mean(abs_err_k <= hw_k))
        err_std_spear = _safe_spearman_r(abs_err_k, hw_k)

        # Normalized metrics for cross-target aggregation
        pn_k = pm_norm[mk, k]
        sn_k = ps_norm[mk, k]
        yn_k = tgt_norm[mk, k]
        err_n = pn_k - yn_k
        norm_rmse = float(np.sqrt(np.mean(err_n ** 2)))
        norm_mae = float(np.mean(np.abs(err_n)))
        nll_norm = float(
            np.mean(0.5 * (np.log(2.0 * np.pi * (sn_k ** 2)) + (err_n / sn_k) ** 2))
        )

        regime_acc = float("nan")
        if name in TWO_REGIME_MIDPOINTS and target_mean is not None and target_std is not None:
            mid = TWO_REGIME_MIDPOINTS[name]
            regime_acc = float(np.mean((p_k >= mid) == (y_k >= mid)))
            two_regime_accs.append(regime_acc)
            two_regime_norm_rmses.append(norm_rmse)

        per_target[name] = {
            "n_valid": n_valid,
            "rmse": rmse,
            "mae": mae,
            "r2": r2,
            "pearson_r": pearson_r,
            "gaussian_nll": nll_phys,
            "norm_gaussian_nll": nll_norm,
            "norm_rmse": norm_rmse,
            "norm_mae": norm_mae,
            "pi90_coverage": cov90,
            "error_std_spearman": err_std_spear,
            "two_regime_acc": regime_acc,
        }

        if name in MULTILEVEL_CONTINUOUS_TARGETS:
            multilevel_norm_rmses.append(norm_rmse)
        if name in GEOM_TARGETS:
            geom_norm_rmses.append(norm_rmse)
            geom_rmses_um.append(rmse)
            geom_nlls.append(nll_phys)
            geom_covs.append(cov90)
        if name in NON_GEOM_TARGETS:
            non_geom_norm_rmses.append(norm_rmse)
            non_geom_nlls.append(nll_phys)
            non_geom_covs.append(cov90)

        if n_valid >= 2 and np.std(y_k) >= 1e-6:
            if np.isfinite(r2):
                valid_r2s.append(r2)
                train_s_k = float(t_std[0, k]) if (target_mean is not None and target_std is not None) else 1.0
                if np.std(y_k) >= 0.05 * train_s_k:
                    well_posed_r2s.append(r2)
                    if name in MULTILEVEL_CONTINUOUS_TARGETS:
                        multilevel_r2s.append(r2)
                    elif name in TWO_REGIME_MIDPOINTS:
                        two_regime_r2s.append(r2)
                    if name in GEOM_TARGETS:
                        geom_r2s.append(r2)
                    if name in NON_GEOM_TARGETS:
                        non_geom_r2s_wp.append(r2)
            if np.isfinite(pearson_r):
                valid_rs.append(pearson_r)
                if name in MULTILEVEL_CONTINUOUS_TARGETS:
                    multilevel_rs.append(pearson_r)
        valid_nlls_phys.append(nll_phys)
        valid_nlls_norm.append(nll_norm)
        valid_covs.append(cov90)
        if n_valid >= 2 and np.isfinite(err_std_spear):
            valid_spears.append(err_std_spear)
        norm_rmses.append(norm_rmse)
        norm_maes.append(norm_mae)

    temp_pt = per_target.get("temperature_c", {})
    temp_has = int(temp_pt.get("n_valid", 0)) > 0
    summary = {
        "macro_r2": float(np.mean(valid_r2s)) if valid_r2s else float("nan"),
        "macro_r2_well_posed": float(np.mean(well_posed_r2s)) if well_posed_r2s else float("nan"),
        "macro_r2_multilevel": float(np.mean(multilevel_r2s)) if multilevel_r2s else float("nan"),
        "macro_norm_rmse_multilevel": float(np.mean(multilevel_norm_rmses)) if multilevel_norm_rmses else float("nan"),
        "macro_pearson_r_multilevel": float(np.mean(multilevel_rs)) if multilevel_rs else float("nan"),
        "geom_r2": float(np.mean(geom_r2s)) if geom_r2s else float("nan"),
        "geom_norm_rmse": float(np.mean(geom_norm_rmses)) if geom_norm_rmses else float("nan"),
        "geom_rmse_um": float(np.mean(geom_rmses_um)) if geom_rmses_um else float("nan"),
        "geom_gaussian_nll": float(np.mean(geom_nlls)) if geom_nlls else float("nan"),
        "geom_pi90_coverage": float(np.mean(geom_covs)) if geom_covs else float("nan"),
        "temp_r2": float(temp_pt.get("r2", float("nan"))) if temp_has else float("nan"),
        "temp_norm_rmse": float(temp_pt.get("norm_rmse", float("nan"))) if temp_has else float("nan"),
        "temp_rmse_c": float(temp_pt.get("rmse", float("nan"))) if temp_has else float("nan"),
        "temp_gaussian_nll": float(temp_pt.get("gaussian_nll", float("nan"))) if temp_has else float("nan"),
        "temp_pi90_coverage": float(temp_pt.get("pi90_coverage", float("nan"))) if temp_has else float("nan"),
        "non_geom_r2_wp": float(np.mean(non_geom_r2s_wp)) if non_geom_r2s_wp else float("nan"),
        "non_geom_norm_rmse": float(np.mean(non_geom_norm_rmses)) if non_geom_norm_rmses else float("nan"),
        "non_geom_gaussian_nll": float(np.mean(non_geom_nlls)) if non_geom_nlls else float("nan"),
        "non_geom_pi90_coverage": float(np.mean(non_geom_covs)) if non_geom_covs else float("nan"),
        "macro_r2_two_regime": float(np.mean(two_regime_r2s)) if two_regime_r2s else float("nan"),
        "two_regime_inversion_acc": float(np.mean(two_regime_accs)) if two_regime_accs else float("nan"),
        "two_regime_norm_rmse": float(np.mean(two_regime_norm_rmses)) if two_regime_norm_rmses else float("nan"),
        "macro_pearson_r": float(np.mean(valid_rs)) if valid_rs else float("nan"),
        "macro_gaussian_nll": float(np.mean(valid_nlls_phys)) if valid_nlls_phys else float("nan"),
        "macro_norm_gaussian_nll": float(np.mean(valid_nlls_norm)) if valid_nlls_norm else float("nan"),
        "macro_norm_rmse": float(np.mean(norm_rmses)) if norm_rmses else float("nan"),
        "macro_norm_mae": float(np.mean(norm_maes)) if norm_maes else float("nan"),
        "macro_pi90_coverage": float(np.mean(valid_covs)) if valid_covs else float("nan"),
        "macro_error_std_spearman": float(np.mean(valid_spears)) if valid_spears else float("nan"),
    }
    return {"per_target": per_target, "summary": summary}


def compute_discrete_probe_metrics(
    disc_logits: Dict[str, ArrayLike],
    disc_targets: Dict[str, ArrayLike],
    task_classes: Dict[str, Tuple[str, ...]] = DISCRETE_TASKS,
) -> Dict[str, Any]:
    """Compute Accuracy, Macro-F1, and ECE for each discrete probing task."""
    per_task: Dict[str, Dict[str, float]] = {}
    accs: List[float] = []
    f1s: List[float] = []
    eces: List[float] = []

    for task_name, class_names in task_classes.items():
        if task_name not in disc_logits or task_name not in disc_targets:
            continue
        logits_np = _to_numpy(disc_logits[task_name]).astype(np.float64)
        targets_np = _to_numpy(disc_targets[task_name]).astype(np.int64).reshape(-1)
        valid = targets_np >= 0
        n_valid = int(np.sum(valid))
        if n_valid == 0:
            per_task[task_name] = {
                "n_valid": 0,
                "n_classes_present": 0,
                "accuracy": float("nan"),
                "macro_f1": float("nan"),
                "ece": float("nan"),
            }
            continue

        logits_v = logits_np[valid]
        y_true = targets_np[valid]
        shifted = logits_v - np.max(logits_v, axis=-1, keepdims=True)
        exp_l = np.exp(shifted)
        probs = exp_l / np.clip(np.sum(exp_l, axis=-1, keepdims=True), 1e-12, None)
        y_pred = np.argmax(probs, axis=-1)

        acc = float(np.mean(y_pred == y_true))
        present_labels = np.unique(y_true)
        macro_f1 = float(
            f1_score(y_true, y_pred, labels=present_labels, average="macro", zero_division=0)
        )
        ece = compute_ece(probs, y_true, n_bins=15)

        per_task[task_name] = {
            "n_valid": n_valid,
            "n_classes_present": int(len(present_labels)),
            "accuracy": acc,
            "macro_f1": macro_f1,
            "ece": ece,
        }
        accs.append(acc)
        f1s.append(macro_f1)
        eces.append(ece)

    summary = {
        "macro_accuracy": float(np.mean(accs)) if accs else float("nan"),
        "macro_f1": float(np.mean(f1s)) if f1s else float("nan"),
        "macro_ece": float(np.mean(eces)) if eces else float("nan"),
    }
    return {"per_task": per_task, "summary": summary}


def compute_perception_state_metrics(
    mode_probs: ArrayLike,
    mask: ArrayLike,
    bentley_state: Optional[ArrayLike] = None,
    positions: Optional[ArrayLike] = None,
    dt: float = 0.05,
) -> Dict[str, Any]:
    """
    Evaluate Module 1 behavioral perception without using STATE during training/inference:
    1. Unsupervised alignment against held-out Bentley STATE (`0=stop, 1=run, 2=tumble/shock`,
       masked `< 0` on CR_RL_200, PO_RL_200, and non-Bentley datasets).
    2. Frame-level temporal transition stability.
    3. Kinematic consistency across the 4 behavioral modes:
       0=straight_run, 1=sharp_turn_tumble, 2=wall_gliding_scattering, 3=obstructed_stall.
    """
    probs = _to_numpy(mode_probs).astype(np.float64)
    m = _to_numpy(mask).astype(bool)
    pred_modes = np.argmax(probs, axis=-1)

    # 1. Temporal transition stability across consecutive valid frames
    if probs.shape[-2] >= 2:
        pair_mask = m[..., 1:] & m[..., :-1]
        if np.any(pair_mask):
            tv_diff = np.abs(probs[..., 1:, :] - probs[..., :-1, :]).sum(axis=-1) * 0.5
            prob_stability = float(1.0 - np.mean(tv_diff[pair_mask]))
            hard_persistence = float(
                np.mean((pred_modes[..., 1:] == pred_modes[..., :-1])[pair_mask])
            )
        else:
            prob_stability = float("nan")
            hard_persistence = float("nan")
    else:
        prob_stability = float("nan")
        hard_persistence = float("nan")

    result: Dict[str, Any] = {
        "prob_transition_stability": prob_stability,
        "hard_mode_persistence": hard_persistence,
    }

    # 2. Held-out Bentley STATE alignment
    if bentley_state is not None:
        st = _to_numpy(bentley_state).astype(np.int64)
        st_mask = m & (st >= 0) & (st <= 2)
        n_state = int(np.sum(st_mask))
        result["n_state_frames"] = n_state
        if n_state > 0:
            st_v = st[st_mask]
            pm_v = pred_modes[st_mask]
            pr_v = probs[st_mask]

            nmi = float(normalized_mutual_info_score(st_v, pm_v))
            # Cluster purity (each learned mode mapped to its majority ground-truth STATE)
            correct_purity = 0
            mode_to_majority_state: Dict[int, int] = {}
            for c in range(4):
                c_mask = pm_v == c
                if np.any(c_mask):
                    counts = np.bincount(st_v[c_mask], minlength=3)
                    maj = int(np.argmax(counts))
                    mode_to_majority_state[c] = maj
                    correct_purity += int(counts[maj])
            purity = float(correct_purity / n_state)

            # Canonical biophysical mapping agreement:
            # mode 3 (obstructed_stall) -> STATE 0 (stop)
            # mode 0 (straight_run) or mode 2 (wall_gliding_scattering) -> STATE 1 (run)
            # mode 1 (sharp_turn_tumble) -> STATE 2 (tumble/shock)
            mapped_state = np.where(
                pm_v == 3, 0, np.where(pm_v == 1, 2, 1)
            )
            canonical_agreement = float(np.mean(mapped_state == st_v))

            corr_stop = _safe_pearson_r(pr_v[:, 3], (st_v == 0).astype(np.float64))
            corr_run = _safe_pearson_r(pr_v[:, 0] + pr_v[:, 2], (st_v == 1).astype(np.float64))
            corr_tumble = _safe_pearson_r(pr_v[:, 1], (st_v == 2).astype(np.float64))

            result.update(
                {
                    "state_nmi": nmi,
                    "state_purity": purity,
                    "canonical_state_agreement": canonical_agreement,
                    "corr_stop_mode3": corr_stop,
                    "corr_run_mode02": corr_run,
                    "corr_tumble_mode1": corr_tumble,
                    "mean_state_mode_corr": float(np.mean([corr_stop, corr_run, corr_tumble])),
                    "mode_to_majority_state": mode_to_majority_state,
                }
            )
        else:
            result.update(
                {
                    "state_nmi": float("nan"),
                    "state_purity": float("nan"),
                    "canonical_state_agreement": float("nan"),
                    "mean_state_mode_corr": float("nan"),
                }
            )

    # 3. Kinematic consistency per predicted mode (if positions supplied)
    if positions is not None:
        pos = _to_numpy(positions).astype(np.float64)
        if pos.shape[-2] >= 3:
            disp = pos[..., 1:, :] - pos[..., :-1, :]
            step_len = np.linalg.norm(disp, axis=-1)
            step_speed = step_len / max(dt, 1e-6)  # [..., T-1]
            theta = np.arctan2(disp[..., 1], disp[..., 0])
            dtheta = np.arctan2(
                np.sin(theta[..., 1:] - theta[..., :-1]),
                np.cos(theta[..., 1:] - theta[..., :-1]),
            )
            raw_abs_omega = np.abs(dtheta) / max(dt, 1e-6)
            # Sub-pixel centroid localization noise gate (~0.25..0.60 um/step, matching kinematics.py)
            min_pair_len = np.minimum(step_len[..., 1:], step_len[..., :-1])
            turn_gate = np.clip((min_pair_len - 0.25) / (0.60 - 0.25), 0.0, 1.0)
            abs_omega = raw_abs_omega * turn_gate

            valid_sp = m[..., 1:] & m[..., :-1]
            valid_om = m[..., 2:] & m[..., 1:-1] & m[..., :-2]
            modes_sp = pred_modes[..., 1:]
            modes_om = pred_modes[..., 2:]

            mode_names = (
                "straight_run",
                "sharp_turn_tumble",
                "wall_gliding_scattering",
                "obstructed_stall",
            )
            mode_kin: Dict[str, Dict[str, float]] = {}
            for c, cname in enumerate(mode_names):
                sp_c = step_speed[valid_sp & (modes_sp == c)]
                om_c = abs_omega[valid_om & (modes_om == c)]
                raw_om_c = raw_abs_omega[valid_om & (modes_om == c)]
                mode_kin[cname] = {
                    "fraction": float(np.mean(pred_modes[m] == c)) if np.any(m) else 0.0,
                    "mean_speed_um_s": float(np.mean(sp_c)) if len(sp_c) > 0 else float("nan"),
                    "mean_abs_omega_rad_s": float(np.mean(om_c)) if len(om_c) > 0 else float("nan"),
                    "raw_ungated_abs_omega_rad_s": float(np.mean(raw_om_c)) if len(raw_om_c) > 0 else float("nan"),
                }
            result["mode_kinematics"] = mode_kin
            sp0 = mode_kin["straight_run"]["mean_speed_um_s"]
            sp3 = mode_kin["obstructed_stall"]["mean_speed_um_s"]
            om0 = mode_kin["straight_run"]["mean_abs_omega_rad_s"]
            om1 = mode_kin["sharp_turn_tumble"]["mean_abs_omega_rad_s"]
            result["kinematic_run_faster_than_stall"] = bool(
                np.isfinite(sp0) and np.isfinite(sp3) and sp0 > sp3
            )
            result["kinematic_tumble_sharper_than_run"] = bool(
                np.isfinite(om0) and np.isfinite(om1) and om1 > om0
            )

    return result


def compute_disentanglement_metrics(
    z_env: ArrayLike,
    z_trait: ArrayLike,
    traj_mask: ArrayLike,
    cont_targets: ArrayLike,
    cont_mask: ArrayLike,
    disc_targets: Dict[str, ArrayLike],
    traj_mean_speed: Optional[ArrayLike] = None,
    traj_mean_signed_omega: Optional[ArrayLike] = None,
    n_splits: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Rigorous linear + nonlinear + second-order disentanglement audit (resolving algebraic
    FOV-centering tautology and single-cell leakage):
    1. FOV-level & single-cell GroupKFold linear probes (`Ridge` / `LogisticRegression`)
       on `z_env` vs uncentered unit-sphere `z_trait`.
    2. FOV-level & single-cell GroupKFold 2-layer Nonlinear MLP probes (`MLPRegressor` /
       `MLPClassifier`) auditing higher-order nonlinear environment leakage.
    3. Second-order norm/energy probes on `[||z_trait||_2, z_trait^2]`.
    4. Within-FOV raw residual & scale-standardized z-score vigor/chirality trait recovery,
       plus L2-norm non-degeneracy audit (`||z_trait||_2 == 1`, valid at `N=1`).
    """
    ze = _to_numpy(z_env).astype(np.float64)  # [M, D_env]
    zt = _to_numpy(z_trait).astype(np.float64)  # [M, N, D_trait]
    tm = _to_numpy(traj_mask).astype(bool)  # [M, N]
    ct = _to_numpy(cont_targets).astype(np.float64)
    cm = _to_numpy(cont_mask).astype(bool)

    M_ep, N_max, D_tr = zt.shape
    tm_float = tm.astype(np.float64)[..., None]
    denom = np.clip(tm_float.sum(axis=1), 1.0, None)
    zt_fov = (zt * tm_float).sum(axis=1) / denom  # [M, D_trait] (NOT algebraically zero!)

    # Flatten valid single-cell traits with FOV episode group IDs for leak-free GroupKFold
    ep_idx_grid = np.broadcast_to(np.arange(M_ep)[:, None], (M_ep, N_max))
    zt_cell = zt[tm]  # [M_cells, D_trait]
    cell_groups = ep_idx_grid[tm]  # [M_cells]
    cell_norms = np.linalg.norm(zt_cell, axis=-1, keepdims=True) if len(zt_cell) > 0 else np.zeros((0, 1))
    zt_energy = np.concatenate([cell_norms, zt_cell ** 2], axis=-1) if len(zt_cell) > 0 else np.zeros((0, D_tr + 1))

    def _cv_reg_r2(
        X: np.ndarray,
        y: np.ndarray,
        mask_y: np.ndarray,
        groups: Optional[np.ndarray] = None,
        nonlinear: bool = False,
    ) -> float:
        idx = np.where(mask_y)[0]
        if len(idx) < max(12, n_splits) or np.std(y[idx]) < 1e-12:
            return float("nan")
        X_v, y_v = X[idx], y[idx]
        if groups is not None:
            g_v = groups[idx]
            n_g = len(np.unique(g_v))
            if n_g < 3:
                return float("nan")
            splitter = GroupKFold(n_splits=min(n_splits, n_g)).split(X_v, y_v, g_v)
        else:
            splitter = KFold(n_splits=min(n_splits, len(idx)), shuffle=True, random_state=seed).split(X_v)

        preds = np.zeros_like(y_v)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            for tr, te in splitter:
                if nonlinear:
                    reg = make_pipeline(
                        StandardScaler(),
                        MLPRegressor(
                            hidden_layer_sizes=(64, 32),
                            alpha=5e-2,
                            max_iter=150,
                            early_stopping=True,
                            n_iter_no_change=8,
                            random_state=seed,
                        ),
                    )
                else:
                    reg = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
                reg.fit(X_v[tr], y_v[tr])
                preds[te] = reg.predict(X_v[te])
        return _safe_r2(y_v, preds)

    def _cv_clf_acc(
        X: np.ndarray,
        y: np.ndarray,
        groups: Optional[np.ndarray] = None,
        nonlinear: bool = False,
    ) -> Tuple[float, float]:
        idx = np.where(y >= 0)[0]
        if len(idx) < max(12, n_splits):
            return float("nan"), float("nan")
        X_v, y_v = X[idx], y[idx]
        classes, counts = np.unique(y_v, return_counts=True)
        if len(classes) < 2:
            return float("nan"), float("nan")
        chance = float(np.max(counts) / len(y_v))

        if groups is not None:
            g_v = groups[idx]
            n_g = len(np.unique(g_v))
            if n_g < 3:
                return float("nan"), chance
            splitter = GroupKFold(n_splits=min(n_splits, n_g)).split(X_v, y_v, g_v)
        else:
            splitter = KFold(n_splits=min(n_splits, len(idx)), shuffle=True, random_state=seed).split(X_v)

        preds = np.zeros_like(y_v)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            for tr, te in splitter:
                if len(np.unique(y_v[tr])) < 2:
                    preds[te] = int(classes[np.argmax(counts)])
                else:
                    if nonlinear:
                        clf = make_pipeline(
                            StandardScaler(),
                            MLPClassifier(
                                hidden_layer_sizes=(64, 32),
                                alpha=5e-2,
                                max_iter=150,
                                early_stopping=True,
                                n_iter_no_change=8,
                                random_state=seed,
                            ),
                        )
                    else:
                        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
                    clf.fit(X_v[tr], y_v[tr])
                    preds[te] = clf.predict(X_v[te])
        return float(np.mean(preds == y_v)), chance

    env_cont_r2s, env_mlp_cont_r2s = [], []
    trait_fov_cont_r2s, trait_fov_mlp_cont_r2s = [], []
    trait_cell_lin_cont_r2s, trait_cell_mlp_cont_r2s, trait_energy_cont_r2s = [], [], []

    for k in range(ct.shape[1]):
        r2_e = _cv_reg_r2(ze, ct[:, k], cm[:, k], nonlinear=False)
        r2_e_mlp = _cv_reg_r2(ze, ct[:, k], cm[:, k], nonlinear=True)
        r2_tf = _cv_reg_r2(zt_fov, ct[:, k], cm[:, k], nonlinear=False)
        r2_tf_mlp = _cv_reg_r2(zt_fov, ct[:, k], cm[:, k], nonlinear=True)
        if np.isfinite(r2_e):
            env_cont_r2s.append(r2_e)
        if np.isfinite(r2_e_mlp):
            env_mlp_cont_r2s.append(r2_e_mlp)
        if np.isfinite(r2_tf):
            trait_fov_cont_r2s.append(r2_tf)
        if np.isfinite(r2_tf_mlp):
            trait_fov_mlp_cont_r2s.append(r2_tf_mlp)

        if len(zt_cell) >= 20:
            y_cell = ct[cell_groups, k]
            m_cell = cm[cell_groups, k]
            r2_cl = _cv_reg_r2(zt_cell, y_cell, m_cell, groups=cell_groups, nonlinear=False)
            r2_cm = _cv_reg_r2(zt_cell, y_cell, m_cell, groups=cell_groups, nonlinear=True)
            r2_ce = _cv_reg_r2(zt_energy, y_cell, m_cell, groups=cell_groups, nonlinear=False)
            if np.isfinite(r2_cl):
                trait_cell_lin_cont_r2s.append(r2_cl)
            if np.isfinite(r2_cm):
                trait_cell_mlp_cont_r2s.append(r2_cm)
            if np.isfinite(r2_ce):
                trait_energy_cont_r2s.append(r2_ce)

    env_disc_accs, env_mlp_disc_accs, chance_accs = [], [], []
    trait_fov_disc_accs, trait_fov_mlp_disc_accs = [], []
    trait_cell_lin_disc_accs, trait_cell_mlp_disc_accs, trait_energy_disc_accs = [], [], []

    for task_name in DISCRETE_TASKS:
        if task_name not in disc_targets:
            continue
        yt = _to_numpy(disc_targets[task_name]).astype(np.int64).reshape(-1)
        acc_e, ch = _cv_clf_acc(ze, yt, nonlinear=False)
        acc_em, _ = _cv_clf_acc(ze, yt, nonlinear=True)
        acc_tf, _ = _cv_clf_acc(zt_fov, yt, nonlinear=False)
        acc_tfm, _ = _cv_clf_acc(zt_fov, yt, nonlinear=True)
        if np.isfinite(acc_e):
            env_disc_accs.append(acc_e)
            chance_accs.append(ch)
        if np.isfinite(acc_em):
            env_mlp_disc_accs.append(acc_em)
        if np.isfinite(acc_tf):
            trait_fov_disc_accs.append(acc_tf)
        if np.isfinite(acc_tfm):
            trait_fov_mlp_disc_accs.append(acc_tfm)

        if len(zt_cell) >= 20:
            yt_cell = yt[cell_groups]
            acc_cl, _ = _cv_clf_acc(zt_cell, yt_cell, groups=cell_groups, nonlinear=False)
            acc_cm, _ = _cv_clf_acc(zt_cell, yt_cell, groups=cell_groups, nonlinear=True)
            acc_ce, _ = _cv_clf_acc(zt_energy, yt_cell, groups=cell_groups, nonlinear=False)
            if np.isfinite(acc_cl):
                trait_cell_lin_disc_accs.append(acc_cl)
            if np.isfinite(acc_cm):
                trait_cell_mlp_disc_accs.append(acc_cm)
            if np.isfinite(acc_ce):
                trait_energy_disc_accs.append(acc_ce)

    # Cross-covariance orthogonality between centered z_env and zt_fov
    ze_c = ze - ze.mean(axis=0, keepdims=True)
    zt_c = zt_fov - zt_fov.mean(axis=0, keepdims=True)
    ze_norm = np.linalg.norm(ze_c, axis=0, keepdims=True) + 1e-8
    zt_norm = np.linalg.norm(zt_c, axis=0, keepdims=True) + 1e-8
    cross_corr_mat = (ze_c / ze_norm).T @ (zt_c / zt_norm)
    mean_abs_cross_corr = float(np.mean(np.abs(cross_corr_mat)))

    # Individual residual & scale-standardized vigor/chirality probe from z_trait (GroupKFold by FOV)
    residual_speed_r2 = float("nan")
    residual_speed_r = float("nan")
    residual_omega_r2 = float("nan")
    residual_omega_r = float("nan")
    std_speed_r2 = float("nan")
    std_speed_r = float("nan")
    std_omega_r2 = float("nan")
    std_omega_r = float("nan")

    if traj_mean_speed is not None and traj_mean_signed_omega is not None and len(zt_cell) >= 20:
        sp = _to_numpy(traj_mean_speed).astype(np.float64)
        om = _to_numpy(traj_mean_signed_omega).astype(np.float64)
        tm_f2 = tm.astype(np.float64)
        denom2 = np.clip(tm_f2.sum(axis=1, keepdims=True), 1.0, None)
        fov_sp = (sp * tm_f2).sum(axis=1, keepdims=True) / denom2
        fov_om = (om * tm_f2).sum(axis=1, keepdims=True) / denom2

        var_sp = ((sp - fov_sp) ** 2 * tm_f2).sum(axis=1, keepdims=True) / denom2
        var_om = ((om - fov_om) ** 2 * tm_f2).sum(axis=1, keepdims=True) / denom2
        scale_sp = np.maximum(np.sqrt(var_sp), 2.0)
        scale_om = np.maximum(np.sqrt(var_om), 0.5)

        res_sp = (sp - fov_sp)[tm]
        res_om = (om - fov_om)[tm]
        z_sp = np.clip(((sp - fov_sp) / scale_sp)[tm], -3.0, 3.0)
        z_om = np.clip(((om - fov_om) / scale_om)[tm], -3.0, 3.0)

        n_g = len(np.unique(cell_groups))
        if n_g >= 3:
            splitter_tr = list(GroupKFold(n_splits=min(n_splits, n_g)).split(zt_cell, z_sp, cell_groups))
        else:
            splitter_tr = list(KFold(n_splits=min(n_splits, len(zt_cell)), shuffle=True, random_state=seed).split(zt_cell))

        pred_res_sp = np.zeros_like(res_sp)
        pred_res_om = np.zeros_like(res_om)
        pred_z_sp = np.zeros_like(z_sp)
        pred_z_om = np.zeros_like(z_om)
        for tr, te in splitter_tr:
            pred_res_sp[te] = Ridge(alpha=1.0).fit(zt_cell[tr], res_sp[tr]).predict(zt_cell[te])
            pred_res_om[te] = Ridge(alpha=1.0).fit(zt_cell[tr], res_om[tr]).predict(zt_cell[te])
            pred_z_sp[te] = Ridge(alpha=1.0).fit(zt_cell[tr], z_sp[tr]).predict(zt_cell[te])
            pred_z_om[te] = Ridge(alpha=1.0).fit(zt_cell[tr], z_om[tr]).predict(zt_cell[te])

        residual_speed_r2 = _safe_r2(res_sp, pred_res_sp)
        residual_speed_r = _safe_pearson_r(res_sp, pred_res_sp)
        residual_omega_r2 = _safe_r2(res_om, pred_res_om)
        residual_omega_r = _safe_pearson_r(res_om, pred_res_om)
        std_speed_r2 = _safe_r2(z_sp, pred_z_sp)
        std_speed_r = _safe_pearson_r(z_sp, pred_z_sp)
        std_omega_r2 = _safe_r2(z_om, pred_z_om)
        std_omega_r = _safe_pearson_r(z_om, pred_z_om)

    def _mean_or_nan(vals: List[float]) -> float:
        return float(np.mean(vals)) if vals else float("nan")

    z_env_cont = _mean_or_nan(env_cont_r2s)
    z_env_mlp_cont = _mean_or_nan(env_mlp_cont_r2s)
    z_trait_cont = _mean_or_nan(trait_fov_cont_r2s)
    z_trait_fov_mlp_cont = _mean_or_nan(trait_fov_mlp_cont_r2s)
    z_trait_cell_lin_cont = _mean_or_nan(trait_cell_lin_cont_r2s)
    z_trait_cell_mlp_cont = _mean_or_nan(trait_cell_mlp_cont_r2s)
    z_trait_energy_cont = _mean_or_nan(trait_energy_cont_r2s)

    z_env_disc = _mean_or_nan(env_disc_accs)
    z_env_mlp_disc = _mean_or_nan(env_mlp_disc_accs)
    z_trait_disc = _mean_or_nan(trait_fov_disc_accs)
    z_trait_fov_mlp_disc = _mean_or_nan(trait_fov_mlp_disc_accs)
    z_trait_cell_lin_disc = _mean_or_nan(trait_cell_lin_disc_accs)
    z_trait_cell_mlp_disc = _mean_or_nan(trait_cell_mlp_disc_accs)
    z_trait_energy_disc = _mean_or_nan(trait_energy_disc_accs)
    chance_disc = _mean_or_nan(chance_accs)

    return {
        "z_env_cont_r2": z_env_cont,
        "z_env_mlp_cont_r2": z_env_mlp_cont,
        "z_trait_cont_r2": z_trait_cont,
        "z_trait_fov_mlp_cont_r2": z_trait_fov_mlp_cont,
        "z_trait_cell_linear_cont_r2": z_trait_cell_lin_cont,
        "z_trait_cell_mlp_cont_r2": z_trait_cell_mlp_cont,
        "z_trait_energy_cont_r2": z_trait_energy_cont,
        "invariance_gap_cont_r2": (
            z_env_cont - z_trait_cont if np.isfinite(z_env_cont) and np.isfinite(z_trait_cont) else float("nan")
        ),
        "nonlinear_invariance_gap_cont_r2": (
            z_env_mlp_cont - z_trait_cell_mlp_cont
            if np.isfinite(z_env_mlp_cont) and np.isfinite(z_trait_cell_mlp_cont)
            else float("nan")
        ),
        "z_env_disc_acc": z_env_disc,
        "z_env_mlp_disc_acc": z_env_mlp_disc,
        "z_trait_disc_acc": z_trait_disc,
        "z_trait_fov_mlp_disc_acc": z_trait_fov_mlp_disc,
        "z_trait_cell_linear_disc_acc": z_trait_cell_lin_disc,
        "z_trait_cell_mlp_disc_acc": z_trait_cell_mlp_disc,
        "z_trait_energy_disc_acc": z_trait_energy_disc,
        "chance_disc_acc": chance_disc,
        "invariance_gap_disc_acc": (
            z_env_disc - z_trait_disc if np.isfinite(z_env_disc) and np.isfinite(z_trait_disc) else float("nan")
        ),
        "nonlinear_invariance_gap_disc_acc": (
            z_env_mlp_disc - z_trait_cell_mlp_disc
            if np.isfinite(z_env_mlp_disc) and np.isfinite(z_trait_cell_mlp_disc)
            else float("nan")
        ),
        "mean_abs_cross_corr": mean_abs_cross_corr,
        "z_trait_l2_norm_mean": float(np.mean(cell_norms)) if len(cell_norms) > 0 else float("nan"),
        "z_trait_l2_norm_std": float(np.std(cell_norms)) if len(cell_norms) > 0 else float("nan"),
        "z_trait_residual_speed_r2": residual_speed_r2,
        "z_trait_residual_speed_r": residual_speed_r,
        "z_trait_residual_omega_r2": residual_omega_r2,
        "z_trait_residual_omega_r": residual_omega_r,
        "z_trait_std_speed_r2": std_speed_r2,
        "z_trait_std_speed_r": std_speed_r,
        "z_trait_std_omega_r2": std_omega_r2,
        "z_trait_std_omega_r": std_omega_r,
    }


def _jsd_2d(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    p = np.asarray(p, dtype=np.float64) + eps
    q = np.asarray(q, dtype=np.float64) + eps
    p /= p.sum()
    q /= q.sum()
    m = 0.5 * (p + q)
    kl_pm = float(np.sum(p * np.log(p / m)))
    kl_qm = float(np.sum(q * np.log(q / m)))
    return max(0.0, 0.5 * (kl_pm + kl_qm))


def compute_empirical_delivery_rates(
    positions: ArrayLike,
    mask: ArrayLike,
    traj_mask: ArrayLike,
    mode_probs: Optional[ArrayLike] = None,
    geom_type: str = "none",
    bounds_xy: Optional[ArrayLike] = None,
    center_axes: Optional[ArrayLike] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute per-episode (passage_rate, trapping_rate) from trajectories following SPEC 6.4:
    - trapping_rate: fraction of valid trajectories whose final-25% mean mode-3 prob > 0.5
      OR whose final 0.5 s (10 steps) net displacement < 5.0 um.
    - passage_rate:
      - channel_walls: reaching x >= x_min + 0.75*(x_max - x_min) without being trapped.
      - circular/elliptical/none: non-trapped & ||r_H - r_0|| >= 0.35 * L_ref
        (L_ref = minor_radius for chambers, 50 um for none).
    """
    pos = _to_numpy(positions).astype(np.float64)  # [B, N, H, 2]
    m = _to_numpy(mask).astype(bool)  # [B, N, H]
    tm = _to_numpy(traj_mask).astype(bool)  # [B, N]
    mp = _to_numpy(mode_probs).astype(np.float64) if mode_probs is not None else None
    bxy = _to_numpy(bounds_xy).astype(np.float64) if bounds_xy is not None else None
    cax = _to_numpy(center_axes).astype(np.float64) if center_axes is not None else None

    B, N, H, _ = pos.shape
    passage = np.zeros(B, dtype=np.float64)
    trapping = np.zeros(B, dtype=np.float64)

    for b in range(B):
        valid_trajs = [n for n in range(N) if tm[b, n] and np.any(m[b, n])]
        if not valid_trajs:
            continue
        trap_flags: List[float] = []
        pass_flags: List[float] = []
        for n in valid_trajs:
            idx = np.where(m[b, n])[0]
            p_tr = pos[b, n, idx]
            # Final 0.5 s (~10 frames) net displacement
            tail_k = min(10, len(idx) - 1)
            net_tail = float(np.linalg.norm(p_tr[-1] - p_tr[-1 - tail_k])) if tail_k > 0 else 0.0
            stall_prob_tail = 0.0
            if mp is not None:
                q_start = max(0, int(0.75 * len(idx)))
                stall_prob_tail = float(np.mean(mp[b, n, idx[q_start:], 3]))
            is_trapped = (stall_prob_tail > 0.5) or (net_tail < 5.0)
            trap_flags.append(1.0 if is_trapped else 0.0)

            if geom_type == "channel_walls" and bxy is not None:
                x_min, _, x_max, _ = bxy[b]
                thresh_x = x_min + 0.75 * (x_max - x_min)
                passed = (not is_trapped) and bool(np.max(p_tr[:, 0]) >= thresh_x)
            else:
                if geom_type in ("circular_chamber", "elliptical_chamber") and cax is not None:
                    l_ref = float(min(cax[b, 2], cax[b, 3]))
                else:
                    l_ref = 50.0
                net_disp = float(np.linalg.norm(p_tr[-1] - p_tr[0]))
                passed = (not is_trapped) and (net_disp >= 0.35 * l_ref)
            pass_flags.append(1.0 if passed else 0.0)

        trapping[b] = float(np.mean(trap_flags))
        passage[b] = float(np.mean(pass_flags))
    return passage, trapping


def compute_rollout_metrics(
    pred_positions: ArrayLike,
    true_positions: ArrayLike,
    future_mask: ArrayLike,
    traj_mask: ArrayLike,
    pred_mode_logits: Optional[ArrayLike] = None,
    true_mode_probs: Optional[ArrayLike] = None,
    pred_passage_rate: Optional[ArrayLike] = None,
    true_passage_rate: Optional[ArrayLike] = None,
    pred_trapping_rate: Optional[ArrayLike] = None,
    true_trapping_rate: Optional[ArrayLike] = None,
    sampled_positions: Optional[ArrayLike] = None,
    grid_bins: int = 24,
    state_gt: Optional[ArrayLike] = None,
) -> Dict[str, float]:
    """
    Evaluate Module 3 / B3 / B4 world-model rollout:
    ADE (um), FDE (um), best-of-K minADE (um), supervised Bentley empirical 3-state
    accuracy & cross-entropy/KL (plus self-consistency future mode accuracy & KL),
    stochastic ensemble spatial occupancy JSD, and passage / trapping rate MAE.
    """
    pred_p = _to_numpy(pred_positions).astype(np.float64)
    true_p = _to_numpy(true_positions).astype(np.float64)
    samp_p = (
        _to_numpy(sampled_positions).astype(np.float64)
        if sampled_positions is not None
        else None
    )
    fm = _to_numpy(future_mask).astype(bool) & _to_numpy(traj_mask).astype(bool)[..., None]

    if not np.any(fm):
        return {
            "n_valid_steps": 0,
            "ade_um": float("nan"),
            "min_ade_um": float("nan"),
            "fde_um": float("nan"),
            "future_mode_acc": float("nan"),
            "future_mode_kl": float("nan"),
            "bentley_empirical_state_acc": float("nan"),
            "bentley_empirical_state_kl": float("nan"),
            "bentley_n_state_steps": 0,
            "spatial_occupancy_jsd": float("nan"),
            "passage_rate_mae": float("nan"),
            "trapping_rate_mae": float("nan"),
        }

    dists = np.linalg.norm(pred_p - true_p, axis=-1)
    ade = float(np.mean(dists[fm]))

    # FDE (per valid trajectory endpoint) & step-weighted best-of-K minADE
    # Weighting minADE by valid trajectory length len(idx) matches the step-weighted
    # measure of ADE, ensuring minADE == ADE identically for K=1 deterministic models
    # and minADE <= mean-sample ADE for all K >= 1 stochastic ensembles.
    B, N, H = fm.shape
    fdes: List[float] = []
    min_ade_weighted_sum = 0.0
    min_ade_step_count = 0
    for b in range(B):
        for n in range(N):
            idx = np.where(fm[b, n])[0]
            n_steps_bn = len(idx)
            if n_steps_bn > 0:
                fdes.append(float(dists[b, n, idx[-1]]))
                if samp_p is not None and samp_p.ndim == 5:
                    s_bn = samp_p[b, :, n][:, idx, :]  # [K, L_valid, 2]
                    d_kn = np.linalg.norm(s_bn - true_p[b, n, idx, :][None, :, :], axis=-1)
                    traj_min_ade = float(np.min(np.mean(d_kn, axis=-1)))
                else:
                    traj_min_ade = float(np.mean(dists[b, n, idx]))
                min_ade_weighted_sum += n_steps_bn * traj_min_ade
                min_ade_step_count += n_steps_bn
    fde = float(np.mean(fdes)) if fdes else float("nan")
    min_ade = float(min_ade_weighted_sum / min_ade_step_count) if min_ade_step_count > 0 else ade

    # Future mode accuracy & KL (self-consistency) + Ground-Truth Bentley 3-State Evaluation
    mode_acc = float("nan")
    mode_kl = float("nan")
    bentley_state_acc = float("nan")
    bentley_state_kl = float("nan")
    bentley_n_steps = 0
    pml_full = _to_numpy(pred_mode_logits).astype(np.float64) if pred_mode_logits is not None else None
    if pml_full is not None and true_mode_probs is not None:
        pml = pml_full[fm]
        tmp = _to_numpy(true_mode_probs).astype(np.float64)[fm]
        shifted = pml - np.max(pml, axis=-1, keepdims=True)
        exp_l = np.exp(shifted)
        pmp = np.clip(exp_l / np.clip(exp_l.sum(axis=-1, keepdims=True), 1e-12, None), 1e-9, 1.0)
        tmp_c = np.clip(tmp / np.clip(tmp.sum(axis=-1, keepdims=True), 1e-9, None), 1e-9, 1.0)
        mode_acc = float(np.mean(np.argmax(pmp, axis=-1) == np.argmax(tmp_c, axis=-1)))
        mode_kl = float(np.mean(np.sum(tmp_c * np.log(tmp_c / pmp), axis=-1)))
    if pml_full is not None and state_gt is not None:
        st_np = _to_numpy(state_gt).astype(np.int64)
        st_valid = fm & (st_np >= 0) & (st_np <= 2)
        bentley_n_steps = int(np.sum(st_valid))
        if bentley_n_steps > 0:
            pml_s = pml_full[st_valid]
            st_y = st_np[st_valid]
            sh_s = pml_s - np.max(pml_s, axis=-1, keepdims=True)
            ex_s = np.exp(sh_s)
            pmp_4 = np.clip(ex_s / np.clip(ex_s.sum(axis=-1, keepdims=True), 1e-12, None), 1e-9, 1.0)
            # Biophysical 4-mode -> Bentley 3-state mapping: 0=STOP (mode 3), 1=RUN (mode 0+2), 2=TUMBLE (mode 1)
            pmp_3 = np.stack([pmp_4[:, 3], pmp_4[:, 0] + pmp_4[:, 2], pmp_4[:, 1]], axis=-1)
            pmp_3 = np.clip(pmp_3 / np.clip(pmp_3.sum(axis=-1, keepdims=True), 1e-12, None), 1e-9, 1.0)
            bentley_state_acc = float(np.mean(np.argmax(pmp_3, axis=-1) == st_y))
            bentley_state_kl = float(np.mean(-np.log(pmp_3[np.arange(bentley_n_steps), st_y])))

    # Spatial occupancy JSD using stochastic ensemble trajectories when available
    jsds: List[float] = []
    for b in range(B):
        m_b = fm[b]
        if np.sum(m_b) < 4:
            continue
        if samp_p is not None and samp_p.ndim == 5:
            pp_b = samp_p[b][:, m_b, :].reshape(-1, 2)
        else:
            pp_b = pred_p[b][m_b]
        tp_b = true_p[b][m_b]
        both = np.concatenate([pp_b, tp_b], axis=0)
        lo = np.min(both, axis=0) - 1e-3
        hi = np.max(both, axis=0) + 1e-3
        if np.any(hi - lo < 1e-6):
            continue
        h_pred, _, _ = np.histogram2d(
            pp_b[:, 0], pp_b[:, 1], bins=grid_bins, range=[[lo[0], hi[0]], [lo[1], hi[1]]]
        )
        h_true, _, _ = np.histogram2d(
            tp_b[:, 0], tp_b[:, 1], bins=grid_bins, range=[[lo[0], hi[0]], [lo[1], hi[1]]]
        )
        jsds.append(_jsd_2d(h_pred, h_true))
    spatial_jsd = float(np.mean(jsds)) if jsds else float("nan")

    # Passage & trapping rate MAE
    pass_mae = float("nan")
    trap_mae = float("nan")
    if pred_passage_rate is not None and true_passage_rate is not None:
        pp_r = _to_numpy(pred_passage_rate).astype(np.float64).reshape(-1)
        tp_r = _to_numpy(true_passage_rate).astype(np.float64).reshape(-1)
        pass_mae = float(np.mean(np.abs(pp_r - tp_r)))
    if pred_trapping_rate is not None and true_trapping_rate is not None:
        pt_r = _to_numpy(pred_trapping_rate).astype(np.float64).reshape(-1)
        tt_r = _to_numpy(true_trapping_rate).astype(np.float64).reshape(-1)
        trap_mae = float(np.mean(np.abs(pt_r - tt_r)))

    return {
        "n_valid_steps": int(np.sum(fm)),
        "ade_um": ade,
        "min_ade_um": min_ade,
        "fde_um": fde,
        "future_mode_acc": mode_acc,
        "future_mode_kl": mode_kl,
        "bentley_empirical_state_acc": bentley_state_acc,
        "bentley_empirical_state_kl": bentley_state_kl,
        "bentley_n_state_steps": bentley_n_steps,
        "spatial_occupancy_jsd": spatial_jsd,
        "passage_rate_mae": pass_mae,
        "trapping_rate_mae": trap_mae,
    }


_PSEUDO_FOV_SUFFIX_RE = re.compile(r"(?:_ep\d+|_fov\d+|_chunk\d+|_sub\d+)$", flags=re.IGNORECASE)


def canonicalize_cluster_id(cluster_id: Any) -> str:
    """
    Canonicalize cluster ID to primary recording_id, grouping pseudo-FOVs / episode chunks
    from the same recording/cell together (never collapsing distinct recordings).
    """
    s = str(cluster_id).strip()
    if "::" in s:
        s = s.split("::", 1)[0].strip()
    if "#" in s:
        s = s.split("#", 1)[0].strip()
    s = _PSEUDO_FOV_SUFFIX_RE.sub("", s)
    return s


def _fast_macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    labels = np.unique(y_true)
    if len(labels) == 0:
        return float("nan")
    f1s = []
    for c in labels:
        tp = float(np.sum((y_true == c) & (y_pred == c)))
        fp = float(np.sum((y_true != c) & (y_pred == c)))
        fn = float(np.sum((y_true == c) & (y_pred != c)))
        denom = 2.0 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0.0 else 0.0)
    return float(np.mean(f1s))


def _bootstrap_ci(vals: Sequence[float], alpha: float = 0.05) -> Tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if len(finite) < 2:
        return float("nan"), float("nan")
    lo = float(np.percentile(finite, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(finite, 100.0 * (1.0 - alpha / 2.0)))
    return lo, hi


def _aggregate_clusters_subset(
    indices: np.ndarray,
    cm: np.ndarray,
    cs: np.ndarray,
    ct: np.ndarray,
    cmask: np.ndarray,
    dl: Dict[str, np.ndarray],
    dt: Dict[str, np.ndarray],
    canon_ids: Sequence[str],
    disc_tasks: Dict[str, Tuple[str, ...]],
    chw: Optional[np.ndarray] = None,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    Dict[str, np.ndarray],
    Dict[str, np.ndarray],
    List[str],
    Optional[np.ndarray],
]:
    groups: Dict[str, List[int]] = {}
    for idx in indices.tolist():
        groups.setdefault(canon_ids[idx], []).append(idx)

    cluster_keys = sorted(groups.keys())
    C = len(cluster_keys)
    K = cm.shape[1]

    c_cm = np.zeros((C, K), dtype=np.float64)
    c_cs = np.zeros((C, K), dtype=np.float64)
    c_chw = np.zeros((C, K), dtype=np.float64) if chw is not None else None
    c_ct = np.zeros((C, K), dtype=np.float64)
    c_cmask = np.zeros((C, K), dtype=bool)
    c_dl: Dict[str, np.ndarray] = {
        t: np.zeros((C, dl[t].shape[1]), dtype=np.float64) for t in disc_tasks if t in dl
    }
    c_dt: Dict[str, np.ndarray] = {
        t: np.full((C,), -1, dtype=np.int64) for t in disc_tasks if t in dt
    }

    for ci, ck in enumerate(cluster_keys):
        idxs = np.asarray(groups[ck], dtype=np.int64)
        mu_i = np.mean(cm[idxs], axis=0)
        second_i = np.mean(cs[idxs] ** 2 + cm[idxs] ** 2, axis=0)
        c_cm[ci] = mu_i
        c_cs[ci] = np.sqrt(np.clip(second_i - mu_i ** 2, 1e-8, None))
        if c_chw is not None and chw is not None:
            c_chw[ci] = np.sqrt(np.clip(np.mean(chw[idxs] ** 2, axis=0), 1e-8, None))
        for k in range(K):
            mk = cmask[idxs, k]
            if np.any(mk):
                c_cmask[ci, k] = True
                c_ct[ci, k] = float(np.mean(ct[idxs[mk], k]))
        for t in c_dl:
            c_dl[t][ci] = np.mean(dl[t][idxs], axis=0)
        for t in c_dt:
            yt = dt[t][idxs]
            yt_v = yt[yt >= 0]
            if len(yt_v) > 0:
                vals_u, counts_u = np.unique(yt_v, return_counts=True)
                c_dt[t][ci] = int(vals_u[int(np.argmax(counts_u))])

    return c_cm, c_cs, c_ct, c_cmask, c_dl, c_dt, cluster_keys, c_chw


def _evaluate_cluster_arrays(
    c_cm: np.ndarray,
    c_cs: np.ndarray,
    c_ct: np.ndarray,
    c_cmask: np.ndarray,
    c_dl: Dict[str, np.ndarray],
    c_dt: Dict[str, np.ndarray],
    cont_names: Sequence[str],
    disc_tasks: Dict[str, Tuple[str, ...]],
    target_mean: Optional[np.ndarray],
    target_std: Optional[np.ndarray],
    c_chw: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Fast cluster-level summary metrics for point estimate and bootstrap replicates."""
    K = len(cont_names)
    if target_mean is not None and target_std is not None:
        t_m = target_mean.reshape(1, -1)
        t_s = np.clip(target_std.reshape(1, -1), 1e-8, None)
        pm = c_cm * t_s + t_m
        ps = np.clip(c_cs * t_s, 1e-4, None)
        phw = np.clip(c_chw * t_s, 1e-4, None) if c_chw is not None else (_Z_90_PI * ps)
        yt = c_ct * t_s + t_m
    else:
        pm = c_cm
        ps = np.clip(c_cs, 1e-4, None)
        phw = np.clip(c_chw, 1e-4, None) if c_chw is not None else (_Z_90_PI * ps)
        yt = c_ct
        t_s = np.ones((1, K), dtype=np.float64)

    r2s, wp_r2s, rs, nlls, norm_rmses, covs = [], [], [], [], [], []
    out: Dict[str, float] = {}
    for k, cname in enumerate(cont_names):
        mk = c_cmask[:, k]
        if int(np.sum(mk)) == 0:
            out[f"cont_{cname}_r2"] = float("nan")
            out[f"cont_{cname}_rmse"] = float("nan")
            out[f"cont_{cname}_nll"] = float("nan")
            continue
        p_k = pm[mk, k]
        s_k = ps[mk, k]
        hw_k = phw[mk, k]
        y_k = yt[mk, k]
        err = p_k - y_k
        rmse = float(np.sqrt(np.mean(err ** 2)))
        nll = float(np.mean(0.5 * (np.log(2.0 * np.pi * (s_k ** 2)) + (err / s_k) ** 2)))
        cov = float(np.mean(np.abs(err) <= hw_k))
        r2 = _safe_r2(y_k, p_k)
        pr = _safe_pearson_r(p_k, y_k)
        n_rmse = float(np.sqrt(np.mean((c_cm[mk, k] - c_ct[mk, k]) ** 2)))

        out[f"cont_{cname}_r2"] = r2
        out[f"cont_{cname}_rmse"] = rmse
        out[f"cont_{cname}_nll"] = nll

        if len(y_k) >= 2 and np.std(y_k) >= 1e-6:
            if np.isfinite(r2):
                r2s.append(r2)
                if np.std(y_k) >= 0.05 * float(t_s[0, k]):
                    wp_r2s.append(r2)
            if np.isfinite(pr):
                rs.append(pr)
        nlls.append(nll)
        norm_rmses.append(n_rmse)
        covs.append(cov)

    out["macro_r2"] = float(np.mean(r2s)) if r2s else float("nan")
    out["macro_r2_well_posed"] = float(np.mean(wp_r2s)) if wp_r2s else float("nan")
    out["macro_pearson_r"] = float(np.mean(rs)) if rs else float("nan")
    out["macro_gaussian_nll"] = float(np.mean(nlls)) if nlls else float("nan")
    out["macro_norm_rmse"] = float(np.mean(norm_rmses)) if norm_rmses else float("nan")
    out["macro_pi90_coverage"] = float(np.mean(covs)) if covs else float("nan")

    accs, f1s, eces = [], [], []
    for tname in disc_tasks:
        if tname not in c_dl or tname not in c_dt:
            continue
        yt_t = c_dt[tname]
        v = yt_t >= 0
        if int(np.sum(v)) == 0:
            out[f"disc_{tname}_accuracy"] = float("nan")
            out[f"disc_{tname}_macro_f1"] = float("nan")
            out[f"disc_{tname}_ece"] = float("nan")
            continue
        lv = c_dl[tname][v]
        yv = yt_t[v]
        sh = lv - np.max(lv, axis=-1, keepdims=True)
        ex = np.exp(sh)
        pr_t = ex / np.clip(np.sum(ex, axis=-1, keepdims=True), 1e-12, None)
        yp = np.argmax(pr_t, axis=-1)
        acc = float(np.mean(yp == yv))
        f1 = _fast_macro_f1(yv, yp)
        ece = compute_ece(pr_t, yv, n_bins=15)
        out[f"disc_{tname}_accuracy"] = acc
        out[f"disc_{tname}_macro_f1"] = f1
        out[f"disc_{tname}_ece"] = ece
        accs.append(acc)
        f1s.append(f1)
        eces.append(ece)

    out["disc_macro_accuracy"] = float(np.mean(accs)) if accs else float("nan")
    out["disc_macro_f1"] = float(np.mean(f1s)) if f1s else float("nan")
    out["disc_macro_ece"] = float(np.mean(eces)) if eces else float("nan")
    return out


def compute_cluster_robust_probe_metrics(
    predictions: Dict[str, Any],
    targets: Dict[str, Any],
    masks: Union[ArrayLike, Dict[str, ArrayLike]],
    cluster_ids: Sequence[Any],
    dataset_names: Sequence[str],
    cont_names: Sequence[str] = CONTINUOUS_TARGET_NAMES,
    disc_tasks: Dict[str, Tuple[str, ...]] = DISCRETE_TASKS,
    n_bootstrap: int = 1000,
    seed: int = 42,
    target_mean: Optional[ArrayLike] = None,
    target_std: Optional[ArrayLike] = None,
) -> Dict[str, Any]:
    """
    Compute cluster-weighted macro probe metrics + cluster bootstrap 95% CIs grouped
    strictly by canonical `recording_id` (grouping pseudo-FOVs from the same recording/cell).
    Handles single-cluster batches (n_clusters < 2) cleanly by returning NaN CIs.
    """
    cm_raw = predictions.get("cont_mean", predictions.get("pred_mean"))
    cs_raw = predictions.get("cont_std", predictions.get("pred_std"))
    dl_raw = predictions.get("disc_logits", {})
    if cm_raw is None or cs_raw is None:
        raise KeyError("predictions must contain 'cont_mean' and 'cont_std'.")

    ct_raw = targets.get("cont_targets", targets.get("cont"))
    dt_raw = targets.get("disc_targets", targets.get("disc", {}))
    if ct_raw is None:
        raise KeyError("targets must contain 'cont_targets'.")

    cmask_raw = masks["cont_mask"] if isinstance(masks, dict) else masks

    chw_raw = predictions.get("conformal_halfwidth_90")

    cm = _to_numpy(cm_raw).astype(np.float64)
    cs = np.clip(_to_numpy(cs_raw).astype(np.float64), 1e-4, None)
    chw = np.clip(_to_numpy(chw_raw).astype(np.float64), 1e-4, None) if chw_raw is not None else None
    ct = _to_numpy(ct_raw).astype(np.float64)
    cmask = _to_numpy(cmask_raw).astype(bool)
    dl = {t: _to_numpy(v).astype(np.float64) for t, v in dl_raw.items()}
    dt = {t: _to_numpy(v).astype(np.int64).reshape(-1) for t, v in dt_raw.items()}

    t_mean_np = _to_numpy(target_mean).astype(np.float64) if target_mean is not None else None
    t_std_np = _to_numpy(target_std).astype(np.float64) if target_std is not None else None

    M = cm.shape[0]
    if len(cluster_ids) != M or len(dataset_names) != M:
        raise ValueError(
            f"Length mismatch: predictions ({M}), cluster_ids ({len(cluster_ids)}), dataset_names ({len(dataset_names)})."
        )

    canon_ids = [canonicalize_cluster_id(cid) for cid in cluster_ids]
    ds_list = [str(d) for d in dataset_names]
    rng = np.random.default_rng(seed)

    def _eval_scope(scope_indices: np.ndarray) -> Dict[str, Any]:
        c_cm, c_cs, c_ct, c_cmask, c_dl, c_dt, cluster_keys, c_chw = _aggregate_clusters_subset(
            scope_indices, cm, cs, ct, cmask, dl, dt, canon_ids, disc_tasks, chw=chw
        )
        C = len(cluster_keys)
        cont_full = compute_continuous_probe_metrics(
            c_cm,
            c_cs,
            c_ct,
            c_cmask,
            target_mean=t_mean_np,
            target_std=t_std_np,
            target_names=cont_names,
            conformal_halfwidth_90=c_chw,
        )
        disc_full = compute_discrete_probe_metrics(c_dl, c_dt, task_classes=disc_tasks)
        point_flat = _evaluate_cluster_arrays(
            c_cm, c_cs, c_ct, c_cmask, c_dl, c_dt, cont_names, disc_tasks, t_mean_np, t_std_np, c_chw=c_chw
        )

        metric_ci: Dict[str, Dict[str, float]] = {}
        if C < 2 or n_bootstrap <= 0:
            for k_m, val in point_flat.items():
                metric_ci[k_m] = {
                    "value": float(val),
                    "ci_low": float("nan"),
                    "ci_high": float("nan"),
                }
        else:
            boot_vals: Dict[str, List[float]] = {k_m: [] for k_m in point_flat}
            for _ in range(int(n_bootstrap)):
                b_idx = rng.integers(0, C, size=C)
                b_dl = {t: arr[b_idx] for t, arr in c_dl.items()}
                b_dt = {t: arr[b_idx] for t, arr in c_dt.items()}
                res_b = _evaluate_cluster_arrays(
                    c_cm[b_idx],
                    c_cs[b_idx],
                    c_ct[b_idx],
                    c_cmask[b_idx],
                    b_dl,
                    b_dt,
                    cont_names,
                    disc_tasks,
                    t_mean_np,
                    t_std_np,
                    c_chw=(c_chw[b_idx] if c_chw is not None else None),
                )
                for k_m, val in res_b.items():
                    boot_vals[k_m].append(val)
            for k_m, val in point_flat.items():
                lo, hi = _bootstrap_ci(boot_vals[k_m])
                metric_ci[k_m] = {"value": float(val), "ci_low": lo, "ci_high": hi}

        return {
            "n_episodes": int(len(scope_indices)),
            "n_clusters": int(C),
            "cluster_ids": cluster_keys,
            "continuous": cont_full,
            "discrete": disc_full,
            "summary": metric_ci,
        }

    all_idx = np.arange(M, dtype=np.int64)
    overall_res = _eval_scope(all_idx) if M > 0 else {"n_episodes": 0, "n_clusters": 0, "summary": {}}

    per_dataset: Dict[str, Any] = {}
    for ds_name in sorted(set(ds_list)):
        ds_idx = np.asarray([i for i, d in enumerate(ds_list) if d == ds_name], dtype=np.int64)
        per_dataset[ds_name] = _eval_scope(ds_idx)

    return {
        "overall": overall_res,
        "per_dataset": per_dataset,
    }


def _to_4d_pos_and_mask(
    pos: ArrayLike,
    valid_mask: Optional[ArrayLike],
) -> Tuple[np.ndarray, np.ndarray]:
    p = _to_numpy(pos).astype(np.float64)
    if p.ndim == 3:
        p = p[None, ...]  # [1, M, H, 2]
    if p.ndim != 4 or p.shape[-1] != 2:
        raise ValueError(f"Expected positions shape [B, M, H, 2] or [M, H, 2], got {p.shape}.")
    B, M, H, _ = p.shape
    if valid_mask is None:
        m = np.ones((B, M, H), dtype=bool)
    else:
        m_raw = _to_numpy(valid_mask).astype(bool)
        if m_raw.ndim == 2:
            if m_raw.shape == (B, M):
                m = np.broadcast_to(m_raw[:, :, None], (B, M, H)).copy()
            elif B == 1 and m_raw.shape == (M, H):
                m = m_raw[None, ...]
            else:
                raise ValueError(f"Incompatible 2D mask shape {m_raw.shape} for positions {p.shape}.")
        elif m_raw.ndim == 3:
            m = m_raw
        else:
            raise ValueError(f"Expected 2D or 3D valid_mask, got {m_raw.shape}.")
    return p, m


def _jsd_1d_hist(a: np.ndarray, b: np.ndarray, bins: int, value_range: Tuple[float, float]) -> float:
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    lo, hi = float(value_range[0]), float(value_range[1])
    if hi - lo < 1e-6:
        return float("nan")
    ha, _ = np.histogram(np.clip(a, lo, hi), bins=bins, range=(lo, hi))
    hb, _ = np.histogram(np.clip(b, lo, hi), bins=bins, range=(lo, hi))
    return _jsd_2d(ha, hb)


def compute_counterfactual_dreaming_metrics(
    pred_positions: ArrayLike,
    pred_valid_mask: Optional[ArrayLike],
    gt_future_positions: ArrayLike,
    gt_future_valid_mask: ArrayLike,
    geometry: Optional[Geometry2D],
    dt: float = 0.05,
    pred_mode_logits: Optional[ArrayLike] = None,
    gt_mode_probs: Optional[ArrayLike] = None,
    grid_bins: int = 20,
) -> Dict[str, float]:
    """
    Geometry-aware counterfactual cross-condition dreaming evaluation per SPEC.md §2.3:
      - `none`: origin-centered relative displacement occupancy JSD (delta_r_h), net disp/RMSD error.
      - `circular_chamber` / `elliptical_chamber`: chamber-frame 2D occupancy JSD + radial P(r/R) JSD.
      - `channel_walls`: cross-channel y-occupancy JSD + streamwise <v_x> / delta_x_H relative error.
      - `sdf_mask` / `polygon`: domain 2D occupancy JSD.
      - All geometries: speed_ratio_err, trapping_rate_mae, passage_rate_mae, mode_fraction_l1.
    """
    pred_p, pred_m = _to_4d_pos_and_mask(pred_positions, pred_valid_mask)
    gt_p, gt_m = _to_4d_pos_and_mask(gt_future_positions, gt_future_valid_mask)

    B = min(pred_p.shape[0], gt_p.shape[0])
    geom_type = geometry.geom_type if geometry is not None else "none"
    bxy = _to_numpy(geometry.bounds_xy).astype(np.float64) if (geometry is not None and geometry.bounds_xy is not None) else None
    if bxy is None and geometry is not None and geometry.sdf_bounds_xy is not None:
        bxy = _to_numpy(geometry.sdf_bounds_xy).astype(np.float64)
    cax = _to_numpy(geometry.center_axes).astype(np.float64) if (geometry is not None and geometry.center_axes is not None) else None

    pml = _to_numpy(pred_mode_logits).astype(np.float64) if pred_mode_logits is not None else None
    if pml is not None and pml.ndim == 3:
        pml = pml[None, ...]
    gmp = _to_numpy(gt_mode_probs).astype(np.float64) if gt_mode_probs is not None else None
    if gmp is not None and gmp.ndim == 3:
        gmp = gmp[None, ...]

    jsd_primary: List[float] = []
    radial_jsds: List[float] = []
    y_occ_jsds: List[float] = []
    speed_errs: List[float] = []
    vx_errs: List[float] = []
    dx_errs: List[float] = []
    net_disp_errs: List[float] = []
    rmsd_errs: List[float] = []
    trap_maes: List[float] = []
    pass_maes: List[float] = []
    mode_l1s: List[float] = []

    for b in range(B):
        pm_b = pred_m[b]
        gm_b = gt_m[b]
        if not np.any(pm_b) or not np.any(gm_b):
            continue

        pp_b = pred_p[b]
        gp_b = gt_p[b]

        # Step speeds & streamwise velocities
        p_sm = pm_b[:, 1:] & pm_b[:, :-1]
        g_sm = gm_b[:, 1:] & gm_b[:, :-1]
        if not np.any(p_sm) or not np.any(g_sm):
            continue

        p_disp = pp_b[:, 1:, :] - pp_b[:, :-1, :]
        g_disp = gp_b[:, 1:, :] - gp_b[:, :-1, :]
        p_sp = np.linalg.norm(p_disp, axis=-1)[p_sm] / max(dt, 1e-6)
        g_sp = np.linalg.norm(g_disp, axis=-1)[g_sm] / max(dt, 1e-6)
        v_pred = float(np.mean(p_sp))
        v_gt = float(np.mean(g_sp))
        speed_errs.append(abs(v_pred - v_gt) / max(v_gt, 1.0))

        # Match virtual excursion horizon to empirical target active track span L_gt
        # so short camera-transit tracks under fast Poiseuille inflow are compared over identical durations
        gt_spans = []
        for n in range(gp_b.shape[0]):
            idx_g = np.where(gm_b[n])[0]
            if len(idx_g) >= 2:
                gt_spans.append(int(idx_g[-1] - idx_g[0] + 1))
        matched_max_steps = int(round(float(np.median(gt_spans)))) if gt_spans else pp_b.shape[1]

        # Origin-centered relative positions & net displacements per valid trajectory
        def _rel_and_net(
            pos_arr: np.ndarray, m_arr: np.ndarray, cap_steps: Optional[int] = None
        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            rel_pts = []
            nets = []
            dxs = []
            for n in range(pos_arr.shape[0]):
                idx = np.where(m_arr[n])[0]
                if len(idx) < 2:
                    continue
                if cap_steps is not None and cap_steps >= 2:
                    idx = idx[idx <= idx[0] + cap_steps - 1]
                    if len(idx) < 2:
                        continue
                pts = pos_arr[n, idx]
                rel = pts - pts[0:1]
                rel_pts.append(rel)
                nets.append(float(np.linalg.norm(pts[-1] - pts[0])))
                dxs.append(float(pts[-1, 0] - pts[0, 0]))
            if not rel_pts:
                return np.zeros((0, 2)), np.zeros((0,)), np.zeros((0,))
            return np.concatenate(rel_pts, axis=0), np.asarray(nets), np.asarray(dxs)

        p_rel, p_nets, p_dxs = _rel_and_net(pp_b, pm_b, cap_steps=matched_max_steps)
        g_rel, g_nets, g_dxs = _rel_and_net(gp_b, gm_b, cap_steps=None)

        if len(p_nets) > 0 and len(g_nets) > 0:
            net_disp_errs.append(float(abs(np.mean(p_nets) - np.mean(g_nets))))
            rmsd_p = float(np.sqrt(np.mean(p_nets ** 2)))
            rmsd_g = float(np.sqrt(np.mean(g_nets ** 2)))
            rmsd_errs.append(abs(rmsd_p - rmsd_g) / max(rmsd_g, 1.0))

        # Geometry-specific spatial JSD
        p_pts = pp_b[pm_b]
        g_pts = gp_b[gm_b]

        if geom_type == "none":
            if len(p_rel) >= 4 and len(g_rel) >= 4:
                both = np.concatenate([p_rel, g_rel], axis=0)
                lo = np.min(both, axis=0) - 1e-3
                hi = np.max(both, axis=0) + 1e-3
                if np.all(hi - lo >= 1e-6):
                    hp, _, _ = np.histogram2d(p_rel[:, 0], p_rel[:, 1], bins=grid_bins, range=[[lo[0], hi[0]], [lo[1], hi[1]]])
                    hg, _, _ = np.histogram2d(g_rel[:, 0], g_rel[:, 1], bins=grid_bins, range=[[lo[0], hi[0]], [lo[1], hi[1]]])
                    jsd_primary.append(_jsd_2d(hp, hg))

        elif geom_type in ("circular_chamber", "elliptical_chamber") and cax is not None:
            ca_b = cax[min(b, len(cax) - 1)]
            cx, cy, rx, ry = float(ca_b[0]), float(ca_b[1]), max(float(ca_b[2]), 1e-3), max(float(ca_b[3]), 1e-3)
            hp, _, _ = np.histogram2d(
                np.clip(p_pts[:, 0], cx - rx, cx + rx),
                np.clip(p_pts[:, 1], cy - ry, cy + ry),
                bins=grid_bins,
                range=[[cx - rx, cx + rx], [cy - ry, cy + ry]],
            )
            hg, _, _ = np.histogram2d(
                np.clip(g_pts[:, 0], cx - rx, cx + rx),
                np.clip(g_pts[:, 1], cy - ry, cy + ry),
                bins=grid_bins,
                range=[[cx - rx, cx + rx], [cy - ry, cy + ry]],
            )
            jsd_primary.append(_jsd_2d(hp, hg))

            rho_p = np.sqrt(((p_pts[:, 0] - cx) / rx) ** 2 + ((p_pts[:, 1] - cy) / ry) ** 2)
            rho_g = np.sqrt(((g_pts[:, 0] - cx) / rx) ** 2 + ((g_pts[:, 1] - cy) / ry) ** 2)
            radial_jsds.append(_jsd_1d_hist(rho_p, rho_g, bins=grid_bins, value_range=(0.0, 1.05)))

        elif geom_type == "channel_walls" and bxy is not None:
            bx_b = bxy[min(b, len(bxy) - 1)]
            y_min, y_max = float(bx_b[1]), float(bx_b[3])
            y_jsd = _jsd_1d_hist(p_pts[:, 1], g_pts[:, 1], bins=grid_bins, value_range=(y_min, y_max))
            y_occ_jsds.append(y_jsd)
            jsd_primary.append(y_jsd)

            vx_p = float(np.mean(p_disp[..., 0][p_sm] / max(dt, 1e-6)))
            vx_g = float(np.mean(g_disp[..., 0][g_sm] / max(dt, 1e-6)))
            vx_errs.append(abs(vx_p - vx_g) / max(abs(vx_g), 1.0))
            if len(p_dxs) > 0 and len(g_dxs) > 0:
                dx_errs.append(abs(float(np.mean(p_dxs)) - float(np.mean(g_dxs))) / max(abs(float(np.mean(g_dxs))), 1.0))

        else:
            if bxy is not None:
                bx_b = bxy[min(b, len(bxy) - 1)]
                rng2d = [[float(bx_b[0]), float(bx_b[2])], [float(bx_b[1]), float(bx_b[3])]]
            else:
                both = np.concatenate([p_pts, g_pts], axis=0)
                lo = np.min(both, axis=0) - 1e-3
                hi = np.max(both, axis=0) + 1e-3
                rng2d = [[float(lo[0]), float(hi[0])], [float(lo[1]), float(hi[1])]]
            hp, _, _ = np.histogram2d(p_pts[:, 0], p_pts[:, 1], bins=grid_bins, range=rng2d)
            hg, _, _ = np.histogram2d(g_pts[:, 0], g_pts[:, 1], bins=grid_bins, range=rng2d)
            jsd_primary.append(_jsd_2d(hp, hg))

        # Delivery rates (passage & trapping)
        p_tm = np.any(pm_b, axis=-1, keepdims=False)[None, :]
        g_tm = np.any(gm_b, axis=-1, keepdims=False)[None, :]
        bxy_1 = bxy[min(b, len(bxy) - 1) : min(b, len(bxy) - 1) + 1] if bxy is not None else None
        cax_1 = cax[min(b, len(cax) - 1) : min(b, len(cax) - 1) + 1] if cax is not None else None
        p_pass, p_trap = compute_empirical_delivery_rates(
            pp_b[None, ...], pm_b[None, ...], p_tm, geom_type=geom_type, bounds_xy=bxy_1, center_axes=cax_1
        )
        g_pass, g_trap = compute_empirical_delivery_rates(
            gp_b[None, ...], gm_b[None, ...], g_tm, geom_type=geom_type, bounds_xy=bxy_1, center_axes=cax_1
        )
        pass_maes.append(float(abs(p_pass[0] - g_pass[0])))
        trap_maes.append(float(abs(p_trap[0] - g_trap[0])))

        # Mode fraction L1
        if pml is not None and gmp is not None:
            pml_b = pml[min(b, len(pml) - 1)][pm_b]
            gmp_b = gmp[min(b, len(gmp) - 1)][gm_b]
            if len(pml_b) > 0 and len(gmp_b) > 0:
                sh = pml_b - np.max(pml_b, axis=-1, keepdims=True)
                ex = np.exp(sh)
                p_mf = np.mean(ex / np.clip(np.sum(ex, axis=-1, keepdims=True), 1e-12, None), axis=0)
                g_mf = np.mean(gmp_b / np.clip(np.sum(gmp_b, axis=-1, keepdims=True), 1e-9, None), axis=0)
                mode_l1s.append(float(np.sum(np.abs(p_mf - g_mf))))

    def _m(vals: List[float]) -> float:
        finite = [v for v in vals if np.isfinite(v)]
        return float(np.mean(finite)) if finite else float("nan")

    return {
        "geom_type": geom_type,
        "spatial_occupancy_jsd": _m(jsd_primary),
        "radial_pdf_jsd": _m(radial_jsds),
        "cross_channel_y_jsd": _m(y_occ_jsds),
        "speed_ratio_err": _m(speed_errs),
        "streamwise_vx_rel_err": _m(vx_errs),
        "dx_rel_err": _m(dx_errs),
        "net_disp_mae_um": _m(net_disp_errs),
        "rmsd_rel_err": _m(rmsd_errs),
        "passage_rate_mae": _m(pass_maes),
        "trapping_rate_mae": _m(trap_maes),
        "mode_fraction_l1": _m(mode_l1s),
    }


def compute_maze_delivery_metrics(
    sampled_positions: ArrayLike,
    geometry: Geometry2D,
    sampled_mode_logits: Optional[ArrayLike] = None,
    dt: float = 0.05,
) -> Dict[str, Any]:
    """
    Evaluate microfluidic SDF maze delivery metrics from sampled trajectories:
      - `wall_penetration_rate`: fraction of rollout points with SDF < 0
      - `min_sdf_um`: minimum SDF across all rollout points
      - `trapping_rate`: fraction trapped (final 0.5 s net displacement < 5 um or stall prob > 0.5)
      - `overall_arrival_rate`: fraction of trajectories entering any target exit mask
      - `exit_arrival_rates`: per-exit arrival fractions from `geometry.target_exit_masks`
      - `branch_split_ratios`: normalized arrival fractions across exits (e.g. Y-bifurcation split)
    """
    pos_t = sampled_positions if isinstance(sampled_positions, torch.Tensor) else torch.as_tensor(sampled_positions)
    pos_t = pos_t.detach().float()
    if pos_t.ndim == 3:
        pos_t = pos_t.unsqueeze(0)  # [1, M, H, 2]
    elif pos_t.ndim == 5:
        B_p, K_p, M_p, H_p, D_p = pos_t.shape
        pos_t = pos_t.reshape(B_p, K_p * M_p, H_p, D_p)
    elif pos_t.ndim != 4:
        raise ValueError(f"Expected sampled_positions ndim in {{3, 4, 5}}, got shape {tuple(pos_t.shape)}.")

    B, M, H, _ = pos_t.shape
    device = pos_t.device
    geom_dev = geometry.to(device)

    signed_d, _ = query_sdf_and_normal(pos_t, geom_dev)  # [B, M, H, 1]
    sdf_vals = signed_d.squeeze(-1)
    wall_pen_rate = float((sdf_vals < 0.0).float().mean().item())
    min_sdf_um = float(sdf_vals.min().item())

    # Trapping rate: on extended horizons (H >= 200 steps = 10+ s), measure persistent terminal trapping
    # over final 3.0 s (60 steps, excursion < 8.0 um) so transient 1-2 s obstacle-avoidance back-ups
    # are never conflated with permanent immobilization.
    is_extended = H >= 200
    tail_k = min(60 if is_extended else 10, max(H - 1, 0))
    trap_disp_thresh = 8.0 if is_extended else 5.0
    if tail_k > 0:
        net_tail = torch.linalg.norm(pos_t[:, :, -1, :] - pos_t[:, :, -1 - tail_k, :], dim=-1)
    else:
        net_tail = torch.zeros((B, M), device=device)
    is_trapped = net_tail < trap_disp_thresh

    if sampled_mode_logits is not None:
        ml_t = sampled_mode_logits if isinstance(sampled_mode_logits, torch.Tensor) else torch.as_tensor(sampled_mode_logits)
        ml_t = ml_t.detach().float().to(device)
        if ml_t.ndim == 3:
            ml_t = ml_t.unsqueeze(0)
        elif ml_t.ndim == 5:
            ml_t = ml_t.reshape(B, -1, H, ml_t.shape[-1])
        mp_t = F.softmax(ml_t, dim=-1)
        q_start = max(0, H - tail_k) if is_extended else max(0, int(0.75 * H))
        stall_tail = mp_t[:, :, q_start:, 3].mean(dim=-1)
        is_trapped = is_trapped | (stall_tail > 0.5)

    trapping_rate = float(is_trapped.float().mean().item())

    # Transient avoidance rate: intermediate 1.0 s (20-step) dwell (< 4.0 um) followed by > 15.0 um escape
    win_av = min(20, max(H // 4, 1))
    if H > win_av + tail_k + 5:
        mid_end = H - tail_k
        mid_disp = torch.linalg.norm(pos_t[:, :, win_av:mid_end, :] - pos_t[:, :, : mid_end - win_av, :], dim=-1)
        min_mid_vals, min_mid_idx = mid_disp.min(dim=-1)  # [B, M]
        b_ar = torch.arange(B, device=device).view(B, 1).expand(B, M)
        m_ar = torch.arange(M, device=device).view(1, M).expand(B, M)
        dwell_pos = pos_t[b_ar, m_ar, (min_mid_idx + win_av).clamp(max=H - 1)]
        escape_dist = torch.linalg.norm(pos_t[:, :, -1, :] - dwell_pos, dim=-1)
        is_transient_avoid = (~is_trapped) & (min_mid_vals < 4.5) & (escape_dist > 15.0)
        transient_avoidance_rate = float(is_transient_avoid.float().mean().item())
    else:
        transient_avoidance_rate = 0.0

    exit_arrival_rates: Dict[str, float] = {}
    branch_split_ratios: Dict[str, float] = {}

    if geom_dev.target_exit_masks:
        bounds = geom_dev.sdf_bounds_xy if geom_dev.sdf_bounds_xy is not None else geom_dev.bounds_xy
        if bounds is not None:
            bounds = bounds.to(device=device, dtype=pos_t.dtype)
            if bounds.shape[0] == 1 and B > 1:
                bounds = bounds.expand(B, 4)

        any_arrived = torch.zeros((B, M), dtype=torch.bool, device=device)
        raw_counts: Dict[str, float] = {}

        for ex_name, ex_mask in geom_dev.target_exit_masks.items():
            ex_t = ex_mask.to(device=device)
            if ex_t.ndim == 1 and ex_t.numel() == 4:
                ex_box = ex_t.view(1, 4).expand(B, 4).float()
                in_ex = (
                    (pos_t[..., 0] >= ex_box[:, 0:1, None])
                    & (pos_t[..., 0] <= ex_box[:, 2:3, None])
                    & (pos_t[..., 1] >= ex_box[:, 1:2, None])
                    & (pos_t[..., 1] <= ex_box[:, 3:4, None])
                )
            elif ex_t.ndim == 2 and ex_t.shape[-1] == 4:
                ex_box = ex_t.float()
                if ex_box.shape[0] == 1 and B > 1:
                    ex_box = ex_box.expand(B, 4)
                in_ex = (
                    (pos_t[..., 0] >= ex_box[:, 0:1, None])
                    & (pos_t[..., 0] <= ex_box[:, 2:3, None])
                    & (pos_t[..., 1] >= ex_box[:, 1:2, None])
                    & (pos_t[..., 1] <= ex_box[:, 3:4, None])
                )
            else:
                if ex_t.ndim == 2:
                    ex_grid = ex_t.unsqueeze(0).unsqueeze(0).float()
                elif ex_t.ndim == 3:
                    ex_grid = ex_t.unsqueeze(0).float()
                else:
                    ex_grid = ex_t.float()
                if ex_grid.shape[0] == 1 and B > 1:
                    ex_grid = ex_grid.expand(B, -1, -1, -1)
                if bounds is None:
                    raise ValueError("Grid target_exit_masks require sdf_bounds_xy or bounds_xy on Geometry2D.")
                x_min = bounds[:, 0:1]
                y_min = bounds[:, 1:2]
                span_x = (bounds[:, 2:3] - x_min).clamp(min=1e-6)
                span_y = (bounds[:, 3:4] - y_min).clamp(min=1e-6)
                pos_flat = pos_t.reshape(B, M * H, 2)
                gx = 2.0 * (pos_flat[..., 0] - x_min) / span_x - 1.0
                gy = 2.0 * (pos_flat[..., 1] - y_min) / span_y - 1.0
                grid_coords = torch.stack([gx, gy], dim=-1).unsqueeze(1)  # [B, 1, M*H, 2]
                sampled_ex = F.grid_sample(
                    ex_grid, grid_coords, mode="nearest", padding_mode="zeros", align_corners=True
                )
                in_ex = (sampled_ex.squeeze(2).squeeze(1) > 0.5).reshape(B, M, H)

            arrived_ex = in_ex.any(dim=-1)  # [B, M]
            any_arrived |= arrived_ex
            rate_ex = float(arrived_ex.float().mean().item())
            exit_arrival_rates[ex_name] = rate_ex
            raw_counts[ex_name] = float(arrived_ex.float().sum().item())

        overall_arrival_rate = float(any_arrived.float().mean().item())
        total_ex_sum = sum(raw_counts.values())
        for ex_name, cnt in raw_counts.items():
            branch_split_ratios[ex_name] = float(cnt / total_ex_sum) if total_ex_sum > 0.0 else 0.0
    else:
        net_disp = torch.linalg.norm(pos_t[:, :, -1, :] - pos_t[:, :, 0, :], dim=-1)
        overall_arrival_rate = float(((~is_trapped) & (net_disp >= 50.0)).float().mean().item())

    return {
        "wall_penetration_rate": wall_pen_rate,
        "min_sdf_um": min_sdf_um,
        "trapping_rate": trapping_rate,
        "persistent_trapping_rate": trapping_rate,
        "transient_avoidance_rate": transient_avoidance_rate,
        "overall_arrival_rate": overall_arrival_rate,
        "exit_arrival_rates": exit_arrival_rates,
        "branch_split_ratios": branch_split_ratios,
    }


def compute_paired_significance(values_a: Sequence[float], values_b: Sequence[float]) -> Dict[str, float]:
    """Compute paired t-test and Wilcoxon signed-rank p-values across seeds or clusters."""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    valid = np.isfinite(a) & np.isfinite(b)
    a_v = a[valid]
    b_v = b[valid]
    n = int(len(a_v))
    if n < 2:
        return {"n": n, "mean_diff": float("nan"), "t_stat": float("nan"), "t_pvalue": float("nan"), "wilcoxon_pvalue": float("nan")}
    diff = a_v - b_v
    mean_diff = float(np.mean(diff))
    if np.std(diff) < 1e-12:
        return {"n": n, "mean_diff": mean_diff, "t_stat": 0.0, "t_pvalue": 1.0, "wilcoxon_pvalue": 1.0}
    t_res = stats.ttest_rel(a_v, b_v)
    try:
        w_res = stats.wilcoxon(a_v, b_v)
        w_p = float(w_res.pvalue)
    except ValueError:
        w_p = float("nan")
    return {
        "n": n,
        "mean_diff": mean_diff,
        "t_stat": float(t_res.statistic),
        "t_pvalue": float(t_res.pvalue),
        "wilcoxon_pvalue": w_p,
    }
