"""Anti-aliased 20 Hz resampling (Gaussian sigma=0.02s + decimation / PCHIP) & windowing."""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from algae_probe.data.schema import CANONICAL_DT, CANONICAL_FPS, T_MIN, T_TOTAL


def apply_gaussian_antialias(
    xy: np.ndarray,
    raw_fps: float,
    sigma_sec: float = 0.02,
) -> np.ndarray:
    """
    Apply physical-time Gaussian anti-aliasing filter (default sigma=0.02 s) along time axis
    prior to integer decimation for high-rate recordings (>= 100 fps).
    """
    xy_arr = np.asarray(xy, dtype=np.float64)
    if xy_arr.ndim != 2 or xy_arr.shape[1] != 2:
        raise ValueError(f"Expected xy shape [T, 2], got {xy_arr.shape}")
    if len(xy_arr) < 3 or raw_fps <= 0 or sigma_sec <= 0:
        return xy_arr.astype(np.float32)

    sigma_samples = float(sigma_sec) * float(raw_fps)
    if sigma_samples < 1e-3:
        return xy_arr.astype(np.float32)

    smoothed = gaussian_filter1d(xy_arr, sigma=sigma_samples, axis=0, mode="nearest")
    return smoothed.astype(np.float32)


def compute_high_freq_power_ratio(
    xy: np.ndarray,
    dt: float = CANONICAL_DT,
    cutoff_hz: float = 4.5,
) -> float:
    """
    Compute fraction of velocity power spectral density above `cutoff_hz` (up to 1/(2*dt) Nyquist)
    to audit cross-framerate spectral equalization across 10..500 Hz source datasets.
    """
    xy_arr = np.asarray(xy, dtype=np.float64)
    if xy_arr.ndim != 2 or len(xy_arr) < 8:
        return 0.0
    vel = np.diff(xy_arr, axis=0) / max(dt, 1e-6)
    vel = vel - np.mean(vel, axis=0, keepdims=True)
    freqs = np.fft.rfftfreq(len(vel), d=dt)
    psd = np.sum(np.abs(np.fft.rfft(vel, axis=0)) ** 2, axis=-1)
    tot = float(np.sum(psd[freqs > 0.0]))
    if tot <= 1e-12:
        return 0.0
    hi = float(np.sum(psd[freqs >= cutoff_hz]))
    return hi / tot


def resample_state_majority_vote(
    times_raw: np.ndarray,
    states_raw: np.ndarray,
    times_target: np.ndarray,
    half_window_sec: float = 0.5 * CANONICAL_DT,
) -> np.ndarray:
    """
    Resample discrete frame-level state annotations (e.g. Bentley STATE in {0, 1, 2})
    via local nearest-frame majority vote. Missing/invalid states remain -1.
    """
    t_raw = np.asarray(times_raw, dtype=np.float64)
    s_raw = np.asarray(states_raw, dtype=np.int64)
    t_tgt = np.asarray(times_target, dtype=np.float64)

    out = np.full(len(t_tgt), -1, dtype=np.int64)
    if len(t_raw) == 0 or len(t_tgt) == 0:
        return out

    order = np.argsort(t_raw)
    t_raw = t_raw[order]
    s_raw = s_raw[order]

    left_idx = np.searchsorted(t_raw, t_tgt - half_window_sec, side="left")
    right_idx = np.searchsorted(t_raw, t_tgt + half_window_sec, side="right")

    for k in range(len(t_tgt)):
        lo, hi = int(left_idx[k]), int(right_idx[k])
        if lo < hi:
            win = s_raw[lo:hi]
            valid = win[win >= 0]
            if len(valid) > 0:
                vals, counts = np.unique(valid, return_counts=True)
                max_c = counts.max()
                tied = vals[counts == max_c]
                if len(tied) == 1:
                    out[k] = int(tied[0])
                else:
                    # Tie-break by nearest sample inside window
                    nearest_rel = int(np.argmin(np.abs(t_raw[lo:hi] - t_tgt[k])))
                    cand = int(s_raw[lo + nearest_rel])
                    out[k] = cand if cand in tied else int(tied[0])
                continue

        # Fallback: nearest raw sample within one canonical step
        pos = int(np.searchsorted(t_raw, t_tgt[k]))
        candidates = []
        if pos > 0:
            candidates.append(pos - 1)
        if pos < len(t_raw):
            candidates.append(pos)
        if candidates:
            best = min(candidates, key=lambda idx: abs(t_raw[idx] - t_tgt[k]))
            if abs(t_raw[best] - t_tgt[k]) <= CANONICAL_DT * 1.5 and s_raw[best] >= 0:
                out[k] = int(s_raw[best])

    return out


def resample_trajectory(
    times: np.ndarray,
    xy: np.ndarray,
    target_dt: float = CANONICAL_DT,
    raw_fps: Optional[float] = None,
    sigma_sec: float = 0.02,
    state: Optional[np.ndarray] = None,
    post_lowpass_sec: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """
    Resample a 2D trajectory onto a uniform canonical 20 Hz (dt=0.05s) time grid.

    Rules per SPEC §4.2:
    1. High-rate integer decimation (>= 100 fps, e.g. 500, 200, 100 fps):
       MANDATORY Gaussian anti-alias smoothing (sigma=0.02s) before strided decimation.
    2. Native 20 fps (dt ~ 0.05s):
       Sort, verify gaps; if already uniform 0.05s grid, keep 1:1, else PCHIP onto uniform grid.
    3. Non-integer rates (24, 15, 30, 10 fps, etc.):
       MANDATORY scipy.interpolate.PchipInterpolator onto uniform 0.05s grid clamped strictly
       within [t_min, t_max] (zero extrapolation).

    Returns:
        t_out: float32 [T_out] uniform time grid starting at t_min (or 0-shifted? preserves t_min..t_max)
        xy_out: float32 [T_out, 2]
        state_out: int64 [T_out] or None if state is None
    """
    t_arr = np.asarray(times, dtype=np.float64)
    xy_arr = np.asarray(xy, dtype=np.float64)
    if t_arr.ndim != 1 or xy_arr.ndim != 2 or xy_arr.shape[0] != t_arr.shape[0] or xy_arr.shape[1] != 2:
        raise ValueError(f"Shape mismatch: times {t_arr.shape}, xy {xy_arr.shape}")

    if len(t_arr) == 0:
        empty_t = np.zeros(0, dtype=np.float32)
        empty_xy = np.zeros((0, 2), dtype=np.float32)
        empty_s = np.zeros(0, dtype=np.int64) if state is not None else None
        return empty_t, empty_xy, empty_s

    # Filter non-finite rows and sort monotonically
    valid = np.isfinite(t_arr) & np.all(np.isfinite(xy_arr), axis=1)
    t_arr = t_arr[valid]
    xy_arr = xy_arr[valid]
    state_arr = np.asarray(state, dtype=np.int64)[valid] if state is not None else None

    order = np.argsort(t_arr, kind="mergesort")
    t_arr = t_arr[order]
    xy_arr = xy_arr[order]
    if state_arr is not None:
        state_arr = state_arr[order]

    # Deduplicate identical timestamps (keep first occurrence)
    if len(t_arr) > 1:
        keep = np.concatenate([[True], np.diff(t_arr) > 1e-9])
        t_arr = t_arr[keep]
        xy_arr = xy_arr[keep]
        if state_arr is not None:
            state_arr = state_arr[keep]

    if len(t_arr) < 2:
        t_out = t_arr.astype(np.float32)
        xy_out = xy_arr.astype(np.float32)
        s_out = state_arr.astype(np.int64) if state_arr is not None else None
        return t_out, xy_out, s_out

    dts = np.diff(t_arr)
    median_dt = float(np.median(dts))
    inferred_fps = float(raw_fps) if (raw_fps is not None and raw_fps > 0) else (1.0 / max(median_dt, 1e-6))
    target_fps = 1.0 / target_dt

    ratio = inferred_fps / target_fps
    nearest_stride = int(round(ratio))
    is_uniform = bool(np.max(np.abs(dts - median_dt)) <= max(1e-4, 0.05 * median_dt))

    # Case 1: High-rate >= 100 fps integer decimation
    if inferred_fps >= 99.0 and nearest_stride >= 5 and abs(ratio - nearest_stride) < 0.05:
        xy_smooth = apply_gaussian_antialias(xy_arr, raw_fps=inferred_fps, sigma_sec=sigma_sec)
        if is_uniform:
            t_out = t_arr[::nearest_stride].astype(np.float32)
            xy_out = xy_smooth[::nearest_stride].astype(np.float32)
            if post_lowpass_sec > 0.0 and len(xy_out) >= 3:
                xy_out = apply_gaussian_antialias(xy_out, raw_fps=target_fps, sigma_sec=post_lowpass_sec)
            s_out = (
                resample_state_majority_vote(t_arr, state_arr, t_out, half_window_sec=0.5 * target_dt)
                if state_arr is not None
                else None
            )
            return t_out, xy_out, s_out
        else:
            # Non-uniform timestamps despite >=100fps: anti-alias then PCHIP onto strict [t_min, t_max]
            xy_arr = xy_smooth.astype(np.float64)

    # Case 2: Native 20 fps (1:1 if uniform and gap-free)
    if abs(inferred_fps - CANONICAL_FPS) <= 0.25 and is_uniform and abs(median_dt - target_dt) <= 1e-3:
        t_out = t_arr.astype(np.float32)
        xy_out = xy_arr.astype(np.float32)
        if post_lowpass_sec > 0.0 and len(xy_out) >= 3:
            xy_out = apply_gaussian_antialias(xy_out, raw_fps=target_fps, sigma_sec=post_lowpass_sec)
        s_out = state_arr.astype(np.int64) if state_arr is not None else None
        return t_out, xy_out, s_out

    # Case 3: Non-integer rates or non-uniform grids -> MANDATORY PCHIP with [t_min, t_max] clamping
    t_min = float(t_arr[0])
    t_max = float(t_arr[-1])
    span = t_max - t_min
    n_steps = int(np.floor(span / target_dt + 1e-9)) + 1
    if n_steps < 2:
        t_grid = np.array([t_min], dtype=np.float64)
    else:
        t_grid = t_min + np.arange(n_steps, dtype=np.float64) * target_dt
        # Strictly clamp inside [t_min, t_max] to guarantee zero extrapolation
        t_grid = np.clip(t_grid, t_min, t_max)

    pchip_x = PchipInterpolator(t_arr, xy_arr[:, 0], extrapolate=False)
    pchip_y = PchipInterpolator(t_arr, xy_arr[:, 1], extrapolate=False)
    x_interp = pchip_x(t_grid)
    y_interp = pchip_y(t_grid)
    xy_out = np.stack([x_interp, y_interp], axis=-1).astype(np.float32)
    if post_lowpass_sec > 0.0 and len(xy_out) >= 3:
        xy_out = apply_gaussian_antialias(xy_out, raw_fps=target_fps, sigma_sec=post_lowpass_sec)
    t_out = t_grid.astype(np.float32)

    s_out = (
        resample_state_majority_vote(t_arr, state_arr, t_grid, half_window_sec=0.5 * target_dt)
        if state_arr is not None
        else None
    )
    return t_out, xy_out, s_out


def slice_trajectory_windows(
    times: np.ndarray,
    xy: np.ndarray,
    state: Optional[np.ndarray] = None,
    t_total: int = T_TOTAL,
    t_min: int = T_MIN,
    stride: Optional[int] = None,
    pad_short: bool = True,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Slice a resampled 20 Hz trajectory into canonical windows of length `t_total` (140).

    Returns list of tuples:
        (times_win [t_total], xy_win [t_total, 2], mask_win [t_total], state_win [t_total])
    where state_win is -1 where missing or padded.
    """
    t_arr = np.asarray(times, dtype=np.float32)
    xy_arr = np.asarray(xy, dtype=np.float32)
    n_frames = len(t_arr)
    if n_frames < t_min:
        return []

    s_arr = (
        np.asarray(state, dtype=np.int64)
        if state is not None
        else np.full(n_frames, -1, dtype=np.int64)
    )

    step = stride if (stride is not None and stride > 0) else t_total
    windows: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    if n_frames <= t_total:
        if not pad_short and n_frames < t_total:
            return []
        t_pad = np.zeros(t_total, dtype=np.float32)
        xy_pad = np.zeros((t_total, 2), dtype=np.float32)
        m_pad = np.zeros(t_total, dtype=bool)
        s_pad = np.full(t_total, -1, dtype=np.int64)

        t_pad[:n_frames] = t_arr - t_arr[0]
        xy_pad[:n_frames] = xy_arr
        m_pad[:n_frames] = True
        s_pad[:n_frames] = s_arr
        windows.append((t_pad, xy_pad, m_pad, s_pad))
        return windows

    starts = list(range(0, n_frames - t_total + 1, step))
    # Include tail window if remaining frames >= t_min and not covered
    last_end = starts[-1] + t_total if starts else 0
    if pad_short and (n_frames - last_end) >= t_min:
        starts.append(last_end)

    for st in starts:
        en = min(st + t_total, n_frames)
        L = en - st
        if L < t_min:
            continue
        t_pad = np.zeros(t_total, dtype=np.float32)
        xy_pad = np.zeros((t_total, 2), dtype=np.float32)
        m_pad = np.zeros(t_total, dtype=bool)
        s_pad = np.full(t_total, -1, dtype=np.int64)

        t_pad[:L] = t_arr[st:en] - t_arr[st]
        xy_pad[:L] = xy_arr[st:en]
        m_pad[:L] = True
        s_pad[:L] = s_arr[st:en]
        windows.append((t_pad, xy_pad, m_pad, s_pad))

    return windows
