"""
Lightweight CPU-friendly microscopy video & TIFF stack auto-tracker for wet-lab laptops.

Key biophysical & computer-vision features:
  1. Max-RGB fluorescence channel extraction for dark-field chlorophyll autofluorescence videos
     (preserving 3.3x red-channel SNR that standard BGR2GRAY discards) + automatic brightness-gain hint.
  2. Automatic burned-in HUD text / timestamp / scale-bar exclusion mask (`176 ms`, `10 µm`, etc.)
     so digital corner characters flipping frame-to-frame never spawn false microalgae detections.
  3. Two-stage Hybrid Spatial-Body + Temporal-LifeGate segmentation:
     - Temporal percentile range gates out immobile glass dust, scratches, and static PDMS walls;
     - Local spatial background subtraction segments the COMPLETE cell body (preventing temporal-median
       hollow-out on trapped/squeezed/slowly-wobbling cells) and measures true cell radius in pixels.
  4. Anti-aliased Gaussian trajectory smoothing (`sigma_t ~ 25 ms`) before velocity differentiation
     so high-speed (100-500 fps) recordings never inflate sub-pixel shot noise into fake swimming speed.
"""

from __future__ import annotations

import base64
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d


@dataclass
class ExtractedVideoTracks:
    """Result container from automatic microscopy video tracking."""

    csv_path: Path
    num_tracks: int
    num_frames_processed: int
    native_fps: float
    container_fps: float
    frame_width_px: int
    frame_height_px: int
    pixel_size_um: float
    mean_speed_um_s: float
    median_track_duration_s: float
    preview_png_base64: Optional[str]
    tracks_preview: List[Dict[str, Any]]
    raw_frame_tracks: List[Dict[str, Any]]
    recommended_brightness_gain: float = 1.0
    fallback_frames_b64: Optional[List[str]] = None
    fallback_frame_indices: Optional[List[int]] = None


def _frame_to_signal_gray(img_bgr_or_gray: np.ndarray) -> np.ndarray:
    """
    Convert BGR/Gray frame to 8-bit intensity while preserving red chlorophyll fluorescence:
    on dark-field frames (median < 32), use max(R, G, B) instead of luminance 0.299*R.
    """
    import cv2

    if img_bgr_or_gray.ndim != 3:
        gray = img_bgr_or_gray
    else:
        # Sample coarse median quickly
        coarse_med = float(np.median(img_bgr_or_gray[::8, ::8]))
        if coarse_med < 32.0:
            gray = np.max(img_bgr_or_gray, axis=2)
        else:
            gray = cv2.cvtColor(img_bgr_or_gray, cv2.COLOR_BGR2GRAY)
    if gray.dtype != np.uint8:
        g_min, g_max = float(gray.min()), float(gray.max())
        gray = ((gray.astype(np.float32) - g_min) / max(g_max - g_min, 1e-5) * 255.0).astype(np.uint8)
    return gray


def _load_video_frames_gray(
    video_path: Path,
    max_frames: int = 360,
    max_proc_dim: int = 720,
) -> Tuple[np.ndarray, float, int, int, float, Optional[np.ndarray]]:
    """
    Read grayscale signal frames from .mp4/.avi/.mov/.webm or multi-page .tif/.tiff.
    Returns (frames_gray [F, H_p, W_p], container_fps, orig_W, orig_H, scale_factor, first_bgr_proc).
    """
    suffix = video_path.suffix.lower()
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "Video auto-tracking requires `opencv-python-headless`. "
            "Install via `pip install opencv-python-headless` or upload a TrackMate CSV/XML."
        ) from exc

    frames_gray: List[np.ndarray] = []
    first_bgr: Optional[np.ndarray] = None
    orig_w, orig_h = 0, 0
    scale = 1.0
    fps = 20.0

    if suffix in (".tif", ".tiff"):
        ok, pages = cv2.imreadmulti(str(video_path), flags=cv2.IMREAD_ANYCOLOR)
        if not ok or not pages:
            raise ValueError(f"Could not read multi-page TIFF stack: {video_path}")
        for idx, img in enumerate(pages[:max_frames]):
            if idx == 0:
                orig_h, orig_w = img.shape[:2]
                max_side = max(orig_w, orig_h)
                if max_side > max_proc_dim:
                    scale = float(max_proc_dim) / float(max_side)
            if scale < 0.999:
                proc_w = max(16, int(round(orig_w * scale)))
                proc_h = max(16, int(round(orig_h * scale)))
                img_s = cv2.resize(img, (proc_w, proc_h), interpolation=cv2.INTER_AREA)
            else:
                img_s = img
            if idx == 0:
                first_bgr = img_s if img_s.ndim == 3 else cv2.cvtColor(img_s, cv2.COLOR_GRAY2BGR)
            frames_gray.append(_frame_to_signal_gray(img_s))
    else:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")
        try:
            raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if math.isfinite(raw_fps) and 1.0 <= raw_fps <= 1000.0:
                fps = raw_fps
            idx = 0
            while idx < max_frames:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break
                if idx == 0:
                    orig_h, orig_w = frame.shape[:2]
                    max_side = max(orig_w, orig_h)
                    if max_side > max_proc_dim:
                        scale = float(max_proc_dim) / float(max_side)
                if scale < 0.999:
                    proc_w = max(16, int(round(orig_w * scale)))
                    proc_h = max(16, int(round(orig_h * scale)))
                    frame_s = cv2.resize(frame, (proc_w, proc_h), interpolation=cv2.INTER_AREA)
                else:
                    frame_s = frame
                if idx == 0:
                    first_bgr = frame_s.copy()
                frames_gray.append(_frame_to_signal_gray(frame_s))
                idx += 1
        finally:
            cap.release()

    if len(frames_gray) < 4:
        raise ValueError(f"Video {video_path.name} contains fewer than 4 readable frames ({len(frames_gray)}).")

    return np.stack(frames_gray, axis=0), fps, orig_w, orig_h, scale, first_bgr


def _build_hud_exclusion_mask(frames_sample: np.ndarray) -> np.ndarray:
    """
    Detect burned-in digital HUD overlays (timestamps like '176 ms', scale bars like '10 µm')
    near top/bottom margins so changing timestamp digits never trigger false cell detections.
    Returns bool mask [H_p, W_p] where True = HUD overlay pixel to exclude.
    """
    import cv2

    _, h_p, w_p = frames_sample.shape
    hud_mask = np.zeros((h_p, w_p), dtype=bool)
    global_med = float(np.median(frames_sample))
    # Only brightfield / gray-background videos have clipped pure-white/black HUD text overlays
    # (or dark-field videos with pure-255 crisp thin strokes in top/bottom 16% margins)
    p98 = np.percentile(frames_sample, 98, axis=0).astype(np.uint8)
    p02 = np.percentile(frames_sample, 2, axis=0).astype(np.uint8)

    k_tophat = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    thin_bright = cv2.morphologyEx(p98, cv2.MORPH_TOPHAT, k_tophat)
    thin_dark = cv2.morphologyEx(255 - p02, cv2.MORPH_TOPHAT, k_tophat)

    # Clipped digital white text strokes (e.g. '176 ms', '10 µm') or pure-black text strokes
    cand_strokes = ((p98 >= 242) & (thin_bright >= 48)) | (
        (global_med > 170.0) & (p02 <= 12) & (thin_dark >= 48)
    )

    margin_mask = np.zeros((h_p, w_p), dtype=bool)
    top_h = max(18, int(round(0.16 * h_p)))
    bot_h = max(20, int(round(0.19 * h_p)))
    margin_mask[:top_h, :] = True
    margin_mask[h_p - bot_h :, :] = True

    hud_raw = (cand_strokes & margin_mask).astype(np.uint8) * 255
    if np.any(hud_raw):
        # Connect neighboring characters in a word ('176 ms') and dilate safety halo
        k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (19, 9))
        k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
        hud_closed = cv2.morphologyEx(hud_raw, cv2.MORPH_CLOSE, k_close)
        n_cc, cc_lbl, cc_stats, _ = cv2.connectedComponentsWithStats(hud_closed, connectivity=8)
        valid_hud = np.zeros((h_p, w_p), dtype=np.uint8)
        for idx_c in range(1, n_cc):
            area_c = int(cc_stats[idx_c, cv2.CC_STAT_AREA])
            w_c = int(cc_stats[idx_c, cv2.CC_STAT_WIDTH])
            h_c = int(cc_stats[idx_c, cv2.CC_STAT_HEIGHT])
            # HUD words/scale bars are horizontally elongated or compact corner stamps
            if area_c >= 14 and w_c >= 10 and h_c <= int(0.16 * h_p):
                valid_hud[cc_lbl == idx_c] = 255
        if np.any(valid_hud):
            hud_mask = cv2.dilate(valid_hud, k_dil) > 0
    return hud_mask


def extract_tracks_from_video(
    video_path: Path | str,
    output_csv_path: Optional[Path | str] = None,
    pixel_size_um: float = 0.65,
    fps_override: Optional[float] = None,
    cell_diam_um: float = 10.0,
    imaging_mode: str = "auto",  # "auto" | "brightfield" | "fluorescence"
    max_frames: int = 360,
    max_proc_dim: int = 720,
    min_track_frames: int = 8,
    max_displacement_um_per_s: float = 950.0,
) -> ExtractedVideoTracks:
    """
    Automatically detect and link swimming microalgae centroids & cell-body radii from a
    microscopy video on pure CPU without HUD-timestamp false positives or stalled-cell hollow-out.
    """
    import cv2

    vpath = Path(video_path)
    frames, container_fps, orig_w, orig_h, scale, first_bgr = _load_video_frames_gray(
        vpath, max_frames=max_frames, max_proc_dim=max_proc_dim
    )
    fps = float(fps_override) if (fps_override is not None and fps_override > 0) else container_fps
    eff_px_um = float(pixel_size_um) / max(scale, 1e-6)  # um per processed pixel

    sample_idx = np.linspace(0, frames.shape[0] - 1, min(32, frames.shape[0]), dtype=int)
    frames_sub = frames[sample_idx]
    global_med = float(np.median(frames_sub))
    global_p995 = float(np.percentile(frames_sub, 99.5))

    # Recommend display brightness boost for dim raw fluorescence recordings (e.g. ScienceDB dark-field)
    rec_gain = 1.0
    if global_med < 18.0 and global_p995 < 85.0:
        rec_gain = round(min(5.0, max(2.2, 175.0 / max(global_p995, 12.0))), 1)

    # 1. Build HUD timestamp / scale-bar exclusion mask
    hud_mask = _build_hud_exclusion_mask(frames_sub)
    valid_fov_mask = ~hud_mask

    # 2. Expected cell radius & area bounds in processed pixels
    cell_rad_px = max(1.5, 0.5 * float(cell_diam_um) / max(eff_px_um, 1e-3))
    expected_area = math.pi * (cell_rad_px ** 2)
    min_area_px = max(4, int(round(min(0.16 * expected_area, 120.0))))
    max_area_px = max(min_area_px + 40, int(round(8.5 * expected_area)))

    # 3. Temporal Life-Gate: full temporal max-min across frames catches even 1-frame fast microfluidic
    #    fly-by swimmers while permanently rejecting immobile glass dust specks and static walls.
    temp_max = np.max(frames, axis=0).astype(np.float32)
    temp_min = np.min(frames, axis=0).astype(np.float32)
    temp_span = cv2.GaussianBlur(temp_max - temp_min, (5, 5), 1.0)
    span_vals = temp_span[valid_fov_mask] if np.any(valid_fov_mask) else temp_span.ravel()
    span_med = float(np.median(span_vals))
    span_mad = float(np.median(np.abs(span_vals - span_med))) + 1e-3
    life_thresh = max(3.2 if global_med < 35.0 else 7.5, span_med + 4.2 * 1.4826 * span_mad)
    life_raw = ((temp_span >= life_thresh) & valid_fov_mask).astype(np.uint8) * 255
    dil_r = max(5, int(round(min(cell_rad_px * 0.85, 36.0))))
    k_life = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dil_r + 1, 2 * dil_r + 1))
    life_gate = (cv2.dilate(life_raw, k_life) > 0) & valid_fov_mask

    # 4. Determine contrast polarity relative to smooth spatial illumination background
    bg_sigma = max(12.0, min(90.0, 2.2 * cell_rad_px))
    mid_f = frames[frames.shape[0] // 2].astype(np.float32)
    mid_spatial_bg = cv2.GaussianBlur(mid_f, (0, 0), bg_sigma)
    if imaging_mode == "brightfield":
        polarity = "dark"
    elif imaging_mode == "fluorescence" or global_med < 35.0:
        polarity = "bright"
    else:
        act_sel = life_gate if np.any(life_gate) else valid_fov_mask
        pos_p = float(np.percentile(np.maximum((mid_f - mid_spatial_bg)[act_sel], 0.0), 98.5))
        neg_p = float(np.percentile(np.maximum((mid_spatial_bg - mid_f)[act_sel], 0.0), 98.5))
        polarity = "bright" if pos_p >= 0.95 * neg_p else "dark"

    # Morphological opening kernel sized to erase thin 1-2 px noise/text while preserving round cells
    open_d = 5 if cell_rad_px >= 9.0 else 3
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_d, open_d))
    k_fill = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, min(15, int(round(cell_rad_px * 0.5)))), max(3, min(15, int(round(cell_rad_px * 0.5))))))

    # Store detections per frame: array of [x_um, y_um, rad_orig_px]
    detections_per_frame: List[np.ndarray] = []

    for f_idx in range(frames.shape[0]):
        f_f32 = frames[f_idx].astype(np.float32)
        sp_bg = cv2.GaussianBlur(f_f32, (0, 0), bg_sigma)
        if polarity == "bright":
            fg = np.maximum(f_f32 - sp_bg, 0.0)
        else:
            fg = np.maximum(sp_bg - f_f32, 0.0)

        fg_blur = cv2.GaussianBlur(fg, (3, 3), 0.8)
        fov_vals = fg_blur[valid_fov_mask] if np.any(valid_fov_mask) else fg_blur.ravel()
        med = float(np.median(fov_vals))
        mad = float(np.median(np.abs(fov_vals - med))) + 1e-3
        # Adaptive threshold separating whole cell body from illumination background
        thr = max(2.6 if global_med < 35.0 else 12.0, med + 4.8 * 1.4826 * mad)

        mask_u8 = ((fg_blur >= thr) & valid_fov_mask).astype(np.uint8) * 255
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, k_open)
        if cell_rad_px >= 8.0:
            # Fill dark internal organelles inside bright phase-halo cells so centroid sits dead-center!
            mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, k_fill)

        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
        cents: List[Tuple[float, float, float, float]] = []
        for lbl in range(1, n_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < min_area_px or area > max_area_px:
                continue
            x0 = int(stats[lbl, cv2.CC_STAT_LEFT])
            y0 = int(stats[lbl, cv2.CC_STAT_TOP])
            w0 = int(stats[lbl, cv2.CC_STAT_WIDTH])
            h0 = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            # Reject extreme hair-like scratches / aspect-ratio > 4.2 artifacts
            aspect = float(max(w0, h0)) / max(1.0, float(min(w0, h0)))
            if aspect > 4.2:
                continue

            sub_lbl = labels[y0 : y0 + h0, x0 : x0 + w0] == lbl
            # Require overlap with Temporal Life-Gate (eliminates static dirt specks on glass)
            if np.any(life_gate) and not np.any(life_gate[y0 : y0 + h0, x0 : x0 + w0][sub_lbl]):
                continue

            # Compute geometric + clamped-contrast centroid of the WHOLE filled cell mask
            # (clamping fg_blur avoids asymmetrical phase-halo hot-spots pulling centroid off-center)
            sub_fg = np.minimum(fg_blur[y0 : y0 + h0, x0 : x0 + w0], thr * 2.5) * sub_lbl
            w_sum = float(sub_fg.sum())
            if w_sum <= 1e-5:
                continue
            ys_loc, xs_loc = np.indices((h0, w0), dtype=np.float32)
            cx_proc = x0 + float((sub_fg * xs_loc).sum()) / w_sum
            cy_proc = y0 + float((sub_fg * ys_loc).sum()) / w_sum
            equiv_rad_orig_px = math.sqrt(float(area) / math.pi) / max(scale, 1e-6)
            cents.append((cx_proc * eff_px_um, cy_proc * eff_px_um, equiv_rad_orig_px, w_sum))

        if len(cents) > 96:
            cents.sort(key=lambda item: item[3], reverse=True)
            cents = cents[:96]
        if cents:
            detections_per_frame.append(np.array([[c[0], c[1], c[2]] for c in cents], dtype=np.float64))
        else:
            detections_per_frame.append(np.zeros((0, 3), dtype=np.float64))

    # 5. Constant-velocity predictive Hungarian linking with gap <= 3 frames
    dt = 1.0 / max(fps, 1.0)
    max_step_um = max(float(cell_diam_um) * 1.6, float(max_displacement_um_per_s) * dt * 1.45)

    active_tracks: List[Dict[str, Any]] = []
    finished_tracks: List[Dict[str, Any]] = []
    next_tid = 1

    from scipy.optimize import linear_sum_assignment

    for f_idx, dets in enumerate(detections_per_frame):
        t_sec = f_idx * dt
        still_active: List[Dict[str, Any]] = []
        for trk in active_tracks:
            if f_idx - int(trk["last_frame"]) > 3:
                finished_tracks.append(trk)
            else:
                still_active.append(trk)
        active_tracks = still_active

        det_xy = dets[:, :2] if len(dets) > 0 else np.zeros((0, 2), dtype=np.float64)
        if len(active_tracks) > 0 and len(dets) > 0:
            preds = np.zeros((len(active_tracks), 2), dtype=np.float64)
            gates = np.zeros(len(active_tracks), dtype=np.float64)
            for i, trk in enumerate(active_tracks):
                gap = f_idx - int(trk["last_frame"])
                preds[i] = trk["last_xy"] + trk["vel"] * (gap * dt)
                gates[i] = max_step_um * math.sqrt(float(gap))

            dmat = np.linalg.norm(preds[:, None, :] - det_xy[None, :, :], axis=-1)
            cost = np.where(dmat <= gates[:, None], dmat, 1e6)
            r_ind, c_ind = linear_sum_assignment(cost)
            matched_dets = set()
            for r_i, c_i in zip(r_ind, c_ind):
                if dmat[r_i, c_i] <= gates[r_i]:
                    trk = active_tracks[r_i]
                    dt_link = max((f_idx - int(trk["last_frame"])) * dt, 1e-4)
                    inst_vel = (det_xy[c_i] - trk["last_xy"]) / dt_link
                    trk["vel"] = 0.65 * trk["vel"] + 0.35 * inst_vel
                    trk["last_xy"] = det_xy[c_i]
                    trk["last_frame"] = f_idx
                    trk["points"].append((f_idx, t_sec, float(dets[c_i, 0]), float(dets[c_i, 1]), float(dets[c_i, 2])))
                    matched_dets.add(int(c_i))

            for c_i in range(len(dets)):
                if c_i not in matched_dets:
                    active_tracks.append(
                        {
                            "id": next_tid,
                            "last_xy": det_xy[c_i],
                            "vel": np.zeros(2, dtype=np.float64),
                            "last_frame": f_idx,
                            "points": [(f_idx, t_sec, float(dets[c_i, 0]), float(dets[c_i, 1]), float(dets[c_i, 2]))],
                        }
                    )
                    next_tid += 1
        elif len(dets) > 0:
            for c_i in range(len(dets)):
                active_tracks.append(
                    {
                        "id": next_tid,
                        "last_xy": det_xy[c_i],
                        "vel": np.zeros(2, dtype=np.float64),
                        "last_frame": f_idx,
                        "points": [(f_idx, t_sec, float(dets[c_i, 0]), float(dets[c_i, 1]), float(dets[c_i, 2]))],
                    }
                )
                next_tid += 1

    finished_tracks.extend(active_tracks)
    valid_tracks = [t for t in finished_tracks if len(t["points"]) >= min_track_frames]
    valid_tracks.sort(key=lambda t: len(t["points"]), reverse=True)

    out_csv = Path(output_csv_path) if output_csv_path is not None else vpath.with_suffix(".tracks.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    track_speeds: List[float] = []
    track_durs: List[float] = []
    tracks_preview: List[Dict[str, Any]] = []
    raw_frame_tracks: List[Dict[str, Any]] = []
    px_safe = max(float(pixel_size_um), 1e-6)

    # Anti-aliasing Gaussian smoothing kernel width in frames (~25 ms physical window)
    # Prevents high-fps (100-500 Hz) sub-pixel camera noise from inflating speed of stalled cells!
    smooth_sigma_frames = max(0.0, 0.025 * fps) if fps > 35.0 else 0.65

    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["TRACK_ID", "FRAME", "POSITION_T", "POSITION_X", "POSITION_Y"])
        for out_idx, trk in enumerate(valid_tracks, start=1):
            pts = trk["points"]
            arr_xy = np.array([[p[2], p[3]] for p in pts], dtype=np.float64)
            arr_t = np.array([p[1] for p in pts], dtype=np.float64)
            arr_r = np.array([p[4] for p in pts], dtype=np.float64)
            if len(arr_xy) >= 5 and smooth_sigma_frames > 0.25:
                arr_xy[:, 0] = gaussian_filter1d(arr_xy[:, 0], sigma=smooth_sigma_frames, mode="nearest")
                arr_xy[:, 1] = gaussian_filter1d(arr_xy[:, 1], sigma=smooth_sigma_frames, mode="nearest")

            med_rad_px = round(float(np.median(arr_r)), 1)
            for k, (fr, ts, _, _, _) in enumerate(pts):
                writer.writerow([out_idx, fr, f"{ts:.5f}", f"{arr_xy[k, 0]:.3f}", f"{arr_xy[k, 1]:.3f}"])

            dts = np.clip(np.diff(arr_t), 1e-4, None)
            sp = float(np.mean(np.linalg.norm(np.diff(arr_xy, axis=0), axis=-1) / dts))
            dur = float(arr_t[-1] - arr_t[0])
            track_speeds.append(sp)
            track_durs.append(dur)
            if len(raw_frame_tracks) < 72:
                raw_frame_tracks.append(
                    {
                        "track_id": out_idx,
                        "radius_px": med_rad_px,
                        "frames": [int(p[0]) for p in pts],
                        "times_s": [float(p[1]) for p in pts],
                        "xy_um": [[round(float(arr_xy[k, 0]), 3), round(float(arr_xy[k, 1]), 3)] for k in range(len(pts))],
                        "xy_px": [
                            [round(float(arr_xy[k, 0]) / px_safe, 1), round(float(arr_xy[k, 1]) / px_safe, 1)]
                            for k in range(len(pts))
                        ],
                    }
                )
            if len(tracks_preview) < 32:
                step = max(1, len(pts) // 60)
                tracks_preview.append(
                    {
                        "track_id": out_idx,
                        "n_frames": len(pts),
                        "duration_s": round(dur, 2),
                        "mean_speed_um_s": round(sp, 2),
                        "xy_um": [[round(float(arr_xy[k, 0]), 2), round(float(arr_xy[k, 1]), 2)] for k in range(0, len(pts), step)],
                    }
                )

    # Render lightweight PNG overlay preview onto first frame (applying rec_gain if dim fluorescence)
    preview_b64: Optional[str] = None
    if first_bgr is not None:
        canvas = first_bgr.copy()
        if rec_gain > 1.2:
            canvas = np.clip(canvas.astype(np.float32) * rec_gain, 0, 255).astype(np.uint8)
        palette = [
            (248, 189, 56),
            (60, 146, 251),
            (153, 211, 52),
            (94, 63, 244),
            (160, 125, 44),
            (122, 89, 109),
        ]
        for idx_t, rtrk in enumerate(raw_frame_tracks[:40]):
            col = palette[idx_t % len(palette)]
            pts_px = np.array(
                [[int(round(xy[0] * scale)), int(round(xy[1] * scale))] for xy in rtrk["xy_px"]],
                dtype=np.int32,
            )
            if len(pts_px) >= 2:
                cv2.polylines(canvas, [pts_px], isClosed=False, color=col, thickness=2, lineType=cv2.LINE_AA)
                rad_draw = max(4, int(round(rtrk["radius_px"] * scale)))
                cv2.circle(canvas, tuple(pts_px[-1]), radius=rad_draw, color=col, thickness=2, lineType=cv2.LINE_AA)
        ok_enc, buf = cv2.imencode(".png", canvas)
        if ok_enc:
            preview_b64 = "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

    # For non-HTML5 video containers (.avi / .tif / .tiff), export compact JPEG frames for browser dual-player
    fallback_frames_b64: Optional[List[str]] = None
    fallback_frame_indices: Optional[List[int]] = None
    if vpath.suffix.lower() in (".avi", ".tif", ".tiff"):
        n_f = int(frames.shape[0])
        step_fb = max(1, math.ceil(n_f / 72))
        fb_idxs = list(range(0, n_f, step_fb))
        fb_imgs: List[str] = []
        for fi in fb_idxs:
            g_im = frames[fi]
            if rec_gain > 1.2:
                g_im = np.clip(g_im.astype(np.float32) * rec_gain, 0, 255).astype(np.uint8)
            gh, gw = g_im.shape[:2]
            if gw > 480:
                nh = max(16, int(round(gh * (480.0 / gw))))
                g_im = cv2.resize(g_im, (480, nh), interpolation=cv2.INTER_AREA)
            ok_j, buf_j = cv2.imencode(".jpg", g_im, [int(cv2.IMWRITE_JPEG_QUALITY), 74])
            if ok_j:
                fb_imgs.append("data:image/jpeg;base64," + base64.b64encode(buf_j.tobytes()).decode("ascii"))
        if len(fb_imgs) == len(fb_idxs):
            fallback_frames_b64 = fb_imgs
            fallback_frame_indices = fb_idxs

    return ExtractedVideoTracks(
        csv_path=out_csv,
        num_tracks=len(valid_tracks),
        num_frames_processed=int(frames.shape[0]),
        native_fps=float(fps),
        container_fps=float(container_fps),
        frame_width_px=int(orig_w),
        frame_height_px=int(orig_h),
        pixel_size_um=float(pixel_size_um),
        mean_speed_um_s=float(np.mean(track_speeds)) if track_speeds else 0.0,
        median_track_duration_s=float(np.median(track_durs)) if track_durs else 0.0,
        preview_png_base64=preview_b64,
        tracks_preview=tracks_preview,
        raw_frame_tracks=raw_frame_tracks,
        recommended_brightness_gain=rec_gain,
        fallback_frames_b64=fallback_frames_b64,
        fallback_frame_indices=fallback_frame_indices,
    )
