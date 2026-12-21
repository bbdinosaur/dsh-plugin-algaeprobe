"""
Lightweight CPU-friendly microscopy video & TIFF stack auto-tracker for wet-lab laptops.

Key laptop optimizations:
  1. Auto-downscales high-resolution frames (> max_proc_dim, default 720 px) during image
     segmentation, scaling sub-pixel centroids back to true physical micrometers (`pixel_size_um`).
  2. Uses temporal median background subtraction (estimated over <= 32 evenly spaced frames) +
     connected-component intensity-weighted centroids (no GPU vision model required).
  3. Constant-velocity predictive nearest-neighbor / greedy-Hungarian linking with gap-bridging,
     exporting standard TrackMate-compatible CSV and an optional PNG preview overlay.
"""

from __future__ import annotations

import base64
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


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
    fallback_frames_b64: Optional[List[str]] = None
    fallback_frame_indices: Optional[List[int]] = None


def _load_video_frames_gray(
    video_path: Path,
    max_frames: int = 360,
    max_proc_dim: int = 720,
) -> Tuple[np.ndarray, float, int, int, float, Optional[np.ndarray]]:
    """
    Read grayscale frames from .mp4/.avi/.mov/.webm or multi-page .tif/.tiff.
    Returns (frames_gray [F, H_p, W_p], fps, orig_W, orig_H, scale_factor, first_rgb_proc).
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
            gray = cv2.cvtColor(img_s, cv2.COLOR_BGR2GRAY) if img_s.ndim == 3 else img_s
            if gray.dtype != np.uint8:
                g_min, g_max = float(gray.min()), float(gray.max())
                gray = ((gray.astype(np.float32) - g_min) / max(g_max - g_min, 1e-5) * 255.0).astype(np.uint8)
            frames_gray.append(gray)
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
                gray = cv2.cvtColor(frame_s, cv2.COLOR_BGR2GRAY) if frame_s.ndim == 3 else frame_s
                frames_gray.append(gray)
                idx += 1
        finally:
            cap.release()

    if len(frames_gray) < 4:
        raise ValueError(f"Video {video_path.name} contains fewer than 4 readable frames ({len(frames_gray)}).")

    return np.stack(frames_gray, axis=0), fps, orig_w, orig_h, scale, first_bgr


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
    max_displacement_um_per_s: float = 320.0,
) -> ExtractedVideoTracks:
    """
    Automatically detect and link swimming microalgae centroids from a microscopy video
    using pure CPU background subtraction and sub-pixel intensity centroiding.
    """
    import cv2

    vpath = Path(video_path)
    frames, native_fps, orig_w, orig_h, scale, first_bgr = _load_video_frames_gray(
        vpath, max_frames=max_frames, max_proc_dim=max_proc_dim
    )
    fps = float(fps_override) if (fps_override is not None and fps_override > 0) else native_fps
    eff_px_um = float(pixel_size_um) / max(scale, 1e-6)  # um per processed pixel

    # Temporal median background over <= 28 sampled frames (very fast on laptop CPU)
    sample_idx = np.linspace(0, frames.shape[0] - 1, min(28, frames.shape[0]), dtype=int)
    bg = np.median(frames[sample_idx], axis=0).astype(np.float32)

    # Expected cell area in processed pixels
    cell_rad_px = max(1.1, 0.5 * float(cell_diam_um) / max(eff_px_um, 1e-3))
    expected_area = math.pi * (cell_rad_px ** 2)
    min_area_px = min(max(2, int(math.floor(0.10 * expected_area))), 60)
    max_area_px = max(min_area_px + 16, int(math.ceil(9.0 * expected_area)))

    # Decide polarity if imaging_mode == "auto"
    mid_f = frames[frames.shape[0] // 2].astype(np.float32)
    if imaging_mode == "brightfield":
        diff_mode = "dark"
    elif imaging_mode == "fluorescence":
        diff_mode = "bright"
    else:
        pos_tail = float(np.percentile(np.maximum(mid_f - bg, 0.0), 99.5))
        neg_tail = float(np.percentile(np.maximum(bg - mid_f, 0.0), 99.5))
        diff_mode = "bright" if pos_tail >= 1.15 * neg_tail else "abs"

    detections_per_frame: List[np.ndarray] = []
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    for f_idx in range(frames.shape[0]):
        f_f32 = frames[f_idx].astype(np.float32)
        if diff_mode == "dark":
            diff = np.maximum(bg - f_f32, 0.0)
        elif diff_mode == "bright":
            diff = np.maximum(f_f32 - bg, 0.0)
        else:
            diff = np.abs(f_f32 - bg)

        diff_blur = cv2.GaussianBlur(diff, (3, 3), 0.7)
        med = float(np.median(diff_blur))
        mad = float(np.median(np.abs(diff_blur - med))) + 1e-3
        thresh_val = max(6.0, med + 4.5 * 1.4826 * mad)
        fg_mask = (diff_blur >= thresh_val).astype(np.uint8) * 255
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)

        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_mask, connectivity=8)
        cents: List[Tuple[float, float, float]] = []
        for lbl in range(1, n_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < min_area_px or area > max_area_px:
                continue
            x0 = int(stats[lbl, cv2.CC_STAT_LEFT])
            y0 = int(stats[lbl, cv2.CC_STAT_TOP])
            w0 = int(stats[lbl, cv2.CC_STAT_WIDTH])
            h0 = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            sub_lbl = labels[y0 : y0 + h0, x0 : x0 + w0] == lbl
            sub_w = diff_blur[y0 : y0 + h0, x0 : x0 + w0] * sub_lbl
            w_sum = float(sub_w.sum())
            if w_sum <= 1e-5:
                continue
            ys_loc, xs_loc = np.indices((h0, w0), dtype=np.float32)
            cx_proc = x0 + float((sub_w * xs_loc).sum()) / w_sum
            cy_proc = y0 + float((sub_w * ys_loc).sum()) / w_sum
            cents.append((cx_proc * eff_px_um, cy_proc * eff_px_um, w_sum))

        # Keep top-96 brightest cells per frame to avoid debris explosion on noisy videos
        if len(cents) > 96:
            cents.sort(key=lambda item: item[2], reverse=True)
            cents = cents[:96]
        if cents:
            detections_per_frame.append(np.array([[c[0], c[1]] for c in cents], dtype=np.float64))
        else:
            detections_per_frame.append(np.zeros((0, 2), dtype=np.float64))

    # Constant-velocity predictive nearest-neighbor / Hungarian linking with gap <= 2 frames
    dt = 1.0 / max(fps, 1.0)
    max_step_um = max(float(cell_diam_um) * 1.5, float(max_displacement_um_per_s) * dt * 1.35)

    active_tracks: List[Dict[str, Any]] = []
    finished_tracks: List[Dict[str, Any]] = []
    next_tid = 1

    from scipy.optimize import linear_sum_assignment

    for f_idx, dets in enumerate(detections_per_frame):
        t_sec = f_idx * dt
        # Predict active track positions
        still_active: List[Dict[str, Any]] = []
        for trk in active_tracks:
            gap = f_idx - int(trk["last_frame"])
            if gap > 3:
                finished_tracks.append(trk)
            else:
                still_active.append(trk)
        active_tracks = still_active

        if len(active_tracks) > 0 and len(dets) > 0:
            preds = np.zeros((len(active_tracks), 2), dtype=np.float64)
            gates = np.zeros(len(active_tracks), dtype=np.float64)
            for i, trk in enumerate(active_tracks):
                gap = f_idx - int(trk["last_frame"])
                preds[i] = trk["last_xy"] + trk["vel"] * (gap * dt)
                gates[i] = max_step_um * math.sqrt(float(gap))

            dmat = np.linalg.norm(preds[:, None, :] - dets[None, :, :], axis=-1)
            cost = np.where(dmat <= gates[:, None], dmat, 1e6)
            r_ind, c_ind = linear_sum_assignment(cost)
            matched_dets = set()
            for r_i, c_i in zip(r_ind, c_ind):
                if dmat[r_i, c_i] <= gates[r_i]:
                    trk = active_tracks[r_i]
                    dt_link = max((f_idx - int(trk["last_frame"])) * dt, 1e-4)
                    inst_vel = (dets[c_i] - trk["last_xy"]) / dt_link
                    trk["vel"] = 0.55 * trk["vel"] + 0.45 * inst_vel
                    trk["last_xy"] = dets[c_i]
                    trk["last_frame"] = f_idx
                    trk["points"].append((f_idx, t_sec, float(dets[c_i, 0]), float(dets[c_i, 1])))
                    matched_dets.add(int(c_i))

            for c_i in range(len(dets)):
                if c_i not in matched_dets:
                    active_tracks.append(
                        {
                            "id": next_tid,
                            "last_xy": dets[c_i],
                            "vel": np.zeros(2, dtype=np.float64),
                            "last_frame": f_idx,
                            "points": [(f_idx, t_sec, float(dets[c_i, 0]), float(dets[c_i, 1]))],
                        }
                    )
                    next_tid += 1
        elif len(dets) > 0:
            for c_i in range(len(dets)):
                active_tracks.append(
                    {
                        "id": next_tid,
                        "last_xy": dets[c_i],
                        "vel": np.zeros(2, dtype=np.float64),
                        "last_frame": f_idx,
                        "points": [(f_idx, t_sec, float(dets[c_i, 0]), float(dets[c_i, 1]))],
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

    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["TRACK_ID", "FRAME", "POSITION_T", "POSITION_X", "POSITION_Y"])
        for out_idx, trk in enumerate(valid_tracks, start=1):
            pts = trk["points"]
            for fr, ts, xu, yu in pts:
                writer.writerow([out_idx, fr, f"{ts:.5f}", f"{xu:.3f}", f"{yu:.3f}"])
            arr_xy = np.array([[p[2], p[3]] for p in pts], dtype=np.float64)
            arr_t = np.array([p[1] for p in pts], dtype=np.float64)
            dts = np.clip(np.diff(arr_t), 1e-4, None)
            sp = float(np.mean(np.linalg.norm(np.diff(arr_xy, axis=0), axis=-1) / dts))
            dur = float(arr_t[-1] - arr_t[0])
            track_speeds.append(sp)
            track_durs.append(dur)
            if len(raw_frame_tracks) < 72:
                raw_frame_tracks.append(
                    {
                        "track_id": out_idx,
                        "frames": [int(p[0]) for p in pts],
                        "times_s": [float(p[1]) for p in pts],
                        "xy_um": [[float(p[2]), float(p[3])] for p in pts],
                        "xy_px": [[round(float(p[2]) / px_safe, 1), round(float(p[3]) / px_safe, 1)] for p in pts],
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
                        "xy_um": [[round(p[2], 2), round(p[3], 2)] for p in pts[::step]],
                    }
                )

    # Render lightweight PNG overlay preview onto first frame
    preview_b64: Optional[str] = None
    if first_bgr is not None:
        canvas = first_bgr.copy()
        palette = [
            (203, 182, 98),
            (50, 90, 200),
            (143, 157, 42),
            (43, 139, 217),
            (160, 125, 44),
            (122, 89, 109),
        ]
        for idx_t, trk in enumerate(valid_tracks[:40]):
            col = palette[idx_t % len(palette)]
            pts_px = np.array(
                [[int(round(p[2] / eff_px_um)), int(round(p[3] / eff_px_um))] for p in trk["points"]],
                dtype=np.int32,
            )
            if len(pts_px) >= 2:
                cv2.polylines(canvas, [pts_px], isClosed=False, color=col, thickness=2, lineType=cv2.LINE_AA)
                cv2.circle(canvas, tuple(pts_px[-1]), radius=3, color=(255, 255, 255), thickness=-1, lineType=cv2.LINE_AA)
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
        container_fps=float(native_fps),
        frame_width_px=int(orig_w),
        frame_height_px=int(orig_h),
        pixel_size_um=float(pixel_size_um),
        mean_speed_um_s=float(np.mean(track_speeds)) if track_speeds else 0.0,
        median_track_duration_s=float(np.median(track_durs)) if track_durs else 0.0,
        preview_png_base64=preview_b64,
        tracks_preview=tracks_preview,
        raw_frame_tracks=raw_frame_tracks,
        fallback_frames_b64=fallback_frames_b64,
        fallback_frame_indices=fallback_frame_indices,
    )
