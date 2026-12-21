"""End-to-end pure-CPU tests for AlgaeProbeStudioEngine, video auto-tracker, and FastAPI sidecar."""

from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np
from fastapi.testclient import TestClient

ENGINE_DIR = Path(__file__).resolve().parent.parent / "python_engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from server import create_app
from studio_core import AlgaeProbeStudioEngine, CargoLoadMapper
from video_tracker import extract_tracks_from_video


def _make_synthetic_microscopy_avi(path: Path, n_frames: int = 36, w: int = 320, h: int = 240) -> Path:
    """Create a synthetic bright-fluorescence swimming microalgae video for pure-CPU tracker testing."""
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, 20.0, (w, h), isColor=True)
    rng = np.random.default_rng(123)
    n_cells = 10
    xy = rng.uniform([40, 40], [w - 40, h - 40], size=(n_cells, 2))
    th = rng.uniform(-np.pi, np.pi, size=(n_cells,))
    for _ in range(n_frames):
        frame = np.full((h, w, 3), 18, dtype=np.uint8)
        for i in range(n_cells):
            cx, cy = int(round(xy[i, 0])), int(round(xy[i, 1]))
            cv2.circle(frame, (cx, cy), 4, (240, 245, 220), -1, lineType=cv2.LINE_AA)
            th[i] += float(rng.normal(0.0, 0.15))
            xy[i, 0] = np.clip(xy[i, 0] + 3.2 * np.cos(th[i]), 12, w - 12)
            xy[i, 1] = np.clip(xy[i, 1] + 3.2 * np.sin(th[i]), 12, h - 12)
        writer.write(frame)
    writer.release()
    return path


def test_video_auto_tracker_cpu(tmp_path: Path) -> None:
    vid_path = _make_synthetic_microscopy_avi(tmp_path / "test_swimmers.avi")
    res = extract_tracks_from_video(
        video_path=vid_path,
        pixel_size_um=0.65,
        cell_diam_um=10.0,
        min_track_frames=8,
    )
    assert res.csv_path.exists()
    assert res.num_tracks >= 6
    assert res.mean_speed_um_s > 15.0
    assert res.preview_png_base64 is not None and res.preview_png_base64.startswith("data:image/png;base64,")


def test_cargo_load_empirical_and_prior_mapping() -> None:
    pts = [(0.0, 60.0), (30.0, 48.0), (60.0, 31.0), (120.0, 14.0)]
    fit = CargoLoadMapper.fit_empirical(pts, cell_diam_um=20.0)
    assert fit["fit_r2"] > 0.94
    m0 = CargoLoadMapper.map_load(0.0, cell_diam_um=20.0, empirical_fit=fit)
    m80 = CargoLoadMapper.map_load(80.0, cell_diam_um=20.0, empirical_fit=fit)
    assert m0["calibration_mode"] == "empirical_fitted"
    assert m80["beta_v"] < m0["beta_v"]
    assert m80["sedimentation_eta"] > m0["sedimentation_eta"]
    assert m80["effective_diam_um"] > 20.0


def test_studio_engine_full_workflow_and_fastapi(tmp_path: Path) -> None:
    app = create_app(storage_dir=tmp_path / "store", idle_timeout_s=5.0)
    client = TestClient(app)

    # 1. Health & Presets
    h_res = client.get("/api/health").json()
    assert h_res["ok"] is True and h_res["checkpoint_exists"] is True

    presets = client.get("/api/presets").json()
    demos = presets["demo_datasets"]
    assert len(demos) >= 8

    # 1b. Verify real published open-access dataset inversion (Barry 2015 JRSI W=370 um, shear=2.5 s^-1)
    d_barry = demos[0]
    if d_barry["id"] == "real_barry2015_shear":
        barry_res = client.post(
            "/api/analyze",
            json={
                "file_path": d_barry["file_path"],
                "species_preset": d_barry["species_preset"],
                "fps": d_barry["fps"],
                "pixel_size_um": d_barry["pixel_size_um"],
            },
        ).json()
        b_env = {r["key"]: r for r in barry_res["environment_probing"]}
        assert b_env["chamber_major_um"]["in_scope"] is False  # Open straight channel!
        assert 330.0 <= b_env["chamber_minor_um"]["mean"] <= 410.0
        assert 2.0 <= b_env["flow_shear_s_inv"]["mean"] <= 3.0

    # 1c. Verify Video Side-by-Side Comparison payload + HTTP 206 byte-range video_stream
    vid_path = _make_synthetic_microscopy_avi(tmp_path / "compare_swimmers.avi", n_frames=28)
    vid_an = client.post(
        "/api/analyze",
        json={"file_path": str(vid_path), "pixel_size_um": 0.65, "fps": 20.0},
    ).json()
    vc = vid_an["video_comparison"]
    assert vc["has_original_video"] is True
    assert len(vc["tracks"]) >= 5
    assert vc["fallback_frames_b64"] is not None and len(vc["fallback_frames_b64"]) >= 10
    stream_res = client.get("/api/video_stream", params={"path": str(vid_path)}, headers={"Range": "bytes=0-511"})
    assert stream_res.status_code == 206
    assert len(stream_res.content) == 512

    # 2. Unanchored vs Control-Anchored Probing + 5x5 Spatial Anomaly Map
    d_haema = demos[1]
    unanch = client.post(
        "/api/analyze",
        json={
            "file_path": d_haema["file_path"],
            "species_preset": "haematococcus_motile",
            "grid_size": 5,
        },
    ).json()
    temp_unanch = next(r for r in unanch["environment_probing"] if r["key"] == "temperature_c")
    assert temp_unanch["in_scope"] is False  # Must abstain on absolute temperature without same-batch control!
    assert len(unanch["spatial_map"]["local_speed_um_s"]) == 5

    anch = client.post(
        "/api/analyze",
        json={
            "file_path": d_haema["file_path"],
            "control_file_path": d_haema["control_file_path"],
            "species_preset": "haematococcus_motile",
        },
    ).json()
    assert anch["reference_anchor"]["control_anchored"] is True

    # 3. Haematococcus New-Batch Coupled LoRA Calibration
    cal = client.post(
        "/api/calibrate",
        json={
            "profile_name": "Haematococcus_TestBatch",
            "file_path": d_haema["control_file_path"],
            "species_preset": "haematococcus_motile",
            "known_temperature_c": 22.0,
            "empirical_cargo_points": [[0.0, 58.0], [40.0, 44.0], [90.0, 22.0]],
            "lora_steps": 12,
        },
    ).json()
    assert cal["lora_adapted_params"] == 6141
    assert cal["empirical_cargo_fit"] is not None

    # 4. Effective Payload Delivery Trade-Off Curve
    deliv = client.post(
        "/api/delivery",
        json={
            "species_preset": "haematococcus_motile",
            "profile_id": cal["profile_id"],
            "channel_height_um": 32.0,
            "stenosis_height_um": 23.0,
            "num_load_points": 7,
            "num_virtual_swimmers": 16,
        },
    ).json()
    assert len(deliv["tradeoff_curve"]) == 7
    assert deliv["optimal_design"]["max_effective_delivery_ng"] > 0.0
    assert deliv["tradeoff_curve"][0]["effective_delivery_ng"] == 0.0

    # 5. Reverse Swimmer Parameter Recommendation
    rec = client.post(
        "/api/recommend",
        json={
            "target_height_um": 22.0,
            "target_width_um": 120.0,
            "species_preset": "haematococcus_motile",
        },
    ).json()
    assert rec["num_combinations_evaluated"] == 48
    assert rec["recommended_thresholds"]["max_safe_cell_diam_um"] > 0.0
    assert "建议筛选微藻裸粒径" in rec["recommendation_text_zh"]

    # 6. Batch Folder Processing
    batch_dir = Path(d_haema["file_path"]).parent
    b_res = client.post(
        "/api/batch_folder",
        json={"folder_path": str(batch_dir), "species_preset": "haematococcus_motile"},
    ).json()
    assert b_res["num_files_processed"] >= 3
    assert Path(b_res["summary_csv_path"]).exists()
    assert Path(b_res["report_markdown_path"]).exists()

    # 7. Idle RAM Auto-Unload
    eng: AlgaeProbeStudioEngine = app.state.engine
    assert eng.is_loaded is True
    eng.last_active_ts -= 1000.0
    assert eng.unload_if_idle(idle_timeout_s=600.0) is True
    assert eng.is_loaded is False
