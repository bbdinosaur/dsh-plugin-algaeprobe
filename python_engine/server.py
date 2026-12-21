"""
FastAPI local sidecar server for AlgaeProbe Studio (DeepSeek Harness Plugin + Standalone Mode).

Features:
  - Lazy PyTorch loading + automatic 10-minute idle RAM unload (`0%` idle CPU on light laptops).
  - Multipart drag-and-drop file upload (`/api/upload`) for .mp4/.avi/.tif/.csv/.xml.
  - Full JSON API for probing, spatial anomaly maps, batch LoRA calibration, cargo delivery
    trade-off curves, reverse parameter recommendation, and batch folder processing.
  - Serves standalone cross-platform web UI at `/` for laptops without DeepSeek Harness.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from studio_core import AlgaeProbeStudioEngine
from video_tracker import extract_tracks_from_video


class AnalyzeRequest(BaseModel):
    file_path: str
    control_file_path: Optional[str] = None
    video_file_path: Optional[str] = None
    profile_id: Optional[str] = None
    species_preset: str = "chlamydomonas_wt"
    fps: float = 20.0
    pixel_size_um: float = 1.0
    cell_diam_um: Optional[float] = None
    cargo_load_pg: float = 0.0
    known_width_um: Optional[float] = None
    known_major_um: Optional[float] = None
    grid_size: int = 5


class CalibrateRequest(BaseModel):
    profile_name: str
    file_path: str
    species_preset: str = "haematococcus_motile"
    fps: float = 20.0
    pixel_size_um: float = 1.0
    cell_diam_um: Optional[float] = None
    known_height_um: Optional[float] = None
    known_width_um: Optional[float] = None
    known_major_um: Optional[float] = None
    known_shear_s_inv: Optional[float] = 0.0
    known_temperature_c: Optional[float] = 22.0
    empirical_cargo_points: Optional[List[Tuple[float, float]]] = None
    lora_steps: int = 25


class DeliveryRequest(BaseModel):
    species_preset: str = "chlamydomonas_wt"
    profile_id: Optional[str] = None
    source_file_path: Optional[str] = None
    cell_diam_um: Optional[float] = None
    base_speed_um_s: Optional[float] = None
    injected_cell_count: int = 10000
    max_cargo_load_pg: Optional[float] = None
    num_load_points: int = 9
    empirical_cargo_points: Optional[List[Tuple[float, float]]] = None
    chip_template: str = "straight_stenosis"
    channel_height_um: float = 22.0
    stenosis_height_um: Optional[float] = 15.0
    channel_width_um: float = 120.0
    flow_shear_s_inv: float = 0.0
    temperature_c: float = 22.0
    optical_mode: str = "single_led"
    viscosity_ratio: float = 1.0
    horizon_s: float = 20.0
    num_virtual_swimmers: int = 24


class RecommendRequest(BaseModel):
    target_height_um: float = 20.0
    target_width_um: float = 100.0
    target_shear_s_inv: float = 0.5
    target_temperature_c: float = 22.0
    chip_template: str = "straight_stenosis"
    optical_mode: str = "single_led"
    species_preset: str = "haematococcus_motile"
    viscosity_ratio: float = 1.0
    injected_cell_count: int = 10000
    diam_candidates_um: Optional[List[float]] = None
    speed_candidates_um_s: Optional[List[float]] = None
    cargo_candidates_pg: Optional[List[float]] = None


class BatchFolderRequest(BaseModel):
    folder_path: str
    control_file_name: Optional[str] = None
    species_preset: str = "haematococcus_motile"
    profile_id: Optional[str] = None
    fps: float = 20.0
    pixel_size_um: float = 1.0
    cell_diam_um: Optional[float] = None


class ExtractVideoRequest(BaseModel):
    video_path: str
    output_csv_path: Optional[str] = None
    pixel_size_um: float = 0.65
    fps_override: Optional[float] = None
    cell_diam_um: float = 10.0
    imaging_mode: str = "auto"


def create_app(
    storage_dir: Optional[Path | str] = None,
    idle_timeout_s: float = 600.0,
) -> FastAPI:
    engine = AlgaeProbeStudioEngine(storage_dir=storage_dir)
    repo_root = Path(__file__).resolve().parent.parent
    standalone_html = repo_root / "standalone" / "index.html"

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI):
        async def _idle_watcher():
            while True:
                await asyncio.sleep(60.0)
                engine.unload_if_idle(idle_timeout_s=idle_timeout_s)

        task = asyncio.create_task(_idle_watcher())
        try:
            yield
        finally:
            task.cancel()

    app = FastAPI(
        title="AlgaeProbe Studio Sidecar API",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.engine = engine

    @app.get("/api/health")
    def health() -> Dict[str, Any]:
        return {
            "ok": True,
            "engine_loaded": engine.is_loaded,
            "active_profile_id": engine._active_profile_id,
            "idle_seconds": round(time.time() - engine.last_active_ts, 1),
            "checkpoint_exists": engine.checkpoint_path.exists(),
        }

    @app.get("/api/presets")
    def get_presets() -> Dict[str, Any]:
        return engine.list_presets_and_profiles()

    @app.post("/api/upload")
    async def upload_file(file: UploadFile = File(...)) -> Dict[str, Any]:
        if not file.filename:
            raise HTTPException(status_code=400, detail="Missing filename.")
        safe_name = f"{int(time.time() * 1000)}_{Path(file.filename).name}"
        dest = engine.uploads_dir / safe_name
        with open(dest, "wb") as out_f:
            shutil.copyfileobj(file.file, out_f)
        return {
            "ok": True,
            "file_name": file.filename,
            "saved_path": str(dest),
            "size_bytes": dest.stat().st_size,
        }

    @app.post("/api/extract_video")
    def api_extract_video(req: ExtractVideoRequest) -> Dict[str, Any]:
        try:
            engine.touch()
            vt = extract_tracks_from_video(
                video_path=req.video_path,
                output_csv_path=req.output_csv_path,
                pixel_size_um=req.pixel_size_um,
                fps_override=req.fps_override,
                cell_diam_um=req.cell_diam_um,
                imaging_mode=req.imaging_mode,
            )
            return {
                "csv_path": str(vt.csv_path),
                "num_tracks": vt.num_tracks,
                "num_frames_processed": vt.num_frames_processed,
                "native_fps": round(vt.native_fps, 2),
                "resolution_px": [vt.frame_width_px, vt.frame_height_px],
                "mean_speed_um_s": round(vt.mean_speed_um_s, 2),
                "median_track_duration_s": round(vt.median_track_duration_s, 2),
                "preview_png_base64": vt.preview_png_base64,
                "tracks_preview": vt.tracks_preview,
            }
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/analyze")
    def api_analyze(req: AnalyzeRequest) -> Dict[str, Any]:
        try:
            return engine.analyze_sample(**req.model_dump())
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/calibrate")
    def api_calibrate(req: CalibrateRequest) -> Dict[str, Any]:
        try:
            return engine.calibrate_batch(**req.model_dump())
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/delivery")
    def api_delivery(req: DeliveryRequest) -> Dict[str, Any]:
        try:
            return engine.predict_cargo_delivery(**req.model_dump())
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/recommend")
    def api_recommend(req: RecommendRequest) -> Dict[str, Any]:
        try:
            return engine.recommend_swimmer_params(**req.model_dump())
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/batch_folder")
    def api_batch_folder(req: BatchFolderRequest) -> Dict[str, Any]:
        try:
            return engine.batch_analyze_folder(**req.model_dump())
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/video_stream")
    def api_video_stream(path: str, request: Request):
        """RFC 7233 byte-range streaming endpoint for synchronized HTML5 <video> comparison."""
        p = Path(path).expanduser().resolve()
        if not p.exists() or not p.is_file():
            raise HTTPException(status_code=404, detail=f"Video file not found: {p}")
        ext = p.suffix.lower()
        mime_map = {
            ".mp4": "video/mp4",
            ".webm": "video/webm",
            ".mov": "video/quicktime",
            ".avi": "video/x-msvideo",
            ".mkv": "video/x-matroska",
        }
        media_type = mime_map.get(ext, "application/octet-stream")
        file_size = p.stat().st_size
        range_header = request.headers.get("range") or request.headers.get("Range")

        if not range_header or not range_header.startswith("bytes="):
            return FileResponse(
                p,
                media_type=media_type,
                headers={"Accept-Ranges": "bytes", "Cache-Control": "no-cache"},
            )

        range_spec = range_header.replace("bytes=", "").split(",")[0].strip()
        start_s, _, end_s = range_spec.partition("-")
        try:
            start = int(start_s) if start_s else 0
            end = int(end_s) if end_s else file_size - 1
        except ValueError:
            start, end = 0, file_size - 1
        start = max(0, min(start, file_size - 1))
        end = max(start, min(end, file_size - 1))
        chunk_len = end - start + 1

        def _iter_range():
            with open(p, "rb") as vf:
                vf.seek(start)
                rem = chunk_len
                while rem > 0:
                    data = vf.read(min(65536, rem))
                    if not data:
                        break
                    rem -= len(data)
                    yield data

        return StreamingResponse(
            _iter_range(),
            status_code=206,
            media_type=media_type,
            headers={
                "Content-Range": f"bytes {start}-{end}/{file_size}",
                "Accept-Ranges": "bytes",
                "Content-Length": str(chunk_len),
                "Cache-Control": "no-cache",
            },
        )

    @app.get("/api/download")
    def api_download(path: str):
        p = Path(path).expanduser().resolve()
        if not p.exists() or not p.is_file():
            raise HTTPException(status_code=404, detail=f"File not found: {p}")
        return FileResponse(p, filename=p.name)

    @app.get("/", response_class=HTMLResponse)
    def standalone_ui() -> HTMLResponse:
        if standalone_html.exists():
            return HTMLResponse(standalone_html.read_text(encoding="utf-8"))
        return HTMLResponse("<h2>AlgaeProbe Studio Sidecar Running</h2>")

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="AlgaeProbe Studio Local FastAPI Sidecar")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18765)
    parser.add_argument("--idle-timeout", type=float, default=600.0)
    args = parser.parse_args()

    import uvicorn

    app = create_app(idle_timeout_s=args.idle_timeout)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
