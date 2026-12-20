import asyncio
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from detector import CameraProcessor

BASE_DIR = Path(__file__).resolve().parent
CAMERAS_FILE = BASE_DIR / "cameras.json"
STATIC_DIR = BASE_DIR / "static"
MODEL_PATH = "yolov8n.pt"

shutting_down = False


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    global shutting_down
    shutting_down = True
    for proc in processors.values():
        proc.stop()


app = FastAPI(
    title="StreetVision AI - Multi-Camera Speed & Traffic Monitor",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

with open(CAMERAS_FILE, "r", encoding="utf-8") as f:
    cameras_config = json.load(f)

processors = {
    cam_id: CameraProcessor(cam_id, cfg, MODEL_PATH)
    for cam_id, cfg in cameras_config.items()
}


class CalibrationPayload(BaseModel):
    calibration_mode: str = "homography"
    homography_points: Optional[List[List[int]]] = None
    zone_width_meters: float = 7.0
    zone_length_meters: float = 10.0


class NewCameraPayload(BaseModel):
    cam_id: str
    name: str
    source: str
    calibration_mode: str = "auto"


class UpdateCameraPayload(BaseModel):
    name: str
    source: str
    calibration_mode: Optional[str] = None
    zone_width_meters: Optional[float] = None
    zone_length_meters: Optional[float] = None


class OverlayPayload(BaseModel):
    show: bool


class AutoCalibratePayload(BaseModel):
    save: bool = False


def save_cameras_config():
    with open(CAMERAS_FILE, "w", encoding="utf-8") as f:
        json.dump(cameras_config, f, indent=2)


def get_processor(cam_id: str) -> CameraProcessor:
    proc = processors.get(cam_id)
    if not proc:
        raise HTTPException(status_code=404, detail="Camera not found")
    for other_id, other_proc in processors.items():
        if other_id != cam_id and other_proc._running:
            other_proc.stop()
    proc.ensure_running()
    return proc


@app.get("/")
def index():
    return FileResponse(
        STATIC_DIR / "index.html",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )


@app.get("/api/cameras")
def list_cameras():
    return [
        {
            "cam_id": cam_id,
            "name": cfg["name"],
            "source": cfg["source"],
            "calibration_mode": cfg.get("calibration_mode", "auto"),
            "zone_width_meters": cfg.get("zone_width_meters", 7.0),
            "zone_length_meters": cfg.get("zone_length_meters", 10.0),
            "homography_points": cfg.get("homography_points", []),
            "running": processors[cam_id]._running if cam_id in processors else False,
            "status": processors[cam_id].status if cam_id in processors else "idle",
        }
        for cam_id, cfg in cameras_config.items()
    ]


@app.post("/api/cameras")
def add_camera(payload: NewCameraPayload):
    cam_id = payload.cam_id.strip().lower().replace(" ", "_")
    if cam_id in cameras_config:
        raise HTTPException(status_code=400, detail="Camera ID already exists")

    cfg = {
        "name": payload.name,
        "source": payload.source,
        "calibration_mode": payload.calibration_mode,
    }
    cameras_config[cam_id] = cfg
    save_cameras_config()
    processors[cam_id] = CameraProcessor(cam_id, cfg, MODEL_PATH)
    return {"status": "created", "cam_id": cam_id}


@app.put("/api/cameras/{cam_id}")
def update_camera(cam_id: str, payload: UpdateCameraPayload):
    if cam_id not in cameras_config:
        raise HTTPException(status_code=404, detail="Camera not found")

    old_source = cameras_config[cam_id]["source"]
    cameras_config[cam_id]["name"] = payload.name.strip()
    cameras_config[cam_id]["source"] = payload.source.strip()
    if payload.calibration_mode in ("auto", "homography"):
        cameras_config[cam_id]["calibration_mode"] = payload.calibration_mode
    if payload.zone_width_meters is not None:
        cameras_config[cam_id]["zone_width_meters"] = float(payload.zone_width_meters)
    if payload.zone_length_meters is not None:
        cameras_config[cam_id]["zone_length_meters"] = float(payload.zone_length_meters)
    save_cameras_config()

    proc = processors.get(cam_id)
    if proc:
        was_running = proc._running
        if old_source != cameras_config[cam_id]["source"]:
            proc.stop()
            processors[cam_id] = CameraProcessor(cam_id, cameras_config[cam_id], MODEL_PATH)
            if was_running:
                processors[cam_id].ensure_running()
        else:
            proc.config["name"] = cameras_config[cam_id]["name"]
            if cameras_config[cam_id].get("calibration_mode") == "homography" and cameras_config[cam_id].get("homography_points"):
                proc.update_config(
                    calibration_mode="homography",
                    homography_points=cameras_config[cam_id]["homography_points"],
                    zone_width_meters=cameras_config[cam_id].get("zone_width_meters", 7.0),
                    zone_length_meters=cameras_config[cam_id].get("zone_length_meters", 10.0),
                )
            elif payload.calibration_mode == "auto":
                proc.update_config(calibration_mode="auto")

    return {"status": "updated", "cam_id": cam_id}


@app.delete("/api/cameras/{cam_id}")
def delete_camera(cam_id: str):
    if cam_id not in cameras_config:
        raise HTTPException(status_code=404, detail="Camera not found")
    if len(cameras_config) <= 1:
        raise HTTPException(status_code=400, detail="Minimal harus ada 1 kamera tersisa")

    proc = processors.pop(cam_id, None)
    if proc:
        proc.stop()
    cameras_config.pop(cam_id, None)
    save_cameras_config()
    return {"status": "deleted", "cam_id": cam_id}


@app.get("/api/cameras/{cam_id}/stats")
def camera_stats(cam_id: str):
    proc = get_processor(cam_id)
    return JSONResponse(proc.get_stats())


@app.get("/api/cameras/{cam_id}/snapshot")
def camera_snapshot(cam_id: str):
    proc = get_processor(cam_id)
    for _ in range(30):
        raw = proc.get_raw_jpeg()
        if raw:
            return Response(content=raw, media_type="image/jpeg")
        time.sleep(0.1)
    raise HTTPException(status_code=503, detail="Snapshot not ready yet")


@app.post("/api/cameras/{cam_id}/calibrate")
def calibrate_camera(cam_id: str, payload: CalibrationPayload):
    proc = get_processor(cam_id)
    if payload.calibration_mode == "auto":
        cameras_config[cam_id]["calibration_mode"] = "auto"
        save_cameras_config()
        proc.update_config(calibration_mode="auto")
        return {"status": "updated", "calibration_mode": "auto"}

    if not payload.homography_points or len(payload.homography_points) != 4:
        raise HTTPException(status_code=400, detail="Exactly 4 homography points are required")
    cameras_config[cam_id]["calibration_mode"] = "homography"
    cameras_config[cam_id]["homography_points"] = payload.homography_points
    cameras_config[cam_id]["zone_width_meters"] = payload.zone_width_meters
    cameras_config[cam_id]["zone_length_meters"] = payload.zone_length_meters
    save_cameras_config()
    proc.update_config(
        calibration_mode="homography",
        homography_points=payload.homography_points,
        zone_width_meters=payload.zone_width_meters,
        zone_length_meters=payload.zone_length_meters,
    )
    return {"status": "updated", "calibration_mode": "homography"}


@app.post("/api/cameras/{cam_id}/auto_calibrate")
def auto_calibrate_camera(cam_id: str, payload: Optional[AutoCalibratePayload] = None):
    proc = get_processor(cam_id)
    out = proc.run_ai_auto_calibrate(force=True)
    res = out["result"]
    status = out["status"]

    if res is None:
        return {
            "status": "collecting",
            "message": (
                f"AI sedang mengumpulkan lintasan kendaraan ({status['tracks_collected']}/"
                f"{status['tracks_needed']} track). Tunggu ±10-15 detik di layar Monitoring."
            ),
            "auto_calibration": status,
        }

    if payload and payload.save:
        cameras_config[cam_id]["calibration_mode"] = "homography"
        cameras_config[cam_id]["homography_points"] = res["homography_points"]
        cameras_config[cam_id]["zone_width_meters"] = res["zone_width_meters"]
        cameras_config[cam_id]["zone_length_meters"] = res["zone_length_meters"]
        save_cameras_config()
        proc.update_config(
            calibration_mode="homography",
            homography_points=res["homography_points"],
            zone_width_meters=res["zone_width_meters"],
            zone_length_meters=res["zone_length_meters"],
        )

    return {
        "status": "ready",
        "homography_points": res["homography_points"],
        "zone_width_meters": res["zone_width_meters"],
        "zone_length_meters": res["zone_length_meters"],
        "confidence": res["confidence"],
        "method": res["method"],
        "vanishing_point": res["vanishing_point"],
        "auto_calibration": status,
    }


@app.post("/api/cameras/{cam_id}/auto_calibrate/reset")
def reset_auto_calibrate(cam_id: str):
    proc = get_processor(cam_id)
    proc.reset_ai_auto_calibrate()
    return {"status": "reset"}


@app.post("/api/cameras/{cam_id}/overlay")
def toggle_overlay(cam_id: str, payload: OverlayPayload):
    proc = get_processor(cam_id)
    proc.set_show_overlay(payload.show)
    return {"status": "updated", "show_overlay": payload.show}


@app.get("/api/cameras/{cam_id}/video_feed")
def video_feed(cam_id: str, request: Request):
    proc = get_processor(cam_id)

    async def frame_generator():
        last_jpeg = None
        while not shutting_down:
            if await request.is_disconnected():
                break
            jpeg = proc.get_latest_jpeg()
            if jpeg is not None and jpeg is not last_jpeg:
                last_jpeg = jpeg
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                )
            await asyncio.sleep(0.02)

    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )
