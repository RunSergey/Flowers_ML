"""Local-only API for reviewing bouquets and monitoring the background worker."""
from __future__ import annotations

import io
import json
import os
import sqlite3
import asyncio
import subprocess
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from PIL import Image, ImageOps

from core import DEFAULT_DB, ROOT, Lab, valid_bbox
import focus_lab

lab = Lab(Path(os.environ.get("FLOWER_LAB_ROOT", ROOT)), Path(os.environ.get("FLOWER_LAB_DB", DEFAULT_DB)))
lab.initialize()
app = FastAPI(title="Flowers Active Learning Lab", version="0.1.0")


class Decision(BaseModel):
    action: str
    reviewer: str
    corrected_target: int | None = None
    bbox: list[int] | None = None


class Control(BaseModel):
    action: str


class FocusStart(BaseModel):
    target: int


class FocusDecision(BaseModel):
    action: str
    reviewer: str
    bbox: list[int] | None = None


class FocusAutoNext(BaseModel):
    enabled: bool


@app.get("/api/status")
def status():
    return status_payload()


def status_payload():
    data = lab.summary()
    try:
        output = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                                 "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=.6, check=True).stdout
        values = [int(x.strip()) for x in output.splitlines()[0].split(",")]
        data["gpu"] = {"utilization_percent": values[0], "memory_used_mb": values[1], "memory_total_mb": values[2]}
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        data["gpu"] = None
    return data


@app.get("/api/events")
def events(request: Request):
    async def stream():
        last = None
        while not await request.is_disconnected():
            state = json.dumps(status_payload(), ensure_ascii=False)
            if state != last:
                yield "data: " + state + "\n\n"
                last = state
            else:
                yield ": heartbeat\n\n"
            await asyncio.sleep(2)
    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.get("/api/classes")
def classes():
    return [{"id": k, "name": v} for k, v in lab.classes.items()]


@app.get("/api/queue")
def queue():
    return lab.queue()


@app.get("/api/versions/diff")
def version_diff(left: int, right: int):
    try:
        return lab.compare_versions(left, right)
    except ValueError as exc:
        raise HTTPException(404, str(exc))


@app.get("/api/task/{task_id}")
def task(task_id: str):
    try:
        item = lab.task(task_id)
    except KeyError:
        raise HTTPException(404, "Unknown task")
    return enrich_task(item, f"/api/image/{task_id}")


def enrich_task(item, image_prefix):
    bid = item["bouquet_id"]
    composition = lab.composition[bid]
    catalog_labels = [lab.class_names.get(name, name) for name in composition["catalog_mentions"].split("|") if name]
    annotated_labels = [lab.class_names.get(name, name) for name in composition["annotated_labels"].split("|") if name]
    return item | {"image_width": int(lab.composition[bid]["width"]),
                   "image_height": int(lab.composition[bid]["height"]),
                   "reference_label": lab.classes.get(item.get("reference_target")),
                   "bouquet_composition": {"raw": composition["composition_raw"],
                                           "catalog_labels": catalog_labels,
                                           "annotated_labels": annotated_labels},
                   "urls": {"bouquet": f"{image_prefix}/bouquet",
                            "crop": f"{image_prefix}/crop",
                            "reference": f"{image_prefix}/reference" if item.get("reference_id") else None}}


@app.get("/api/image/{task_id}/{kind}")
def image(task_id: str, kind: str, bbox: str | None = None):
    try:
        item = lab.task(task_id)
    except KeyError:
        raise HTTPException(404, "Unknown task")
    return serve_image(item, kind, bbox)


def serve_image(item, kind, bbox_override=None):
    bid = item["bouquet_id"]
    if kind == "bouquet":
        path = (lab.raw / lab.composition[bid]["image_path"]).resolve()
        if not path.is_relative_to(lab.raw.resolve()) or not path.exists():
            raise HTTPException(404, "Image missing")
        return FileResponse(path)
    if kind not in ("crop", "reference"):
        raise HTTPException(404, "Unknown image type")
    if kind == "reference":
        sid = item.get("reference_id")
        if not sid:
            raise HTTPException(404, "No reference")
        path = lab.raw / "train" / f"{sid}.jpg"
        return FileResponse(path)
    bbox = item["bbox"]
    if bbox_override is not None:
        try:
            bbox = [int(value) for value in bbox_override.split(",")]
        except ValueError:
            raise HTTPException(400, "Неверные координаты рамки")
        comp = lab.composition[bid]
        if not valid_bbox(bbox, int(comp["width"]), int(comp["height"])):
            raise HTTPException(400, "Рамка выходит за границы букета")
    if item.get("sample_id") and bbox_override is None:
        return FileResponse(lab.raw / "train" / f"{item['sample_id']}.jpg")
    path = lab.raw / lab.composition[bid]["image_path"]
    with Image.open(path) as src:
        crop = ImageOps.exif_transpose(src).convert("RGB").crop(bbox)
        if max(crop.size) > 720:
            crop.thumbnail((720, 720))
        buffer = io.BytesIO()
        crop.save(buffer, "JPEG", quality=89)
    return Response(buffer.getvalue(), media_type="image/jpeg")


@app.get("/api/focus/status")
def focus_status():
    return focus_lab.status(lab)


@app.get("/api/focus/queue")
def focus_queue():
    return focus_lab.queue(lab)


@app.post("/api/focus/start")
def focus_start(payload: FocusStart):
    try:
        return focus_lab.start(lab, payload.target)
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@app.get("/api/focus/task/{task_id}")
def focus_task(task_id: str):
    try:
        item = focus_lab.task(lab, task_id)
    except KeyError:
        raise HTTPException(404, "Unknown focus task")
    return enrich_task(item, f"/api/focus/image/{task_id}")


@app.get("/api/focus/image/{task_id}/{kind}")
def focus_image(task_id: str, kind: str, bbox: str | None = None):
    try:
        item = focus_lab.task(lab, task_id)
    except KeyError:
        raise HTTPException(404, "Unknown focus task")
    return serve_image(item, kind, bbox)


@app.post("/api/focus/task/{task_id}/decision")
def focus_decide(task_id: str, payload: FocusDecision):
    try:
        return focus_lab.decide(lab, task_id, payload.action, payload.reviewer, payload.bbox)
    except KeyError:
        raise HTTPException(404, "Unknown focus task")
    except (ValueError, sqlite3.IntegrityError) as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/focus/undo")
def focus_undo():
    try:
        return focus_lab.undo(lab)
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/focus/retry")
def focus_retry():
    try:
        return focus_lab.retry(lab)
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/focus/auto-next")
def focus_auto_next(payload: FocusAutoNext):
    try:
        return focus_lab.set_auto_next(lab, payload.enabled)
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/task/{task_id}/decision")
def decide(task_id: str, payload: Decision):
    try:
        return lab.save_decision(task_id, payload.action, payload.reviewer,
                                 payload.corrected_target, payload.bbox)
    except KeyError:
        raise HTTPException(404, "Unknown task")
    except (ValueError, sqlite3.IntegrityError) as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/undo")
def undo(task_id: str | None = None):
    try:
        return lab.undo(task_id)
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/control")
def control(payload: Control):
    if payload.action not in ("pause", "resume", "stop_after_iteration", "retry", "train_now"):
        raise HTTPException(400, "Unknown action")
    try:
        from worker import control_job
        return control_job(lab, payload.action)
    except ValueError as exc:
        raise HTTPException(400, str(exc))


dist = Path(__file__).parent / "frontend/dist"
if dist.exists():
    app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

    @app.get("/{path:path}")
    def frontend(path: str):
        return FileResponse(dist / "index.html")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8766)
