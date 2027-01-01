from __future__ import annotations

import io
from dataclasses import dataclass, field
from threading import Lock
from typing import Literal
from uuid import uuid4

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field

from backend.config import FRONTEND_DIST_DIR, load_config
from backend.core.matting import (
    apply_erode_and_postprocess,
    is_bw_manga_white_bg,
    magic_wand_punch,
    matting_engine,
    predict_manga_solid_alpha,
)

app = FastAPI(title="AniMelt Cutout")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://tauri.localhost", "https://tauri.localhost", "tauri://localhost", "http://localhost:5173"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-AniMelt"],
)

@app.middleware("http")
async def require_app_header(request, call_next):
    if request.method == "POST" and request.url.path.startswith("/api/"):
        if request.headers.get("X-AniMelt") != "cutout":
            return JSONResponse({"detail": "请在 AniMelt 抠图界面发起操作。"}, status_code=403)
    return await call_next(request)


MAX_UPLOAD_BYTES = 40 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000


class Edges(BaseModel):
    erode_px: float = Field(default=0, ge=0, le=3)
    decontaminate: bool = True
    remove_islands: bool = False


class Point(BaseModel):
    u: float = Field(ge=0, le=1)
    v: float = Field(ge=0, le=1)


class Wand(Point):
    tolerance: float = Field(ge=1, le=100)


class Brush(BaseModel):
    points: list[Point] = Field(min_length=1, max_length=10_000)
    radius_norm: float = Field(gt=0, le=0.25)
    mode: Literal["erase", "restore"]


@dataclass
class Cutout:
    name: str
    rgb: np.ndarray
    source_alpha: np.ndarray
    alpha: np.ndarray
    holes: np.ndarray
    settings: Edges
    id: str = field(default_factory=lambda: uuid4().hex)
    cutout_version: int = 0
    png: bytes = b""
    undo: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)

    def state(self) -> dict:
        height, width = self.alpha.shape
        return {
            "id": self.id, "name": self.name, "width": width, "height": height,
            "cutout_version": self.cutout_version, "undo_count": len(self.undo),
            "settings": self.settings,
        }

    def render(self, alpha: np.ndarray, holes: np.ndarray, settings: Edges) -> None:
        rgba = apply_erode_and_postprocess(self.rgb, alpha, holes, **settings.model_dump())
        output = io.BytesIO()
        Image.fromarray(rgba).save(output, format="PNG")
        self.png = output.getvalue()
        self.alpha, self.holes, self.settings = alpha, holes, settings
        self.cutout_version += 1

    def edit(self, alpha: np.ndarray, holes: np.ndarray) -> None:
        previous = (self.alpha, self.holes)
        self.render(alpha, holes, self.settings)
        self.undo.append(previous)
        undo_limit = max(1, min(12, 80_000_000 // (self.alpha.size * 2)))
        del self.undo[:-undo_limit]


lock = Lock()
current: Cutout | None = None


def get_cutout(document_id: str) -> Cutout:
    if current is None or current.id != document_id:
        raise HTTPException(404, "当前图片已更换，请重新导入。")
    return current


@app.get("/api/health")
def health():
    return {"ok": True}


@app.post("/api/cutout")
def import_image(file: UploadFile = File(...)):
    global current
    raw = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "图片超出 40 MB，请缩小后重试。")
    try:
        with Image.open(io.BytesIO(raw)) as image:
            if image.format not in {"PNG", "JPEG", "WEBP"}:
                raise HTTPException(415, "请选择 PNG、JPG 或 WebP 图片。")
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise HTTPException(413, "图片超过 2000 万像素，请缩小后重试。")
            rgba = ImageOps.exif_transpose(image).convert("RGBA")
    except Image.DecompressionBombError as error:
        raise HTTPException(413, "图片超过 2000 万像素，请缩小后重试。") from error
    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise HTTPException(400, "无法读取图片，请换一张有效图片。") from error

    with lock:
        rgb = rgba.convert("RGB")
        source_alpha = np.array(rgba.getchannel("A"))
        settings = Edges()
        if source_alpha.min() < 255:
            alpha = source_alpha
            settings.decontaminate = False
        elif is_bw_manga_white_bg(rgb):
            alpha = predict_manga_solid_alpha(rgb)
        else:
            config = load_config()
            try:
                alpha = matting_engine.predict_alpha(
                    rgb, model_id=config.matting_model, resolution=config.matting_resolution,
                    auto_unload=config.auto_unload_vram, backend=config.inference_backend,
                )
            except Exception as error:
                raise HTTPException(
                    503, f"抠图模型运行失败，请检查推理依赖和模型下载后重试。{error}"
                ) from error
        name = (file.filename or "cutout").replace("\\", "/").rsplit("/", 1)[-1]
        doc = Cutout(name, np.array(rgb), source_alpha, alpha, np.zeros_like(alpha), settings)
        doc.render(doc.alpha, doc.holes, doc.settings)
        current = doc
        return doc.state()


@app.get("/api/cutout/{document_id}/image")
def get_image(document_id: str):
    with lock:
        return Response(get_cutout(document_id).png, media_type="image/png",
                        headers={"Cache-Control": "no-store"})


@app.post("/api/cutout/{document_id}/edges")
def update_edges(document_id: str, settings: Edges):
    with lock:
        doc = get_cutout(document_id)
        doc.render(doc.alpha, doc.holes, settings)
        return doc.state()


@app.post("/api/cutout/{document_id}/wand")
def apply_wand(document_id: str, request: Wand):
    with lock:
        doc = get_cutout(document_id)
        with Image.open(io.BytesIO(doc.png)) as image:
            rendered_alpha = np.array(image.getchannel("A"))
        holes, removed = magic_wand_punch(
            doc.rgb, rendered_alpha, doc.holes, x_norm=request.u, y_norm=request.v,
            tolerance=request.tolerance, expand_px=1,
        )
        if removed:
            doc.edit(doc.alpha, holes)
        return {"state": doc.state(), "removed_pixels": removed}


@app.post("/api/cutout/{document_id}/brush")
def apply_brush(document_id: str, brush: Brush):
    with lock:
        doc = get_cutout(document_id)
        height, width = doc.alpha.shape
        points = [(round(p.u * (width - 1)), round(p.v * (height - 1))) for p in brush.points]
        radius = max(1, round(brush.radius_norm * max(width, height)))
        stroke = np.zeros_like(doc.alpha)
        cv2.circle(stroke, points[0], radius, 255, -1, cv2.LINE_AA)
        for start, end in zip(points, points[1:]):
            cv2.line(stroke, start, end, 255, radius * 2, cv2.LINE_AA)
        if brush.mode == "restore":
            restored = np.minimum(doc.source_alpha, stroke)
            cleared = np.minimum(doc.holes, 255 - stroke)
            doc.edit(np.maximum(doc.alpha, restored), cleared)
        else:
            doc.edit(doc.alpha, np.maximum(doc.holes, stroke))
        return {"state": doc.state()}


@app.post("/api/cutout/{document_id}/undo")
def undo(document_id: str):
    with lock:
        doc = get_cutout(document_id)
        if doc.undo:
            alpha, holes = doc.undo[-1]
            doc.render(alpha, holes, doc.settings)
            doc.undo.pop()
        return doc.state()


if FRONTEND_DIST_DIR.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST_DIR, html=True), name="frontend")
