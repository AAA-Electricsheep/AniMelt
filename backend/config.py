from __future__ import annotations

from os import environ
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(environ.get("ANIMELT_DATA_DIR", ROOT_DIR))
MODELS_CACHE_DIR = DATA_DIR / "models_cache"
FRONTEND_DIST_DIR = ROOT_DIR / "frontend" / "dist"


class AppConfig(BaseModel):
    inference_backend: Literal["auto", "onnx", "pytorch"] = "auto"
    matting_model: str = "ZhengPeng7/BiRefNet_HR-matting"
    matting_resolution: int = Field(default=1536, ge=512, le=2048)
    auto_unload_vram: bool = True


def load_config() -> AppConfig:
    try:
        return AppConfig.model_validate_json(
            (DATA_DIR / "config.local.json").read_text(encoding="utf-8-sig")
        )
    except (OSError, ValidationError):
        return AppConfig()
