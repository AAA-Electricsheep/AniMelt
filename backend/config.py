from __future__ import annotations

import json
from pathlib import Path
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
PROJECTS_DIR = ROOT_DIR / "projects"
CUTOUTS_DIR = ROOT_DIR / "cutouts"
MODELS_CACHE_DIR = ROOT_DIR / "models_cache"
WORKFLOWS_DIR = ROOT_DIR / "workflows"
POSES_DIR = ROOT_DIR / "poses"
FRONTEND_DIST_DIR = ROOT_DIR / "frontend" / "dist"
CONFIG_FILE = ROOT_DIR / "config.local.json"


class VlmProfile(BaseModel):
    id: str
    name: str
    api_base: str
    api_key: str = ""
    model: str = ""
    builtin: bool = True


def default_vlm_profiles() -> list[VlmProfile]:
    return [
        VlmProfile(
            id="zhipu",
            name="智谱 GLM",
            api_base="https://open.bigmodel.cn/api/paas/v4",
            api_key="",
            model="glm-4.6v-flash",
            builtin=True,
        ),
        VlmProfile(
            id="openai",
            name="OpenAI",
            api_base="https://api.openai.com/v1",
            api_key="",
            model="gpt-4o-mini",
            builtin=True,
        ),
        VlmProfile(
            id="deepseek",
            name="DeepSeek",
            api_base="https://api.deepseek.com/v1",
            api_key="",
            model="deepseek-chat",
            builtin=True,
        ),
        VlmProfile(
            id="qwen",
            name="通义千问",
            api_base="https://dashscope.aliyuncs.com/compatible-mode/v1",
            api_key="",
            model="qwen-vl-max",
            builtin=True,
        ),
        VlmProfile(
            id="gemini",
            name="Gemini",
            api_base="https://generativelanguage.googleapis.com/v1beta/openai",
            api_key="",
            model="gemini-2.5-flash",
            builtin=True,
        ),
        VlmProfile(
            id="openrouter",
            name="OpenRouter",
            api_base="https://openrouter.ai/api/v1",
            api_key="",
            model="google/gemini-2.5-flash",
            builtin=True,
        ),
        VlmProfile(
            id="ollama",
            name="本地 Ollama",
            api_base="http://127.0.0.1:11434/v1",
            api_key="ollama",
            model="qwen2.5vl:7b",
            builtin=True,
        ),
    ]


class AppConfig(BaseModel):
    comfyui_url: str = "http://127.0.0.1:8188"
    comfyui_dir: str = ""
    inference_backend: str = "auto"  # "auto" | "onnx" | "pytorch"
    matting_model: str = "ZhengPeng7/BiRefNet_HR-matting"
    matting_resolution: int = 1536
    auto_unload_vram: bool = True
    preview_max_side: int = 1800
    vlm_api_base: str = "https://open.bigmodel.cn/api/paas/v4"
    vlm_api_key: str = ""
    vlm_model: str = "glm-4.6v-flash"
    vlm_active_profile_id: str = "zhipu"
    vlm_profiles: list[VlmProfile] = Field(default_factory=default_vlm_profiles)


def _normalize_config(cfg: AppConfig, had_profiles_in_file: bool = True) -> AppConfig:
    """Ensure builtin VLM presets exist, migrate legacy flat credentials, and sync active profile."""
    defaults = default_vlm_profiles()
    existing_by_id = {p.id: p for p in cfg.vlm_profiles}

    merged: list[VlmProfile] = []
    for d in defaults:
        if d.id in existing_by_id:
            merged.append(existing_by_id[d.id])
        else:
            merged.append(d)
    default_ids = {d.id for d in defaults}
    for p in cfg.vlm_profiles:
        if p.id not in default_ids:
            merged.append(p)
    cfg.vlm_profiles = merged

    # Migrate legacy config.local.json that only had flat vlm_api_base / vlm_api_key / vlm_model
    if not had_profiles_in_file:
        base_clean = cfg.vlm_api_base.strip().rstrip("/").lower()
        matched: VlmProfile | None = None
        for p in cfg.vlm_profiles:
            if p.api_base.strip().rstrip("/").lower() == base_clean:
                matched = p
                break
        if matched is not None:
            if cfg.vlm_api_key.strip():
                matched.api_key = cfg.vlm_api_key
            if cfg.vlm_model.strip():
                matched.model = cfg.vlm_model
            cfg.vlm_active_profile_id = matched.id
        elif cfg.vlm_api_base.strip() or cfg.vlm_api_key.strip():
            custom = VlmProfile(
                id="custom_migrated",
                name="自定义 API",
                api_base=cfg.vlm_api_base.strip(),
                api_key=cfg.vlm_api_key,
                model=cfg.vlm_model.strip(),
                builtin=False,
            )
            cfg.vlm_profiles.append(custom)
            cfg.vlm_active_profile_id = custom.id

    active = next(
        (p for p in cfg.vlm_profiles if p.id == cfg.vlm_active_profile_id),
        cfg.vlm_profiles[0],
    )
    cfg.vlm_active_profile_id = active.id
    cfg.vlm_api_base = active.api_base
    cfg.vlm_api_key = active.api_key
    cfg.vlm_model = active.model
    return cfg


def load_config() -> AppConfig:
    PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if CONFIG_FILE.exists():
        try:
            data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
            had_profiles = bool(data.get("vlm_profiles"))
            cfg = AppConfig(**data)
            return _normalize_config(cfg, had_profiles_in_file=had_profiles)
        except Exception:
            pass
    return _normalize_config(AppConfig(), had_profiles_in_file=True)


def save_config(cfg: AppConfig) -> AppConfig:
    normalized = _normalize_config(cfg, had_profiles_in_file=True)
    tmp = CONFIG_FILE.with_suffix(".json.tmp")
    tmp.write_text(normalized.model_dump_json(indent=2), encoding="utf-8")
    tmp.replace(CONFIG_FILE)
    return normalized
