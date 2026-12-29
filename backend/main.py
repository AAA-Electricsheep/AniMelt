from __future__ import annotations

from datetime import datetime, timezone
import io
import uuid
import webbrowser
import zipfile
from pathlib import Path

import httpx
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

from backend.config import CUTOUTS_DIR, FRONTEND_DIST_DIR, load_config, save_config, AppConfig
from backend.core.auto_fusion import (
    compute_ai_relight_cache,
    depth_engine,
    ensure_bg_depth,
    estimate_auto_light,
    iclight_engine,
)
from backend.core.geometry_25d import da3_engine, dsine_engine
from backend.core.color_ops import recommend_gen_size, sample_ambient_around_bbox
from backend.core.compositor import compose_export, compose_layers, render_fusion_preview_jpeg
from backend.core.psd_io import (
    PsdLayerSpec,
    export_layered_psd,
    extract_psd_import,
    inspect_psd,
)
from backend.core.matting import (
    apply_erode_and_postprocess,
    has_meaningful_alpha,
    is_bw_manga_white_bg,
    magic_wand_punch,
    matting_engine,
    predict_manga_solid_alpha,
    save_rgba_png,
)
from backend.core.model_manager import (
    delete_model_cache,
    download_model,
    list_models_status,
    resolve_effective_backend,
    setup_backend_mode,
)
from backend.core.project_store import SCRATCH_PROJECT_ID, ProjectStore
from backend.core.sam_occlusion import sam_engine
from backend.core.upscaler import anime_upscaler
from backend.models import (
    CharacterTransform,
    ColorGrading,
    ExportRequest,
    FusionPreviewRequest,
    FusionSettings,
    GeneratedCandidate,
    GenerationParams,
    GlobalEffects,
    MagicWandRequest,
    MattingSettings,
    ProjectPatch,
    ProjectState,
    PsdExportRequest,
    PsdImportRequest,
    SamPredictRequest,
    UpscaleRequest,
    VLMAnalyzeRequest,
)
from backend.services.comfyui_client import (
    fetch_comfyui_models,
    free_comfyui_vram,
    job_manager,
    list_local_loras,
    list_recent_comfyui_outputs,
    resolve_comfyui_output_file,
)
from backend.services.pose_library import (
    delete_custom_pose,
    get_pose_meta,
    list_poses,
    resolve_pose_dir,
    save_custom_pose,
)
from backend.services.vlm_service import analyze_scene_with_vlm
from backend.services.workflow_engine import (
    delete_custom_workflow,
    extract_workflow_prompt_context,
    list_workflow_templates,
    save_custom_workflow,
)

app = FastAPI(title="AniMelt", version="1.5.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

store = ProjectStore()
VALID_LAYERS = {"occlusion", "paint_shadow", "paint_rim", "contact_shadow"}
# In-memory per-project matting undo stack: list of (alpha_raw_u8, holes_u8_or_None)
_MATTING_UNDO: dict[str, list[tuple[np.ndarray, np.ndarray | None]]] = {}
_MAX_MATTING_UNDO = 20


def _push_matting_undo(project_id: str, assets: Path) -> None:
    alpha_path = assets / "char_alpha_raw.png"
    if not alpha_path.exists():
        return
    alpha_u8 = np.array(Image.open(alpha_path).convert("L"), dtype=np.uint8)
    holes_path = assets / "char_holes.png"
    holes_u8 = (
        np.array(Image.open(holes_path).convert("L"), dtype=np.uint8)
        if holes_path.exists()
        else None
    )
    stack = _MATTING_UNDO.setdefault(project_id, [])
    stack.append((alpha_u8, holes_u8))
    if len(stack) > _MAX_MATTING_UNDO:
        del stack[:-_MAX_MATTING_UNDO]


def _clear_matting_undo(project_id: str) -> None:
    _MATTING_UNDO.pop(project_id, None)


@app.get("/api/health")
async def health():
    cfg = load_config()
    cuda_info = {"available": False, "device": None, "vram_gb": None}
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            cuda_info = {
                "available": True,
                "device": props.name,
                "vram_gb": round(props.total_memory / (1024**3), 1),
            }
    except Exception:
        pass

    comfy_ok = False
    try:
        async with httpx.AsyncClient(timeout=1.5) as client:
            r = await client.get(f"{cfg.comfyui_url.rstrip('/')}/system_stats")
            comfy_ok = r.status_code == 200
    except Exception:
        comfy_ok = False

    return {
        "status": "ok",
        "cuda": cuda_info,
        "inference_backend": resolve_effective_backend(cfg.inference_backend),
        "matting_loaded": matting_engine.is_loaded,
        "matting_model": matting_engine.loaded_model_id or cfg.matting_model,
        "comfyui_connected": comfy_ok,
        "comfyui_url": cfg.comfyui_url,
    }


@app.get("/api/config", response_model=AppConfig)
def get_config():
    return load_config()


@app.put("/api/config", response_model=AppConfig)
def update_config(cfg: AppConfig):
    saved = save_config(cfg)
    # If inference backend changed, unload cached sessions so next run uses the newly chosen backend
    matting_engine.unload()
    depth_engine.unload()
    da3_engine.unload()
    dsine_engine.unload()
    return saved


@app.get("/api/models/status")
def get_models_status():
    cfg = load_config()
    return list_models_status(cfg.inference_backend)


@app.post("/api/models/{model_id}/download")
def api_download_model(model_id: str):
    try:
        res = download_model(model_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"模型下载失败: {exc}") from exc
    cfg = load_config()
    return {"result": res, "status": list_models_status(cfg.inference_backend)}


@app.delete("/api/models/{model_id}")
def api_delete_model(model_id: str):
    # Unload active engine first to release Windows file handles cleanly
    if model_id in ("birefnet_onnx", "birefnet_pt"):
        matting_engine.unload()
    elif model_id in ("depth_onnx", "depth_pt"):
        depth_engine.unload()
    elif model_id == "sam":
        sam_engine.unload()
    elif model_id == "iclight":
        iclight_engine.unload()
    try:
        res = delete_model_cache(model_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"清理缓存失败: {exc}") from exc
    cfg = load_config()
    return {"result": res, "status": list_models_status(cfg.inference_backend)}


@app.post("/api/models/setup/{mode}")
def api_setup_backend_mode(mode: str):
    """One-click configure & activate either 'onnx' (lightweight) or 'pytorch' (full) mode."""
    try:
        res = setup_backend_mode(mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    cfg = load_config()
    cfg.inference_backend = res["mode"]
    save_config(cfg)
    matting_engine.unload()
    depth_engine.unload()
    return {
        "result": res,
        "config": cfg,
        "status": list_models_status(cfg.inference_backend),
    }


_VISION_MODEL_RE = __import__("re").compile(
    r"("
    r"vision|[-_]vl\b|vl[-_]|vl:|vlm|"
    r"glm-4(\.\d+)?v|glm-4v|"
    r"gpt-4o|gpt-4\.1|gpt-4\.5|gpt-5|chatgpt-4o|o1\b|o3\b|o4-mini|"
    r"gemini-1\.5|gemini-2|gemini-3|gemini-pro-vision|"
    r"claude-3|claude-4|claude-sonnet|claude-opus|claude-haiku|"
    r"qwen[\d.]*-?vl|qvq|internvl|minicpm-v|llava|pixtral|molmo|"
    r"llama-3\.2-.*vision|llama-4|grok-2-vision|grok-4|doubao-.*vision|step-1v|kimi-.*vl|moonshot-v1-.*vision"
    r")",
    flags=__import__("re").IGNORECASE,
)


def _detect_vision_model(model_id: str, raw_obj: dict | None = None) -> bool:
    if isinstance(raw_obj, dict):
        arch = raw_obj.get("architecture")
        if isinstance(arch, dict):
            mod = str(arch.get("modality", "")).lower()
            in_mods = arch.get("input_modalities")
            if "image" in mod or (isinstance(in_mods, list) and "image" in [str(x).lower() for x in in_mods]):
                return True
        caps = raw_obj.get("capabilities")
        if isinstance(caps, dict) and caps.get("vision"):
            return True
    return bool(_VISION_MODEL_RE.search(model_id))


@app.post("/api/vlm/models")
async def fetch_vlm_models(payload: dict):
    """Fetch available models from an OpenAI-compatible (or Ollama) endpoint and tag vision models."""
    api_base = str(payload.get("api_base") or "").strip().rstrip("/")
    api_key = str(payload.get("api_key") or "").strip()
    if not api_base:
        raise HTTPException(status_code=400, detail="请先填写 API Base URL")

    if api_base.endswith("/chat/completions"):
        api_base = api_base[: -len("/chat/completions")].rstrip("/")

    headers: dict[str, str] = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    models_url = f"{api_base}/models"
    raw_items: list[dict] = []
    last_err: str = ""

    async with httpx.AsyncClient(timeout=15.0) as client:
        try:
            resp = await client.get(models_url, headers=headers)
            resp.raise_for_status()
            body = resp.json()
            if isinstance(body, dict):
                data = body.get("data") or body.get("models") or []
            elif isinstance(body, list):
                data = body
            else:
                data = []
            for item in data:
                if isinstance(item, str):
                    raw_items.append({"id": item})
                elif isinstance(item, dict):
                    mid = item.get("id") or item.get("name") or item.get("model")
                    if mid:
                        raw_items.append({**item, "id": str(mid)})
        except Exception as exc:
            last_err = str(exc)

        # Fallback for local Ollama (/api/tags) if /v1/models failed
        if not raw_items and ("11434" in api_base or "ollama" in api_base.lower()):
            try:
                ollama_root = api_base[:-3] if api_base.endswith("/v1") else api_base
                resp = await client.get(f"{ollama_root.rstrip('/')}/api/tags")
                resp.raise_for_status()
                body = resp.json()
                for item in body.get("models") or []:
                    if isinstance(item, dict) and item.get("name"):
                        raw_items.append({"id": str(item["name"]), "owned_by": "ollama"})
            except Exception as exc2:
                last_err = f"{last_err}; ollama fallback: {exc2}" if last_err else str(exc2)

    if not raw_items:
        raise HTTPException(
            status_code=502,
            detail=f"获取模型列表失败：{last_err or '接口未返回可用模型'}",
        )

    seen: set[str] = set()
    parsed: list[dict] = []
    for item in raw_items:
        mid = str(item["id"]).strip()
        if not mid or mid in seen:
            continue
        seen.add(mid)
        parsed.append(
            {
                "id": mid,
                "is_vision": _detect_vision_model(mid, item),
                "owned_by": str(item.get("owned_by") or ""),
            }
        )

    # Sort vision models first, then alphabetically
    parsed.sort(key=lambda m: (not m["is_vision"], m["id"].lower()))
    vision_models = [m for m in parsed if m["is_vision"]]
    recommended = vision_models[0]["id"] if vision_models else parsed[0]["id"]

    return {
        "models": parsed,
        "total": len(parsed),
        "vision_count": len(vision_models),
        "recommended": recommended,
    }


@app.get("/api/toolbox/scratch", response_model=ProjectState)
def get_toolbox_scratch():
    """Ensure and return the hidden scratch workspace used by standalone atomic tools."""
    return store.ensure_scratch_project()


@app.post("/api/toolbox/scratch/reset", response_model=ProjectState)
def reset_toolbox_scratch():
    """Reset the hidden scratch workspace so direct single-tool launches start clean."""
    _clear_matting_undo(SCRATCH_PROJECT_ID)
    return store.reset_scratch_project()


@app.get("/api/projects", response_model=list[ProjectState])
def list_projects():
    return store.list_projects(include_scratch=False)


@app.post("/api/projects", response_model=ProjectState)
def create_project(payload: dict | None = None):
    name = (payload or {}).get("name", "未命名实景融合工程")
    return store.create_project(name=name)


@app.get("/api/projects/{project_id}", response_model=ProjectState)
def get_project(project_id: str):
    try:
        return store.get(project_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found")


@app.patch("/api/projects/{project_id}", response_model=ProjectState)
def patch_project(project_id: str, patch: ProjectPatch):
    try:
        state = store.patch(project_id, patch)
        if patch.bbox is not None and state.bg_width > 0 and state.bg_height > 0:
            rec = recommend_gen_size(patch.bbox, state.bg_width, state.bg_height)
            state.recommended_gen_size = rec
            if "x" in rec:
                rw, rh = rec.split("x", 1)
                state.gen_params.width = int(rw)
                state.gen_params.height = int(rh)
            state = store.save(state)
        return state
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found")


@app.delete("/api/projects/{project_id}")
def delete_project(project_id: str):
    if project_id == SCRATCH_PROJECT_ID:
        raise HTTPException(status_code=400, detail="Cannot delete internal toolbox scratch project")
    store.delete(project_id)
    return {"ok": True}


@app.post("/api/projects/{project_id}/background", response_model=ProjectState)
async def upload_background(project_id: str, file: UploadFile = File(...)):
    cfg = load_config()
    raw = await file.read()
    try:
        state = store.save_background(
            project_id,
            raw,
            file.filename or "background.jpg",
            preview_max_side=cfg.preview_max_side,
        )
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found")

    # Clear stale background depth / AI relight caches & old masks on new background
    pdir = store.project_dir(project_id)
    assets_dir = pdir / "assets"
    for stale in ("bg_depth.png", "ai_relit_crop.jpg", "ai_relit_meta.json"):
        sp = assets_dir / stale
        if sp.exists():
            sp.unlink()
    masks_dir = pdir / "masks"
    for lname in VALID_LAYERS:
        lp = masks_dir / f"{lname}.png"
        if lp.exists():
            lp.unlink()
    state.has_occlusion_mask = False
    state.has_paint_shadow = False
    state.has_paint_rim = False
    state.has_contact_shadow = False
    state.bbox = None
    state.vlm_analysis = None
    state.fusion.has_ai_relight_cache = False
    state.fusion.ai_relight_enabled = False
    state.fusion.depth_occlude_enabled = False
    state.fusion.char_depth_z = 0.5
    state.fusion.light_mode = "directional"
    state.fusion.preserve_original_lighting = False
    state.fusion.light_z = 0.25
    state.fusion.light_hardness = 0.35
    state.fusion.light_warmth = 0.0
    state.fusion.shadow_mode = "none"
    state.fusion.glass_reflection = 0.0
    state.fusion.dof_blur = 0.0
    state.fusion.bloom_strength = 0.0
    state.fusion.film_preset = "none"
    state.color_grading = ColorGrading()
    state.global_effects = GlobalEffects()

    # Auto-sample initial ambient colors & auto light position from preview
    preview_path = assets_dir / "bg_preview.jpg"
    if preview_path.exists():
        bg_arr = np.array(Image.open(preview_path).convert("RGB"), dtype=np.uint8)
        state.ambient_sample = sample_ambient_around_bbox(bg_arr, state.bbox)
        lx, ly, lz = estimate_auto_light(bg_arr.astype(np.float32) / 255.0)
        state.fusion.light_x = lx
        state.fusion.light_y = ly
        state.fusion.light_z = lz
        state = store.save(state)
    return state


@app.delete("/api/projects/{project_id}/background", response_model=ProjectState)
def clear_background(project_id: str, clear_char: bool = True):
    """Close/clear the current background photo and all scene-bound caches & masks."""
    try:
        state = store.get(project_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found")

    pdir = store.project_dir(project_id)
    assets_dir = pdir / "assets"
    for old_bg in assets_dir.glob("bg_original.*"):
        try:
            old_bg.unlink()
        except Exception:
            pass
    for stale in ("bg_preview.jpg", "bg_depth.png", "ai_relit_crop.jpg", "ai_relit_meta.json"):
        sp = assets_dir / stale
        if sp.exists():
            sp.unlink()

    masks_dir = pdir / "masks"
    for lname in VALID_LAYERS:
        lp = masks_dir / f"{lname}.png"
        if lp.exists():
            lp.unlink()

    state.bg_filename = None
    state.bg_width = 0
    state.bg_height = 0
    state.preview_width = 0
    state.preview_height = 0
    state.bbox = None
    state.vlm_analysis = None
    state.has_occlusion_mask = False
    state.has_paint_shadow = False
    state.has_paint_rim = False
    state.has_contact_shadow = False
    state.pose_guide.enabled = False
    state.fusion.has_ai_relight_cache = False
    state.fusion.ai_relight_enabled = False
    state.fusion.depth_occlude_enabled = False
    state.fusion.char_depth_z = 0.5
    state.fusion.light_mode = "directional"
    state.fusion.preserve_original_lighting = False
    state.fusion.light_z = 0.25
    state.fusion.light_hardness = 0.35
    state.fusion.light_warmth = 0.0
    state.fusion.shadow_mode = "none"
    state.fusion.glass_reflection = 0.0
    state.fusion.dof_blur = 0.0
    state.fusion.bloom_strength = 0.0
    state.fusion.film_preset = "none"
    state.color_grading = ColorGrading()
    state.global_effects = GlobalEffects()

    if clear_char:
        for fname in (
            "char_original.png",
            "char_alpha_raw.png",
            "char_cutout.png",
            "char_holes.png",
        ):
            p = assets_dir / fname
            if p.exists():
                p.unlink()
        for dp in assets_dir.glob("char_depth_v*.png"):
            try:
                dp.unlink()
            except Exception:
                pass
        state.char_filename = None
        state.char_width = 0
        state.char_height = 0
        state.has_cutout = False
        state.upscale_factor = 1
        state.transform = CharacterTransform()
        state.cutout_version += 1

    return store.save(state)


@app.post("/api/projects/{project_id}/ambient-sample", response_model=ProjectState)
def resample_ambient(project_id: str):
    try:
        state = store.get(project_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found")
    preview_path = store.project_dir(project_id) / "assets" / "bg_preview.jpg"
    if not preview_path.exists():
        raise HTTPException(status_code=400, detail="Background not uploaded")
    bg_arr = np.array(Image.open(preview_path).convert("RGB"), dtype=np.uint8)

    # Prefer sampling around the character's actual placed position if a character exists
    sample_box = state.bbox
    if state.has_cutout and state.bg_width > 0 and state.bg_height > 0 and state.char_height > 0:
        char_h_frac = max(0.05, min(1.0, state.transform.scale))
        char_aspect = state.char_width / max(1.0, float(state.char_height))
        bg_aspect = state.bg_width / max(1.0, float(state.bg_height))
        char_w_frac = max(0.05, min(1.0, char_h_frac * (char_aspect / bg_aspect)))
        x0 = max(0.0, min(1.0 - char_w_frac, state.transform.cx - char_w_frac * 0.5))
        y0 = max(0.0, min(1.0 - char_h_frac, state.transform.cy - char_h_frac * 0.5))
        from backend.models import BBox
        sample_box = BBox(x=x0, y=y0, w=char_w_frac, h=char_h_frac)

    state.ambient_sample = sample_ambient_around_bbox(bg_arr, sample_box)
    return store.save(state)


def _rebuild_cutout(project_id: str, state: ProjectState) -> ProjectState:
    pdir = store.project_dir(project_id)
    assets = pdir / "assets"
    raw_rgb_path = assets / "char_original.png"
    raw_alpha_path = assets / "char_alpha_raw.png"
    holes_path = assets / "char_holes.png"

    if not raw_rgb_path.exists() or not raw_alpha_path.exists():
        raise HTTPException(status_code=400, detail="Raw cutout alpha not found")

    rgb_u8 = np.array(Image.open(raw_rgb_path).convert("RGB"), dtype=np.uint8)
    alpha_u8 = np.array(Image.open(raw_alpha_path).convert("L"), dtype=np.uint8)
    holes_u8 = (
        np.array(Image.open(holes_path).convert("L"), dtype=np.uint8)
        if holes_path.exists()
        else None
    )

    rgba_u8 = apply_erode_and_postprocess(
        rgb_u8,
        alpha_u8,
        holes_mask_u8=holes_u8,
        erode_px=state.matting.erode_px,
        decontaminate=state.matting.decontaminate,
        remove_islands=state.matting.remove_islands,
    )
    save_rgba_png(rgba_u8, assets / "char_cutout.png")
    state.has_cutout = True
    state.cutout_version += 1
    return store.save(state)


def _save_cutout_to_local(project_id: str, prefix: str = "cutout") -> Path:
    cutout_path = store.project_dir(project_id) / "assets" / "char_cutout.png"
    if not cutout_path.exists():
        raise FileNotFoundError("Character cutout not ready")
    CUTOUTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest = CUTOUTS_DIR / f"{prefix}_{ts}_{project_id}.png"
    if dest.exists():
        dest = CUTOUTS_DIR / f"{prefix}_{ts}_{project_id}_{uuid.uuid4().hex[:4]}.png"
    dest.write_bytes(cutout_path.read_bytes())
    return dest


@app.post("/api/projects/{project_id}/character", response_model=ProjectState)
async def upload_character(
    project_id: str,
    file: UploadFile = File(...),
    auto_matting: bool = True,
):
    try:
        state = store.get(project_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found")

    raw = await file.read()
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw)))
    pdir = store.project_dir(project_id)
    assets = pdir / "assets"
    assets.mkdir(parents=True, exist_ok=True)

    # Clear previous magic-wand holes & stale AI relight / char depth caches on new character upload
    # (Preserve scene background's film preset, bloom, glass reflection & lighting settings!)
    for stale in ("char_holes.png", "ai_relit_crop.jpg", "ai_relit_meta.json"):
        sp = assets / stale
        if sp.exists():
            sp.unlink()
    for dp in assets.glob("char_depth_v*.png"):
        try:
            dp.unlink()
        except Exception:
            pass
    state.fusion.has_ai_relight_cache = False
    state.fusion.ai_relight_enabled = False
    state.upscale_factor = 1

    cw, ch = im.size
    state.char_filename = "char_original.png"
    state.char_width = cw
    state.char_height = ch

    # Place character inside BBox if one was drawn
    if state.bbox is not None:
        state.transform.cx = state.bbox.x + state.bbox.w * 0.5
        state.transform.cy = state.bbox.y + state.bbox.h * 0.5
        state.transform.scale = max(0.1, min(1.5, state.bbox.h))

    if has_meaningful_alpha(im):
        rgba = im.convert("RGBA")
        rgba.convert("RGB").save(assets / "char_original.png", format="PNG")
        rgba.getchannel("A").save(assets / "char_alpha_raw.png", format="PNG")
        state = store.save(state)
        return _rebuild_cutout(project_id, state)
    else:
        rgb = im.convert("RGB")
        rgb.save(assets / "char_original.png", format="PNG")
        # Save full opaque alpha as placeholder until AI matting runs
        full_alpha = Image.new("L", (cw, ch), 255)
        full_alpha.save(assets / "char_alpha_raw.png", format="PNG")
        state = store.save(state)
        if auto_matting:
            return await run_in_threadpool(run_matting, project_id, None)
        return _rebuild_cutout(project_id, state)


@app.delete("/api/projects/{project_id}/character", response_model=ProjectState)
def clear_character(project_id: str, clear_layers: bool = True):
    try:
        state = store.get(project_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found")

    pdir = store.project_dir(project_id)
    assets = pdir / "assets"
    for fname in (
        "char_original.png",
        "char_alpha_raw.png",
        "char_cutout.png",
        "char_holes.png",
        "ai_relit_crop.jpg",
        "ai_relit_meta.json",
    ):
        p = assets / fname
        if p.exists():
            p.unlink()
    for dp in assets.glob("char_depth_v*.png"):
        try:
            dp.unlink()
        except Exception:
            pass
    state.fusion.has_ai_relight_cache = False
    state.fusion.ai_relight_enabled = False
    state.fusion.depth_occlude_enabled = False
    state.fusion.char_depth_z = 0.5

    if clear_layers:
        masks_dir = pdir / "masks"
        for lname in VALID_LAYERS:
            lp = masks_dir / f"{lname}.png"
            if lp.exists():
                lp.unlink()
        state.has_occlusion_mask = False
        state.has_paint_shadow = False
        state.has_paint_rim = False
        state.has_contact_shadow = False

    state.char_filename = None
    state.char_width = 0
    state.char_height = 0
    state.has_cutout = False
    state.upscale_factor = 1
    state.transform = CharacterTransform()
    state.cutout_version += 1
    return store.save(state)


@app.post("/api/projects/{project_id}/matting/run", response_model=ProjectState)
def run_matting(project_id: str, settings: MattingSettings | None = None):
    cfg = load_config()
    try:
        state = store.get(project_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found")

    pdir = store.project_dir(project_id)
    assets = pdir / "assets"
    char_path = assets / "char_original.png"
    if not char_path.exists():
        raise HTTPException(status_code=400, detail="Character image not uploaded")

    if settings is not None:
        state.matting = settings

    rgb_img = Image.open(char_path).convert("RGB")
    use_manga = state.matting.mode == "manga_solid" or (
        state.matting.mode == "auto" and is_bw_manga_white_bg(rgb_img)
    )
    if use_manga:
        alpha_u8 = predict_manga_solid_alpha(rgb_img)
    else:
        alpha_u8 = matting_engine.predict_alpha(
            rgb_img,
            model_id=state.matting.model_id or cfg.matting_model,
            resolution=state.matting.resolution or cfg.matting_resolution,
            auto_unload=cfg.auto_unload_vram,
        )
    Image.fromarray(alpha_u8, mode="L").save(assets / "char_alpha_raw.png", format="PNG")
    # Reset holes when re-running full matting
    holes_path = assets / "char_holes.png"
    if holes_path.exists():
        holes_path.unlink()
    _clear_matting_undo(project_id)

    state = store.save(state)
    return _rebuild_cutout(project_id, state)


@app.post("/api/projects/{project_id}/matting/postprocess", response_model=ProjectState)
def postprocess_matting(project_id: str, settings: MattingSettings):
    try:
        state = store.get(project_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found")
    state.matting = settings
    state = store.save(state)
    return _rebuild_cutout(project_id, state)


@app.post("/api/projects/{project_id}/matting/magic-wand")
def apply_magic_wand(project_id: str, req: MagicWandRequest):
    try:
        state = store.get(project_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found")

    pdir = store.project_dir(project_id)
    assets = pdir / "assets"
    rgb_path = assets / "char_original.png"
    cutout_path = assets / "char_cutout.png"
    holes_path = assets / "char_holes.png"
    if not rgb_path.exists() or not cutout_path.exists():
        raise HTTPException(status_code=400, detail="Character cutout not ready")

    rgb_u8 = np.array(Image.open(rgb_path).convert("RGB"), dtype=np.uint8)
    cur_alpha_u8 = np.array(Image.open(cutout_path).convert("RGBA").getchannel("A"), dtype=np.uint8)
    existing_holes = (
        np.array(Image.open(holes_path).convert("L"), dtype=np.uint8)
        if holes_path.exists()
        else np.zeros_like(cur_alpha_u8)
    )

    _push_matting_undo(project_id, assets)
    updated_holes, removed = magic_wand_punch(
        rgb_u8,
        cur_alpha_u8,
        existing_holes,
        x_norm=req.x,
        y_norm=req.y,
        tolerance=req.tolerance,
        expand_px=req.expand_px,
    )
    Image.fromarray(updated_holes, mode="L").save(holes_path, format="PNG")
    state = _rebuild_cutout(project_id, state)
    return {
        "state": state,
        "removed_pixels": removed,
        "undo_count": len(_MATTING_UNDO.get(project_id, [])),
    }


@app.post("/api/projects/{project_id}/matting/undo")
def undo_matting_edit(project_id: str):
    """Undo the last magic-wand punch or matting restore/erase brush stroke."""
    try:
        state = store.get(project_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found")

    stack = _MATTING_UNDO.get(project_id)
    if not stack:
        return {"state": state, "undone": False, "undo_count": 0}

    prev_alpha, prev_holes = stack.pop()
    assets = store.project_dir(project_id) / "assets"
    Image.fromarray(prev_alpha, mode="L").save(assets / "char_alpha_raw.png", format="PNG")
    holes_path = assets / "char_holes.png"
    if prev_holes is not None:
        Image.fromarray(prev_holes, mode="L").save(holes_path, format="PNG")
    elif holes_path.exists():
        holes_path.unlink()

    state = _rebuild_cutout(project_id, state)
    return {"state": state, "undone": True, "undo_count": len(stack)}


@app.post("/api/projects/{project_id}/matting/alpha-brush")
def apply_matting_alpha_brush(project_id: str, payload: dict):
    """Paint directly on the character's raw alpha / holes mask to restore or erase cutout areas."""
    import cv2

    try:
        state = store.get(project_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found")

    points = payload.get("points") or []
    if not isinstance(points, list) or len(points) == 0:
        raise HTTPException(status_code=400, detail="No brush points provided")

    mode = str(payload.get("mode") or "restore")
    radius_norm = float(payload.get("radius_norm") or 0.03)

    assets = store.project_dir(project_id) / "assets"
    alpha_path = assets / "char_alpha_raw.png"
    holes_path = assets / "char_holes.png"
    if not alpha_path.exists():
        raise HTTPException(status_code=400, detail="Character cutout not ready")

    _push_matting_undo(project_id, assets)

    alpha_u8 = np.array(Image.open(alpha_path).convert("L"), dtype=np.uint8)
    h, w = alpha_u8.shape[:2]
    holes_u8 = (
        np.array(Image.open(holes_path).convert("L"), dtype=np.uint8)
        if holes_path.exists()
        else np.zeros((h, w), dtype=np.uint8)
    )

    radius_px = max(2, int(round(radius_norm * max(w, h))))
    stroke_mask = np.zeros((h, w), dtype=np.uint8)

    pts_px: list[tuple[int, int]] = []
    for pt in points:
        if not isinstance(pt, dict):
            continue
        u = float(pt.get("u", -1.0))
        v = float(pt.get("v", -1.0))
        px = int(round(u * w))
        py = int(round(v * h))
        pts_px.append((px, py))

    for i, p in enumerate(pts_px):
        cv2.circle(stroke_mask, p, radius_px, 255, thickness=-1, lineType=cv2.LINE_AA)
        if i > 0:
            cv2.line(stroke_mask, pts_px[i - 1], p, 255, thickness=radius_px * 2, lineType=cv2.LINE_AA)

    if mode == "restore":
        # Restore original character pixels & clear magic-wand holes under stroke
        alpha_u8 = np.maximum(alpha_u8, stroke_mask)
        holes_u8[stroke_mask > 127] = 0
        Image.fromarray(alpha_u8, mode="L").save(alpha_path, format="PNG")
        if int(holes_u8.max()) > 0:
            Image.fromarray(holes_u8, mode="L").save(holes_path, format="PNG")
        elif holes_path.exists():
            holes_path.unlink()
    else:
        holes_u8 = np.maximum(holes_u8, stroke_mask)
        Image.fromarray(holes_u8, mode="L").save(holes_path, format="PNG")

    state = _rebuild_cutout(project_id, state)
    return {
        "state": state,
        "undo_count": len(_MATTING_UNDO.get(project_id, [])),
    }


@app.post("/api/projects/{project_id}/matting/magic-wand/reset", response_model=ProjectState)
def reset_magic_wand(project_id: str):
    try:
        state = store.get(project_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found")
    assets = store.project_dir(project_id) / "assets"
    holes_path = assets / "char_holes.png"
    if holes_path.exists():
        _push_matting_undo(project_id, assets)
        holes_path.unlink()
    return _rebuild_cutout(project_id, state)


@app.post("/api/projects/{project_id}/matting/unload")
def unload_matting():
    matting_engine.unload()
    return {"ok": True, "matting_loaded": False}


@app.put("/api/projects/{project_id}/layers/{layer_name}", response_model=ProjectState)
async def upload_layer(project_id: str, layer_name: str, file: UploadFile = File(...)):
    if layer_name not in VALID_LAYERS:
        raise HTTPException(status_code=400, detail=f"Invalid layer: {layer_name}")
    try:
        state = store.get(project_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found")

    masks_dir = store.project_dir(project_id) / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)
    raw = await file.read()
    (masks_dir / f"{layer_name}.png").write_bytes(raw)

    flag_map = {
        "occlusion": "has_occlusion_mask",
        "paint_shadow": "has_paint_shadow",
        "paint_rim": "has_paint_rim",
        "contact_shadow": "has_contact_shadow",
    }
    setattr(state, flag_map[layer_name], True)
    return store.save(state)


@app.delete("/api/projects/{project_id}/layers/{layer_name}", response_model=ProjectState)
def clear_layer(project_id: str, layer_name: str):
    if layer_name not in VALID_LAYERS:
        raise HTTPException(status_code=400, detail=f"Invalid layer: {layer_name}")
    try:
        state = store.get(project_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found")

    p = store.project_dir(project_id) / "masks" / f"{layer_name}.png"
    if p.exists():
        p.unlink()
    flag_map = {
        "occlusion": "has_occlusion_mask",
        "paint_shadow": "has_paint_shadow",
        "paint_rim": "has_paint_rim",
        "contact_shadow": "has_contact_shadow",
    }
    setattr(state, flag_map[layer_name], False)
    return store.save(state)


@app.get("/api/projects/{project_id}/files/{rel_path:path}")
def get_project_file(project_id: str, rel_path: str):
    pdir = store.project_dir(project_id).resolve()
    target = (pdir / rel_path).resolve()
    if not str(target).startswith(str(pdir)) or not target.exists():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(
        target,
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


@app.post("/api/projects/{project_id}/vlm/analyze", response_model=ProjectState)
async def vlm_analyze(project_id: str, req: VLMAnalyzeRequest):
    cfg = load_config()
    try:
        state = store.get(project_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found")

    preview_path = store.project_dir(project_id) / "assets" / "bg_preview.jpg"
    if not preview_path.exists():
        raise HTTPException(status_code=400, detail="请先导入实景底图")

    intent = req.intent_text.strip() or state.intent_text
    state.intent_text = intent

    pose_hint = req.pose_prompt_hint.strip()
    if not pose_hint and state.pose_guide.enabled:
        pm = get_pose_meta(state.pose_guide.pose_id)
        if pm:
            pose_hint = str(pm.get("prompt_tags") or "")

    # Sample ambient around pose_guide or bbox right before VLM analysis
    bg_arr = np.array(Image.open(preview_path).convert("RGB"), dtype=np.uint8)
    state.ambient_sample = sample_ambient_around_bbox(bg_arr, state.bbox)

    wf_ctx = extract_workflow_prompt_context(state.gen_params.workflow_id, cfg)

    try:
        analysis = await analyze_scene_with_vlm(
            bg_path=preview_path,
            bbox=state.bbox,
            intent_text=intent,
            ambient=state.ambient_sample,
            cfg=cfg,
            prompt_style=req.prompt_style,
            pose_prompt_hint=pose_hint,
            use_local_fallback=req.use_local_fallback,
            workflow_context=wf_ctx,
            camera_pitch=req.camera_pitch,
            project_dir=store.project_dir(project_id),
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))

    state.vlm_analysis = analysis
    state.gen_params.prompt_style = req.prompt_style
    state.gen_params.camera_pitch = req.camera_pitch
    state.gen_params.positive_prompt = analysis.positive_prompt
    state.gen_params.negative_prompt = analysis.negative_prompt
    state.gen_params.face_positive_prompt = analysis.face_positive_prompt
    state.gen_params.hand_positive_prompt = analysis.hand_positive_prompt
    if state.recommended_gen_size and "x" in state.recommended_gen_size:
        rw, rh = state.recommended_gen_size.split("x", 1)
        state.gen_params.width = int(rw)
        state.gen_params.height = int(rh)
    return store.save(state)


@app.post("/api/projects/{project_id}/camera/estimate", response_model=ProjectState)
def estimate_project_camera(project_id: str):
    """Fast local geometric camera pitch & horizon estimation without calling VLM API."""
    from backend.core.camera_calib import camera_calib_engine
    from backend.models import VLMAnalysisResult, VLMCameraInfo, VLMLightingInfo
    from backend.services.vlm_service import CAMERA_ANGLE_TAGS

    cfg = load_config()
    try:
        state = store.get(project_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found")

    preview_path = store.project_dir(project_id) / "assets" / "bg_preview.jpg"
    if not preview_path.exists():
        raise HTTPException(status_code=400, detail="请先导入实景底图")

    cam_geo = camera_calib_engine.estimate_camera(
        preview_path,
        bbox=state.bbox,
        project_dir=store.project_dir(project_id),
        auto_unload=cfg.auto_unload_vram,
    )
    eff_pitch = cam_geo["pitch_level"]
    pitch_short = {
        "high": "俯拍",
        "slight_high": "微俯",
        "eye_level": "平视",
        "low": "仰拍",
    }[eff_pitch]
    cam_info = VLMCameraInfo(
        pitch_level=eff_pitch,
        pitch_deg=float(cam_geo.get("pitch_deg", 0.0)),
        horizon_y=float(cam_geo.get("horizon_y", 0.5)),
        calib_source=str(cam_geo.get("source", "")),
        angle=pitch_short,
        height=f"地平线 {int(round(float(cam_geo.get('horizon_y', 0.5)) * 100))}%",
        perspective_tags=", ".join(CAMERA_ANGLE_TAGS[eff_pitch]["pos"]),
        summary=cam_geo.get("hint_zh", ""),
    )

    if state.vlm_analysis is not None:
        state.vlm_analysis.camera = cam_info
    else:
        state.vlm_analysis = VLMAnalysisResult(
            lighting=VLMLightingInfo(),
            camera=cam_info,
            positive_prompt=state.gen_params.positive_prompt,
            negative_prompt=state.gen_params.negative_prompt,
            face_positive_prompt=state.gen_params.face_positive_prompt,
            hand_positive_prompt=state.gen_params.hand_positive_prompt,
            source="local_heuristic",
        )
    return store.save(state)


@app.get("/api/comfyui/loras")
def get_comfyui_loras():
    return {"loras": list_local_loras(load_config())}


@app.get("/api/comfyui/models")
async def get_comfyui_models():
    return await fetch_comfyui_models(load_config())


@app.get("/api/comfyui/workflows")
def get_comfyui_workflows():
    return {"workflows": list_workflow_templates(load_config())}


@app.post("/api/comfyui/workflows")
async def upload_comfyui_workflow(
    file: UploadFile = File(...),
    name: str = Form(""),
):
    raw = await file.read()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="工作流文件必须是 UTF-8 编码的 JSON")
    wf_name = name.strip() or Path(file.filename or "自定义工作流").stem
    try:
        meta = save_custom_workflow(wf_name, text)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"workflow": meta, "workflows": list_workflow_templates(load_config())}


@app.delete("/api/comfyui/workflows/{workflow_id}")
def remove_comfyui_workflow(workflow_id: str):
    if not delete_custom_workflow(workflow_id):
        raise HTTPException(status_code=404, detail="未找到可删除的自定义工作流")
    return {"ok": True, "workflows": list_workflow_templates(load_config())}


@app.get("/api/comfyui/recent")
async def get_comfyui_recent(limit: int = 12):
    return {"items": await list_recent_comfyui_outputs(load_config(), limit=max(1, min(32, limit)))}


@app.get("/api/comfyui/recent/file")
def get_comfyui_recent_file(rel_path: str):
    target = resolve_comfyui_output_file(load_config(), rel_path)
    if target is None:
        raise HTTPException(status_code=404, detail="ComfyUI 输出文件不存在")
    return FileResponse(target)


@app.post(
    "/api/projects/{project_id}/candidates/import-comfyui",
    response_model=ProjectState,
)
async def import_comfyui_recent_candidate(
    project_id: str,
    payload: dict,
):
    try:
        state = store.get(project_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found")

    rel_path = str(payload.get("rel_path") or "").strip()
    select_now = bool(payload.get("select_now", False))
    target = resolve_comfyui_output_file(load_config(), rel_path)
    if target is None:
        raise HTTPException(status_code=404, detail="未找到指定的 ComfyUI 输出图片")

    pdir = store.project_dir(project_id)
    cand_dir = pdir / "candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)
    cid = uuid.uuid4().hex[:8]
    fname = f"comfy_{cid}.png"
    out_path = cand_dir / fname
    out_path.write_bytes(target.read_bytes())
    with Image.open(out_path) as im_chk:
        iw, ih = im_chk.size

    cand = GeneratedCandidate(
        id=cid,
        filename=fname,
        rel_path=f"candidates/{fname}",
        seed=0,
        width=iw,
        height=ih,
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    state.candidates.insert(0, cand)
    state = store.save(state)
    if select_now:
        return await select_candidate(project_id, cid, auto_matting=True)
    return state


@app.get("/api/poses")
def get_poses():
    return {"poses": list_poses()}


@app.get("/api/poses/{pose_id}/{filename}")
def get_pose_file(pose_id: str, filename: str):
    if filename not in ("mannequin.png", "pose.png", "depth.png"):
        raise HTTPException(status_code=400, detail="Unsupported pose asset")
    pdir = resolve_pose_dir(pose_id)
    if pdir is None or not (pdir / filename).exists():
        raise HTTPException(status_code=404, detail="Pose asset not found")
    return FileResponse(pdir / filename, media_type="image/png")


@app.post("/api/poses/custom")
async def upload_custom_pose(
    file: UploadFile = File(...),
    name: str = Form(""),
    prompt_tags: str = Form(""),
):
    raw = await file.read()
    pose_name = name.strip() or Path(file.filename or "自定义动作").stem
    try:
        meta = save_custom_pose(raw, name=pose_name, prompt_tags=prompt_tags)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"导入参考动作失败: {e}")
    return {"pose": meta, "poses": list_poses()}


@app.delete("/api/poses/{pose_id}")
def remove_custom_pose(pose_id: str):
    if not delete_custom_pose(pose_id):
        raise HTTPException(status_code=404, detail="未找到可删除的自定义动作")
    return {"ok": True, "poses": list_poses()}


@app.post("/api/comfyui/open")
def comfyui_open():
    cfg = load_config()
    url = cfg.comfyui_url.rstrip("/")
    webbrowser.open(url)
    return {"ok": True, "url": url}


@app.post("/api/comfyui/free")
async def comfyui_free():
    cfg = load_config()
    ok = await free_comfyui_vram(cfg.comfyui_url)
    return {"ok": ok}


@app.post("/api/projects/{project_id}/generate")
async def start_generation(project_id: str, params: GenerationParams):
    cfg = load_config()
    try:
        state = store.get(project_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found")

    if params.provider == "cloud":
        raise HTTPException(
            status_code=501,
            detail="云端生图适配器接口已预留，当前版本请使用本地 ComfyUI 模式",
        )

    if not params.positive_prompt.strip():
        raise HTTPException(status_code=400, detail="正面提示词不能为空")

    state.gen_params = params
    store.save(state)

    def _on_candidate(cand: GeneratedCandidate) -> None:
        cur = store.get(project_id)
        cur.candidates.insert(0, cand)
        store.save(cur)

    job = job_manager.start_comfyui_batch(
        project_id=project_id,
        project_dir=store.project_dir(project_id),
        params=params,
        cfg=cfg,
        on_candidate_saved=_on_candidate,
        pose_guide=state.pose_guide,
    )
    return job.to_dict()


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str):
    job = job_manager.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job.to_dict()


@app.post(
    "/api/projects/{project_id}/candidates/{candidate_id}/select",
    response_model=ProjectState,
)
async def select_candidate(
    project_id: str,
    candidate_id: str,
    auto_matting: bool = True,
):
    try:
        state = store.get(project_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found")

    cand = next((c for c in state.candidates if c.id == candidate_id), None)
    if not cand:
        raise HTTPException(status_code=404, detail="Candidate not found")

    pdir = store.project_dir(project_id)
    cand_path = pdir / cand.rel_path
    if not cand_path.exists():
        raise HTTPException(status_code=404, detail="Candidate image file missing")

    assets = pdir / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    for stale in ("char_holes.png", "ai_relit_crop.jpg", "ai_relit_meta.json"):
        sp = assets / stale
        if sp.exists():
            sp.unlink()
    for dp in assets.glob("char_depth_v*.png"):
        try:
            dp.unlink()
        except Exception:
            pass
    state.fusion.has_ai_relight_cache = False
    state.fusion.ai_relight_enabled = False
    state.fusion.light_mode = "directional"
    state.fusion.preserve_original_lighting = False
    state.fusion.light_z = 0.25
    state.fusion.light_hardness = 0.35
    state.fusion.light_warmth = 0.0
    state.fusion.shadow_mode = "none"
    state.fusion.glass_reflection = 0.0
    state.fusion.dof_blur = 0.0
    state.fusion.bloom_strength = 0.0
    state.fusion.film_preset = "none"
    state.color_grading = ColorGrading()
    state.global_effects = GlobalEffects()

    with Image.open(cand_path) as im:
        rgb = im.convert("RGB")
        cw, ch = rgb.size
        rgb.save(assets / "char_original.png", format="PNG")
        Image.new("L", (cw, ch), 255).save(assets / "char_alpha_raw.png", format="PNG")

    state.char_filename = "char_original.png"
    state.char_width = cw
    state.char_height = ch
    # 1:1 in-place replacement of pose mannequin when active; otherwise fall back to BBox
    if state.pose_guide and state.pose_guide.enabled:
        state.transform.cx = state.pose_guide.cx
        state.transform.cy = state.pose_guide.cy
        state.transform.scale = max(0.08, min(1.8, state.pose_guide.scale))
        state.transform.rotation = state.pose_guide.rotation
        state.transform.flip_x = state.pose_guide.flip_x
    elif state.bbox is not None:
        state.transform.cx = state.bbox.x + state.bbox.w * 0.5
        state.transform.cy = state.bbox.y + state.bbox.h * 0.5
        state.transform.scale = max(0.1, min(1.5, state.bbox.h))
    state = store.save(state)

    if auto_matting:
        state = await run_in_threadpool(run_matting, project_id, None)
    else:
        state = _rebuild_cutout(project_id, state)

    try:
        _save_cutout_to_local(project_id, prefix="cutout")
    except Exception:
        pass
    return state


@app.delete(
    "/api/projects/{project_id}/candidates/{candidate_id}",
    response_model=ProjectState,
)
def delete_candidate(project_id: str, candidate_id: str):
    try:
        state = store.get(project_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found")
    cand = next((c for c in state.candidates if c.id == candidate_id), None)
    if cand:
        p = store.project_dir(project_id) / cand.rel_path
        if p.exists():
            p.unlink()
        state.candidates = [c for c in state.candidates if c.id != candidate_id]
        state = store.save(state)
    return state


@app.post("/api/projects/{project_id}/character/upscale", response_model=ProjectState)
async def upscale_character(project_id: str, req: UpscaleRequest):
    cfg = load_config()
    if resolve_effective_backend(cfg.inference_backend) == "onnx":
        raise HTTPException(
            status_code=400,
            detail="当前处于 ONNX 轻量版模式，清晰度超分需在「设置 → 推理方案」中切换为 PyTorch 满血版",
        )
    try:
        state = store.get(project_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found")

    assets = store.project_dir(project_id) / "assets"
    orig_path = assets / "char_original.png"
    alpha_path = assets / "char_alpha_raw.png"
    holes_path = assets / "char_holes.png"
    if not orig_path.exists() or not alpha_path.exists():
        raise HTTPException(status_code=400, detail="请先导入角色素材")

    # Free matting/SAM VRAM before upscaling
    if matting_engine.is_loaded:
        matting_engine.unload()
    if sam_engine.is_loaded:
        sam_engine.unload()

    def _do_upscale():
        rgb_img = Image.open(orig_path).convert("RGB")
        up_rgb = anime_upscaler.upscale_rgb(
            rgb_img,
            comfyui_dir=cfg.comfyui_dir,
            scale=req.scale,
            auto_unload=cfg.auto_unload_vram,
        )
        nw, nh = up_rgb.size
        up_rgb.save(orig_path, format="PNG")
        alpha_img = Image.open(alpha_path).convert("L").resize((nw, nh), Image.Resampling.LANCZOS)
        alpha_img.save(alpha_path, format="PNG")
        if holes_path.exists():
            holes_img = Image.open(holes_path).convert("L").resize((nw, nh), Image.Resampling.BILINEAR)
            holes_img.save(holes_path, format="PNG")
        return nw, nh

    try:
        nw, nh = await run_in_threadpool(_do_upscale)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"角色超分失败: {e}")

    state.char_width = nw
    state.char_height = nh
    state.upscale_factor = min(8, state.upscale_factor * req.scale)
    state = store.save(state)
    return _rebuild_cutout(project_id, state)


@app.post("/api/projects/{project_id}/sam/predict")
async def sam_predict_occlusion(project_id: str, req: SamPredictRequest):
    try:
        state = store.get(project_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found")

    pdir = store.project_dir(project_id)
    bg_path = pdir / "assets" / "bg_preview.jpg"
    if not bg_path.exists():
        raise HTTPException(status_code=400, detail="请先导入实景底图")

    if req.mode == "sam" and matting_engine.is_loaded:
        matting_engine.unload()

    pts = [(p.x, p.y, p.label) for p in req.points]
    try:
        # mask: 255 = selected foreground occluder (will hide character)
        occ_region = await run_in_threadpool(
            sam_engine.predict_mask,
            bg_path,
            pts,
            req.mode,
            req.feather_px,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"SAM 前景分割失败: {e}")

    area_px = int(np.sum(occ_region > 127))
    if req.commit:
        masks_dir = pdir / "masks"
        masks_dir.mkdir(parents=True, exist_ok=True)
        occ_path = masks_dir / "occlusion.png"
        h, w = occ_region.shape[:2]
        if occ_path.exists():
            cur = np.array(
                Image.open(occ_path).convert("L").resize((w, h), Image.Resampling.BILINEAR),
                dtype=np.float32,
            ) / 255.0
        else:
            cur = np.ones((h, w), dtype=np.float32)

        # Multiply existing occlusion visibility by (1 - occ_region)
        inv = 1.0 - (occ_region.astype(np.float32) / 255.0)
        updated_occ = np.clip(cur * inv * 255.0, 0, 255).astype(np.uint8)
        Image.fromarray(updated_occ, mode="L").save(occ_path, format="PNG")
        state.has_occlusion_mask = True
        state = store.save(state)

    return {"state": state, "selected_pixels": area_px}


@app.post("/api/projects/{project_id}/sam/unload")
def sam_unload():
    sam_engine.unload()
    return {"ok": True}


@app.get("/api/projects/{project_id}/bundle")
def export_project_bundle(project_id: str):
    """Export project.json + assets + masks + candidates as a portable .zip bundle."""
    try:
        state = store.get(project_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found")

    pdir = store.project_dir(project_id)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for sub in ("project.json", "assets", "masks", "candidates"):
            target = pdir / sub
            if not target.exists():
                continue
            if target.is_file():
                zf.write(target, arcname=target.name)
            else:
                for f in target.rglob("*"):
                    if f.is_file():
                        zf.write(f, arcname=f.relative_to(pdir).as_posix())
    buf.seek(0)
    safe_name = f"project_{project_id}.zip"
    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}"'},
    )


@app.post("/api/projects/import-bundle", response_model=ProjectState)
async def import_project_bundle(file: UploadFile = File(...)):
    """Import a previously exported .zip project bundle as a new editable project."""
    raw = await file.read()
    new_id = uuid.uuid4().hex[:10]
    pdir = store.project_dir(new_id)
    pdir.mkdir(parents=True, exist_ok=True)

    try:
        with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
            for member in zf.namelist():
                norm = Path(member)
                if norm.is_absolute() or ".." in norm.parts:
                    continue
                dest = (pdir / norm).resolve()
                if not str(dest).startswith(str(pdir.resolve())):
                    continue
                if member.endswith("/"):
                    dest.mkdir(parents=True, exist_ok=True)
                else:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(zf.read(member))
    except Exception as e:
        store.delete(new_id)
        raise HTTPException(status_code=400, detail=f"无效的工程包 ZIP: {e}")

    sp = pdir / "project.json"
    if not sp.exists():
        store.delete(new_id)
        raise HTTPException(status_code=400, detail="工程包缺少 project.json")

    state = ProjectState.model_validate_json(sp.read_text(encoding="utf-8"))
    state.id = new_id
    state.name = f"{state.name} (导入)"
    return store.save(state)


@app.get("/api/projects/{project_id}/depth/bg")
async def get_bg_depth_map(project_id: str):
    """Compute (once) and return cached background depth map PNG for live Step 2 depth occlusion."""
    cfg = load_config()
    try:
        state = store.get(project_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found")
    pdir = store.project_dir(project_id)
    preview_path = pdir / "assets" / "bg_preview.jpg"
    if not preview_path.exists() and state.bg_filename:
        preview_path = pdir / "assets" / state.bg_filename
    if not preview_path.exists():
        raise HTTPException(status_code=400, detail="Background not uploaded")
    bg_pil = Image.open(preview_path).convert("RGB")
    await run_in_threadpool(ensure_bg_depth, pdir, bg_pil, cfg.auto_unload_vram)
    depth_path = pdir / "assets" / "bg_depth.png"
    return FileResponse(
        depth_path,
        media_type="image/png",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


@app.post("/api/projects/{project_id}/fusion/preview")
def fusion_preview(project_id: str, payload: dict | None = None):
    """Render fast WYSIWYG Route 1 (+ optional Route 2) fusion preview JPEG.

    Accepts either {fusion, transform, global_effects} or a bare FusionSettings dict.
    """
    try:
        state = store.get(project_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found")
    if payload:
        if any(k in payload for k in ("fusion", "transform", "global_effects")):
            req = FusionPreviewRequest.model_validate(payload)
            if req.fusion is not None:
                state.fusion = req.fusion
            if req.transform is not None:
                state.transform = req.transform
            if req.global_effects is not None:
                state.global_effects = req.global_effects
        else:
            state.fusion = FusionSettings.model_validate(payload)
    pdir = store.project_dir(project_id)
    try:
        jpeg_bytes = render_fusion_preview_jpeg(pdir, state, max_side=1800)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"融合预览渲染失败: {e}")
    return Response(content=jpeg_bytes, media_type="image/jpeg")


@app.post("/api/projects/{project_id}/fusion/auto-light", response_model=ProjectState)
def fusion_auto_light(project_id: str):
    """Re-estimate dominant light handle (x, y) from background photo."""
    try:
        state = store.get(project_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found")
    preview_path = store.project_dir(project_id) / "assets" / "bg_preview.jpg"
    if not preview_path.exists():
        raise HTTPException(status_code=400, detail="Background not uploaded")
    bg_arr = np.array(Image.open(preview_path).convert("RGB"), dtype=np.float32) / 255.0
    lx, ly, lz = estimate_auto_light(bg_arr)
    state.fusion.light_x = lx
    state.fusion.light_y = ly
    state.fusion.light_z = lz
    return store.save(state)


@app.post("/api/projects/{project_id}/fusion/ai-relight", response_model=ProjectState)
async def fusion_ai_relight(project_id: str):
    """Run Route 2 (IC-Light fbc) to compute & cache real environment light field (~4s)."""
    cfg = load_config()
    if resolve_effective_backend(cfg.inference_backend) == "onnx":
        raise HTTPException(
            status_code=400,
            detail="当前处于 ONNX 轻量版模式，IC-Light 环境补光需在「设置 → 推理方案」中切换为 PyTorch 满血版",
        )
    try:
        state = store.get(project_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found")
    # Free other heavy local VRAM before running IC-Light
    matting_engine.unload()
    sam_engine.unload()
    depth_engine.unload()
    pdir = store.project_dir(project_id)
    try:
        await run_in_threadpool(compute_ai_relight_cache, pdir, state, cfg.auto_unload_vram)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"AI 环境光场计算失败: {e}")
    state.fusion.has_ai_relight_cache = True
    state.fusion.ai_relight_enabled = True
    state.fusion.light_mode = "directional"
    state.fusion.preserve_original_lighting = False
    return store.save(state)


@app.post("/api/projects/{project_id}/fusion/unload")
def fusion_unload(project_id: str):
    depth_engine.unload()
    da3_engine.unload()
    dsine_engine.unload()
    iclight_engine.unload()
    return {"ok": True}


@app.post("/api/projects/{project_id}/export")
def export_project(project_id: str, req: ExportRequest):
    try:
        state = store.get(project_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found")
    pdir = store.project_dir(project_id)
    out_path = compose_export(pdir, state, req)
    rel = out_path.relative_to(pdir).as_posix()
    return {
        "ok": True,
        "filename": out_path.name,
        "path": str(out_path.resolve()),
        "url": f"/api/projects/{project_id}/files/{rel}",
    }


@app.post("/api/projects/{project_id}/psd/inspect")
async def psd_inspect(project_id: str, file: UploadFile = File(...)):
    """Upload a .psd file temporarily and return its canvas size and layer list with thumbnails."""
    try:
        store.get(project_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found")

    if not (file.filename or "").lower().endswith(".psd"):
        raise HTTPException(status_code=400, detail="请上传 .psd 格式文件")

    raw = await file.read()
    pdir = store.project_dir(project_id)
    tmp_dir = pdir / "tmp_psd"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    # Clean old staged PSDs in this project to avoid disk growth
    for old in tmp_dir.glob("*.psd"):
        try:
            old.unlink()
        except Exception:
            pass
    token = uuid.uuid4().hex[:12]
    staged_path = tmp_dir / f"{token}.psd"
    staged_path.write_bytes(raw)

    try:
        info = await run_in_threadpool(inspect_psd, staged_path)
    except Exception as exc:
        staged_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"解析 PSD 失败: {exc}") from exc

    return {
        "psd_token": token,
        "filename": file.filename or "import.psd",
        **info,
    }


@app.post("/api/projects/{project_id}/psd/import", response_model=ProjectState)
async def psd_import(project_id: str, req: PsdImportRequest):
    """Import selected character layer and/or background from a previously inspected .psd."""
    try:
        state = store.get(project_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found")

    pdir = store.project_dir(project_id)
    staged_path = pdir / "tmp_psd" / f"{req.psd_token}.psd"
    if not staged_path.is_file():
        raise HTTPException(status_code=404, detail="PSD 临时文件已过期，请重新导入")

    if req.char_layer_index is None and req.bg_mode == "none":
        raise HTTPException(status_code=400, detail="请至少选择一个角色图层或底图")

    try:
        extracted = await run_in_threadpool(
            extract_psd_import,
            staged_path,
            req.char_layer_index,
            req.bg_mode,
            req.bg_layer_index,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"提取 PSD 图层失败: {exc}") from exc
    finally:
        try:
            staged_path.unlink(missing_ok=True)
        except Exception:
            pass

    assets = pdir / "assets"
    assets.mkdir(parents=True, exist_ok=True)

    # 1. Import background (if requested and available)
    bg_img = extracted.get("bg_img")
    if bg_img is not None:
        bw, bh = bg_img.size
        bg_path = assets / "bg_original.png"
        bg_img.save(bg_path, format="PNG")
        # Generate preview jpeg matching upload_background convention
        preview_im = bg_img.copy()
        max_prev = 1800
        if max(bw, bh) > max_prev:
            ratio = max_prev / float(max(bw, bh))
            preview_im = preview_im.resize(
                (max(1, int(round(bw * ratio))), max(1, int(round(bh * ratio)))),
                Image.Resampling.LANCZOS,
            )
        preview_path = assets / "bg_preview.jpg"
        preview_im.save(preview_path, format="JPEG", quality=92, subsampling=0)
        # Clear scene-bound stale caches
        for stale in ("bg_depth.png", "ai_relit_crop.jpg", "ai_relit_meta.json"):
            sp = assets / stale
            if sp.exists():
                sp.unlink()
        state.bg_filename = "bg_original.png"
        state.bg_width = bw
        state.bg_height = bh
        state.preview_width, state.preview_height = preview_im.size
        bg_arr = np.array(preview_im.convert("RGB"), dtype=np.uint8)
        state.ambient_sample = sample_ambient_around_bbox(bg_arr, state.bbox)
        lx, ly, lz = estimate_auto_light(bg_arr.astype(np.float32) / 255.0)
        state.fusion.light_x = lx
        state.fusion.light_y = ly
        state.fusion.light_z = lz

    # 2. Import character layer (preserving PSD placement coordinates)
    char_img = extracted.get("char_img")
    if char_img is not None:
        for stale in ("char_holes.png", "ai_relit_crop.jpg", "ai_relit_meta.json"):
            sp = assets / stale
            if sp.exists():
                sp.unlink()
        for dp in assets.glob("char_depth_v*.png"):
            try:
                dp.unlink()
            except Exception:
                pass
        state.fusion.has_ai_relight_cache = False
        state.fusion.ai_relight_enabled = False
        state.upscale_factor = 1

        cw, ch = char_img.size
        state.char_filename = "char_original.png"
        state.char_width = cw
        state.char_height = ch

        tf = extracted.get("transform")
        if tf is not None and bg_img is not None:
            state.transform = CharacterTransform(
                cx=tf["cx"],
                cy=tf["cy"],
                scale=tf["scale"],
                rotation=0.0,
                flip_x=False,
            )

        if has_meaningful_alpha(char_img):
            rgba = char_img.convert("RGBA")
            rgba.convert("RGB").save(assets / "char_original.png", format="PNG")
            rgba.getchannel("A").save(assets / "char_alpha_raw.png", format="PNG")
            state = store.save(state)
            return _rebuild_cutout(project_id, state)
        else:
            rgb = char_img.convert("RGB")
            rgb.save(assets / "char_original.png", format="PNG")
            Image.new("L", (cw, ch), 255).save(assets / "char_alpha_raw.png", format="PNG")
            state = store.save(state)
            if req.auto_matting:
                return await run_in_threadpool(run_matting, project_id, None)
            return _rebuild_cutout(project_id, state)

    return store.save(state)


@app.post("/api/projects/{project_id}/export/psd")
def export_project_psd(project_id: str, req: PsdExportRequest):
    """Export layered .psd (aligned for Photoshop round-trip editing)."""
    try:
        state = store.get(project_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found")

    pdir = store.project_dir(project_id)
    assets = pdir / "assets"
    exports_dir = pdir / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    layers: list[PsdLayerSpec] = []

    if req.mode == "cutout_only" or not state.bg_filename:
        cutout_path = assets / "char_cutout.png"
        orig_path = assets / "char_original.png"
        if not cutout_path.exists():
            raise HTTPException(status_code=400, detail="当前没有可导出的角色抠图")
        cutout_arr = np.array(Image.open(cutout_path).convert("RGBA"), dtype=np.uint8)
        out_h, out_w = int(cutout_arr.shape[0]), int(cutout_arr.shape[1])
        if orig_path.exists():
            orig_arr = np.array(Image.open(orig_path).convert("RGBA"), dtype=np.uint8)
            layers.append(
                PsdLayerSpec(
                    name="原图（未抠图）",
                    image=orig_arr,
                    blend_mode="normal",
                    opacity=255,
                    visible=False,
                    trim_transparent=False,
                )
            )
        layers.append(
            PsdLayerSpec(
                name="[AniMelt] 抠图结果",
                image=cutout_arr,
                blend_mode="normal",
                opacity=255,
                visible=True,
                trim_transparent=True,
            )
        )
        out_path = exports_dir / f"animelt_cutout_{ts}.psd"
    else:
        bg_path = assets / state.bg_filename
        if not bg_path.exists():
            raise HTTPException(status_code=400, detail="未找到实景底图文件")
        bg_img = Image.open(bg_path).convert("RGB")
        orig_w, orig_h = bg_img.size
        if req.mode == "aligned" and max(orig_w, orig_h) > req.max_side:
            ratio = req.max_side / float(max(orig_w, orig_h))
            bg_img = bg_img.resize(
                (max(1, int(round(orig_w * ratio))), max(1, int(round(orig_h * ratio)))),
                Image.Resampling.LANCZOS,
            )

        res = compose_layers(pdir, state, bg_img, auto_unload_depth=True)
        out_w, out_h = int(res["width"]), int(res["height"])

        if req.include_bg:
            layers.append(
                PsdLayerSpec(
                    name="实景底图",
                    image=(np.clip(res["bg_rgb"] * 255.0, 0, 255)).astype(np.uint8),
                    blend_mode="normal",
                    opacity=255,
                    visible=True,
                    trim_transparent=False,
                )
            )

        if req.include_shadow and res["shadow_rgba"] is not None:
            layers.append(
                PsdLayerSpec(
                    name="[AniMelt] 接触阴影 (正片叠底)",
                    image=(np.clip(res["shadow_rgba"] * 255.0, 0, 255)).astype(np.uint8),
                    blend_mode="multiply",
                    opacity=255,
                    visible=True,
                    trim_transparent=True,
                )
            )

        if req.include_raw_char and res["char_raw_rgba"] is not None:
            layers.append(
                PsdLayerSpec(
                    name="原始角色（未打光对照）",
                    image=(np.clip(res["char_raw_rgba"] * 255.0, 0, 255)).astype(np.uint8),
                    blend_mode="normal",
                    opacity=255,
                    visible=False,
                    trim_transparent=True,
                )
            )

        if req.include_fused_char and res["char_fused_rgba"] is not None:
            layers.append(
                PsdLayerSpec(
                    name="[AniMelt] 融合后角色",
                    image=(np.clip(res["char_fused_rgba"] * 255.0, 0, 255)).astype(np.uint8),
                    blend_mode="normal",
                    opacity=255,
                    visible=True,
                    trim_transparent=True,
                )
            )

        if req.include_depth and res["depth_gray"] is not None:
            depth_u8 = np.clip(res["depth_gray"] * 255.0, 0, 255).astype(np.uint8)
            layers.append(
                PsdLayerSpec(
                    name="[AniMelt] 深度图 (Depth)",
                    image=depth_u8,
                    blend_mode="normal",
                    opacity=255,
                    visible=False,
                    trim_transparent=False,
                )
            )

        if not layers:
            raise HTTPException(status_code=400, detail="请至少勾选一个要导出的图层")

        out_path = exports_dir / f"animelt_layers_{ts}.psd"

    export_layered_psd(out_path, out_w, out_h, layers)
    rel = out_path.relative_to(pdir).as_posix()
    return {
        "ok": True,
        "filename": out_path.name,
        "path": str(out_path.resolve()),
        "url": f"/api/projects/{project_id}/files/{rel}",
        "layer_count": len(layers),
    }


@app.post("/api/projects/{project_id}/cutout/save-local")
def save_cutout_local(project_id: str):
    """Save the current transparent character cutout PNG into local cutouts/ directory."""
    try:
        store.get(project_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found")
    try:
        dest = _save_cutout_to_local(project_id, prefix="cutout")
    except FileNotFoundError:
        raise HTTPException(status_code=400, detail="当前还没有可保存的抠图")
    return {
        "ok": True,
        "filename": dest.name,
        "path": str(dest.resolve()),
    }


@app.post("/api/cutouts/reveal")
def reveal_cutouts_folder(payload: dict | None = None):
    """Open Windows File Explorer highlighting the saved cutout (or cutouts folder)."""
    import subprocess

    CUTOUTS_DIR.mkdir(parents=True, exist_ok=True)
    fname = (payload or {}).get("filename")
    target = (CUTOUTS_DIR / fname).resolve() if fname else CUTOUTS_DIR.resolve()
    if target.is_file() and str(target).startswith(str(CUTOUTS_DIR.resolve())):
        subprocess.Popen(["explorer", "/select,", str(target)])
    else:
        subprocess.Popen(["explorer", str(CUTOUTS_DIR.resolve())])
    return {"ok": True, "path": str(target)}


@app.post("/api/projects/{project_id}/exports/reveal")
def reveal_export_folder(project_id: str, payload: dict | None = None):
    """Open Windows File Explorer highlighting the exported image (or exports folder)."""
    import subprocess

    pdir = store.project_dir(project_id)
    exports_dir = pdir / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)
    fname = (payload or {}).get("filename")
    target = (exports_dir / fname).resolve() if fname else exports_dir.resolve()
    if target.is_file() and str(target).startswith(str(exports_dir.resolve())):
        subprocess.Popen(["explorer", "/select,", str(target)])
    else:
        subprocess.Popen(["explorer", str(exports_dir.resolve())])
    return {"ok": True, "path": str(target)}


if FRONTEND_DIST_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST_DIR), html=True), name="static")
