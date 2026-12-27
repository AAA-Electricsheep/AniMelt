from __future__ import annotations

import asyncio
import io
import json
import random
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import httpx
import websockets
from PIL import Image, ImageOps

from backend.config import AppConfig
from backend.core.matting import matting_engine
from backend.models import GeneratedCandidate, GenerationParams, PoseGuideState
from backend.services.pose_library import resolve_pose_dir
from backend.services.workflow_engine import (
    TURBO_LORA_NAME,
    build_execution_graph,
)

KNOWN_LORA_HINTS: dict[str, dict[str, Any]] = {
    "Kurisu_anima_lora_comfy.safetensors": {
        "role": "character",
        "trigger": "kurisu makise, steins;gate",
        "default_strength": 0.8,
        "label": "角色 · 牧濑红莉栖",
    },
    "akilora-Monika-Doki-Doki-Literature-Club.safetensors": {
        "role": "character",
        "trigger": "akilora-Monika-Doki-Doki-Literature-Club",
        "default_strength": 0.9,
        "label": "角色 · 莫妮卡",
    },
    "kmirai_epoch2.safetensors": {
        "role": "character",
        "trigger": "kuriyama mirai",
        "default_strength": 0.8,
        "label": "角色 · 栗山未来",
    },
    "kaede_ibotanokikouji_anima.safetensors": {
        "role": "character",
        "trigger": "kaede ibotanokikouji",
        "default_strength": 0.8,
        "label": "角色 · 枫",
    },
    "anifr_v2.safetensors": {
        "role": "style",
        "trigger": "@anifr",
        "default_strength": 0.55,
        "label": "风格 · AniFrame v2（照片质感动漫）",
    },
    "anima-pulse-v1.safetensors": {
        "role": "style",
        "trigger": "",
        "default_strength": 0.2,
        "label": "风格 · Anima Pulse（柔光绘画感）",
    },
    "wlop_Anima.safetensors": {
        "role": "style",
        "trigger": "@wlop, wlopstyle",
        "default_strength": 0.8,
        "label": "风格 · WLOP 油画",
    },
    "anima_context_detailer_base10.safetensors": {
        "role": "detail",
        "trigger": "",
        "default_strength": 0.8,
        "label": "细节增强 · Context Detailer",
    },
    "anima-highres-aesthetic-boost.safetensors": {
        "role": "detail",
        "trigger": "",
        "default_strength": 0.5,
        "label": "画质增强 · Highres Aesthetic Boost",
    },
}


def _annotate_loras(names: list[str]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for n in names:
        if not n or n in seen or n == TURBO_LORA_NAME or n.startswith("snapref"):
            continue
        seen.add(n)
        hint = KNOWN_LORA_HINTS.get(n, {})
        result.append(
            {
                "name": n,
                "label": hint.get("label", n),
                "role": hint.get("role", "custom"),
                "trigger": hint.get("trigger", ""),
                "default_strength": hint.get("default_strength", 0.8),
            }
        )
    return result


def list_local_loras(cfg: AppConfig) -> list[dict[str, Any]]:
    """Fallback filesystem scan of local ComfyUI loras directory."""
    loras_dir = Path(cfg.comfyui_dir) / "ComfyUI" / "models" / "loras"
    if not loras_dir.exists():
        loras_dir = Path(cfg.comfyui_dir) / "models" / "loras"

    names: list[str] = []
    if loras_dir.exists():
        for p in sorted(loras_dir.rglob("*.safetensors")):
            rel = p.relative_to(loras_dir).as_posix()
            names.append(rel)
    return _annotate_loras(names)


def list_local_unets(cfg: AppConfig) -> list[str]:
    """Fallback filesystem scan of local ComfyUI diffusion_models / unet directory."""
    candidates = [
        Path(cfg.comfyui_dir) / "ComfyUI" / "models" / "diffusion_models",
        Path(cfg.comfyui_dir) / "ComfyUI" / "models" / "unet",
        Path(cfg.comfyui_dir) / "models" / "diffusion_models",
        Path(cfg.comfyui_dir) / "models" / "unet",
    ]
    found: list[str] = []
    seen: set[str] = set()
    for d in candidates:
        if not d.exists():
            continue
        for p in sorted(d.rglob("*.safetensors")):
            rel = p.relative_to(d).as_posix()
            if rel not in seen:
                seen.add(rel)
                found.append(rel)
    return found


def _extract_combo_list(obj_info: dict[str, Any], node_name: str, input_key: str) -> list[str]:
    node = obj_info.get(node_name)
    if not isinstance(node, dict):
        return []
    req = (node.get("input") or {}).get("required") or {}
    spec = req.get(input_key)
    if isinstance(spec, list) and spec:
        first = spec[0]
        if isinstance(first, list):
            return [str(x) for x in first if isinstance(x, str)]
        if isinstance(first, dict) and isinstance(first.get("options"), list):
            return [str(x) for x in first["options"] if isinstance(x, str)]
    return []


async def fetch_comfyui_models(cfg: AppConfig) -> dict[str, Any]:
    """
    Query live ComfyUI /object_info for UNETLoader and LoraLoaderModelOnly.
    Falls back to local directory scan when ComfyUI is offline.
    """
    base_url = cfg.comfyui_url.rstrip("/")
    unets: list[str] = []
    lora_names: list[str] = []
    source = "local_fs"

    try:
        async with httpx.AsyncClient(timeout=2.5) as client:
            r_unet, r_lora = await asyncio.gather(
                client.get(f"{base_url}/object_info/UNETLoader"),
                client.get(f"{base_url}/object_info/LoraLoaderModelOnly"),
                return_exceptions=True,
            )
            if isinstance(r_unet, httpx.Response) and r_unet.status_code == 200:
                unets = _extract_combo_list(r_unet.json(), "UNETLoader", "unet_name")
                source = "comfyui_api"
            if isinstance(r_lora, httpx.Response) and r_lora.status_code == 200:
                lora_names = _extract_combo_list(r_lora.json(), "LoraLoaderModelOnly", "lora_name")
                source = "comfyui_api"
    except Exception:
        pass

    if not unets:
        unets = list_local_unets(cfg)
    loras = _annotate_loras(lora_names) if lora_names else list_local_loras(cfg)

    return {
        "source": source,
        "unets": unets,
        "loras": loras,
    }


async def list_recent_comfyui_outputs(cfg: AppConfig, limit: int = 12) -> list[dict[str, Any]]:
    """
    Bypass outlet: list recently generated PNGs from ComfyUI output directory
    (works even when ComfyUI was used directly in its own web UI).
    """
    output_dirs = [
        Path(cfg.comfyui_dir) / "ComfyUI" / "output",
        Path(cfg.comfyui_dir) / "output",
    ]
    out_dir = next((d for d in output_dirs if d.is_dir()), None)
    if out_dir is None:
        return []

    files = sorted(
        (p for p in out_dir.rglob("*.png") if p.is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )[:limit]

    results: list[dict[str, Any]] = []
    for p in files:
        rel = p.relative_to(out_dir).as_posix()
        st = p.stat()
        results.append(
            {
                "filename": p.name,
                "rel_path": rel,
                "mtime": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
                "size_kb": round(st.st_size / 1024, 1),
                "preview_url": f"/api/comfyui/recent/file?rel_path={rel}",
            }
        )
    return results


def resolve_comfyui_output_file(cfg: AppConfig, rel_path: str) -> Optional[Path]:
    output_dirs = [
        Path(cfg.comfyui_dir) / "ComfyUI" / "output",
        Path(cfg.comfyui_dir) / "output",
    ]
    out_dir = next((d for d in output_dirs if d.is_dir()), None)
    if out_dir is None:
        return None
    target = (out_dir / rel_path).resolve()
    if not str(target).startswith(str(out_dir.resolve())) or not target.is_file():
        return None
    return target


async def upload_image_to_comfyui(
    client: httpx.AsyncClient,
    base_url: str,
    image_path: Path,
    flip_x: bool = False,
) -> Optional[str]:
    if not image_path.exists():
        return None
    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        if flip_x:
            rgb = ImageOps.mirror(rgb)
        buf = io.BytesIO()
        rgb.save(buf, format="PNG")
        data = buf.getvalue()

    fname = f"animelt_ctrl_{uuid.uuid4().hex[:8]}.png"
    resp = await client.post(
        f"{base_url}/upload/image",
        files={"image": (fname, data, "image/png")},
        data={"overwrite": "true"},
    )
    resp.raise_for_status()
    return resp.json().get("name", fname)


async def free_comfyui_vram(comfyui_url: str) -> bool:
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.post(
                f"{comfyui_url.rstrip('/')}/free",
                json={"unload_models": True, "free_memory": True},
            )
            return r.status_code == 200
    except Exception:
        return False


@dataclass
class GenerationJob:
    job_id: str
    project_id: str
    status: str = "queued"  # queued | running | completed | failed
    current_index: int = 0
    total_count: int = 1
    step: int = 0
    max_steps: int = 0
    message: str = "等待开始..."
    candidates: list[GeneratedCandidate] = field(default_factory=list)
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "project_id": self.project_id,
            "status": self.status,
            "current_index": self.current_index,
            "total_count": self.total_count,
            "step": self.step,
            "max_steps": self.max_steps,
            "message": self.message,
            "candidates": [c.model_dump() for c in self.candidates],
            "error": self.error,
        }


class GenerationJobManager:
    def __init__(self) -> None:
        self._jobs: dict[str, GenerationJob] = {}

    def get(self, job_id: str) -> Optional[GenerationJob]:
        return self._jobs.get(job_id)

    def start_comfyui_batch(
        self,
        project_id: str,
        project_dir: Path,
        params: GenerationParams,
        cfg: AppConfig,
        on_candidate_saved,
        pose_guide: Optional[PoseGuideState] = None,
    ) -> GenerationJob:
        job_id = uuid.uuid4().hex[:10]
        job = GenerationJob(
            job_id=job_id,
            project_id=project_id,
            status="running",
            total_count=params.batch_count,
            message="释放抠图显存并连接 ComfyUI...",
        )
        self._jobs[job_id] = job
        asyncio.create_task(
            self._run_batch(job, project_dir, params, cfg, on_candidate_saved, pose_guide)
        )
        return job

    async def _run_batch(
        self,
        job: GenerationJob,
        project_dir: Path,
        params: GenerationParams,
        cfg: AppConfig,
        on_candidate_saved,
        pose_guide: Optional[PoseGuideState] = None,
    ) -> None:
        base_url = cfg.comfyui_url.rstrip("/")
        ws_url_base = base_url.replace("http://", "ws://").replace("https://", "wss://")
        cand_dir = project_dir / "candidates"
        cand_dir.mkdir(parents=True, exist_ok=True)

        # Free local BiRefNet VRAM before asking ComfyUI to allocate 12GB GPU
        if matting_engine.is_loaded:
            matting_engine.unload()

        base_seed = (
            params.seed if params.seed >= 0 else random.randint(100000, 2147483000)
        )

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                chk = await client.get(f"{base_url}/system_stats")
                chk.raise_for_status()

                # Upload pose/depth control images if pose guide is active
                pose_img_name: Optional[str] = None
                depth_img_name: Optional[str] = None
                if pose_guide and pose_guide.enabled:
                    pdir = resolve_pose_dir(pose_guide.pose_id)
                    if pdir:
                        if params.use_pose_control and (pdir / "pose.png").exists():
                            pose_img_name = await upload_image_to_comfyui(
                                client, base_url, pdir / "pose.png", flip_x=pose_guide.flip_x
                            )
                        if params.use_depth_control and (pdir / "depth.png").exists():
                            depth_img_name = await upload_image_to_comfyui(
                                client, base_url, pdir / "depth.png", flip_x=pose_guide.flip_x
                            )

                for idx in range(params.batch_count):
                    job.current_index = idx + 1
                    job.step = 0
                    job.max_steps = 10 if params.turbo_enabled else 30
                    seed = base_seed + idx
                    job.message = f"正在生成第 {idx + 1}/{params.batch_count} 张 (Seed {seed})..."

                    client_id = uuid.uuid4().hex
                    workflow = build_execution_graph(
                        params=params,
                        seed=seed,
                        filename_prefix=f"animelt_{job.project_id}",
                        pose_image_name=pose_img_name,
                        depth_image_name=depth_img_name,
                    )

                    ws_uri = f"{ws_url_base}/ws?clientId={client_id}"
                    async with websockets.connect(ws_uri, max_size=None) as ws:
                        resp = await client.post(
                            f"{base_url}/prompt",
                            json={"prompt": workflow, "client_id": client_id},
                        )
                        if resp.status_code != 200:
                            raise RuntimeError(f"ComfyUI /prompt 报错: {resp.text}")
                        prompt_id = resp.json().get("prompt_id")
                        if not prompt_id:
                            raise RuntimeError(f"ComfyUI 未返回 prompt_id: {resp.text}")

                        stage_label = "采样"
                        while True:
                            raw_msg = await asyncio.wait_for(ws.recv(), timeout=300.0)
                            if isinstance(raw_msg, bytes):
                                continue
                            msg = json.loads(raw_msg)
                            mtype = msg.get("type")
                            mdata = msg.get("data") or {}
                            if mtype == "progress":
                                job.step = int(mdata.get("value", 0))
                                job.max_steps = int(mdata.get("max", job.max_steps or 1))
                                job.message = (
                                    f"第 {idx + 1}/{params.batch_count} 张 · "
                                    f"{stage_label} {job.step}/{job.max_steps}"
                                )
                            elif mtype == "executing":
                                if mdata.get("prompt_id") == prompt_id:
                                    exec_node = mdata.get("node")
                                    if exec_node is None:
                                        break
                                    node_obj = workflow.get(str(exec_node))
                                    if isinstance(node_obj, dict):
                                        ctype = str(node_obj.get("class_type", ""))
                                        ntitle = str((node_obj.get("_meta") or {}).get("title", ""))
                                        if ctype == "FaceDetailer":
                                            stage_label = "手部精修" if ("手" in ntitle or "hand" in ntitle.lower()) else "人脸精修"
                                        elif ctype in ("KSampler", "KSamplerAdvanced"):
                                            stage_label = "主图采样"
                                        elif ctype == "VAEDecode":
                                            stage_label = "VAE 解码"
                                        elif ctype == "SaveImage":
                                            stage_label = "保存成图"
                                        job.message = f"第 {idx + 1}/{params.batch_count} 张 · {stage_label}..."
                            elif mtype == "execution_error":
                                if mdata.get("prompt_id") == prompt_id:
                                    raise RuntimeError(
                                        f"ComfyUI 执行出错: {mdata.get('exception_message', mdata)}"
                                    )

                    hist = (await client.get(f"{base_url}/history/{prompt_id}")).json()
                    entry = hist.get(prompt_id, {})
                    outputs = entry.get("outputs", {})
                    saved_any = False
                    # Prefer SaveImage (type == "output") over PreviewImage (type == "temp")
                    all_images: list[dict[str, Any]] = []
                    for node_out in outputs.values():
                        for im_info in node_out.get("images", []):
                            all_images.append(im_info)
                    output_images = [im for im in all_images if im.get("type", "output") == "output"]
                    chosen_images = output_images or all_images

                    for im_info in chosen_images:
                        view_resp = await client.get(
                            f"{base_url}/view",
                            params={
                                "filename": im_info["filename"],
                                "subfolder": im_info.get("subfolder", ""),
                                "type": im_info.get("type", "output"),
                            },
                        )
                        view_resp.raise_for_status()
                        cid = uuid.uuid4().hex[:8]
                        fname = f"cand_{seed}_{cid}.png"
                        out_path = cand_dir / fname
                        out_path.write_bytes(view_resp.content)
                        with Image.open(out_path) as im_chk:
                            iw, ih = im_chk.size
                        cand = GeneratedCandidate(
                            id=cid,
                            filename=fname,
                            rel_path=f"candidates/{fname}",
                            seed=seed,
                            width=iw,
                            height=ih,
                            created_at=datetime.now(timezone.utc).isoformat(),
                        )
                        job.candidates.append(cand)
                        on_candidate_saved(cand)
                        saved_any = True
                    if not saved_any:
                        raise RuntimeError("ComfyUI 完成执行但未返回任何图片输出")

            if cfg.auto_unload_vram:
                await free_comfyui_vram(base_url)

            job.status = "completed"
            job.message = f"生成完成，共 {len(job.candidates)} 张候选图"
        except Exception as e:
            job.status = "failed"
            job.error = str(e)
            job.message = f"生成失败: {e}"


job_manager = GenerationJobManager()
