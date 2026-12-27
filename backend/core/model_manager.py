from __future__ import annotations

import importlib
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from backend.config import MODELS_CACHE_DIR

ModelBackend = Literal["onnx", "pytorch"]
ModelCategory = Literal["core", "optional"]


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    category: ModelCategory
    backend: ModelBackend
    repo_id: str
    est_size_mb: int
    description: str
    filename: str | None = None
    extra_repo_ids: tuple[str, ...] = ()
    ignore_patterns: tuple[str, ...] = ()


MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        id="birefnet_onnx",
        name="BiRefNet 抠图 (ONNX FP16)",
        category="core",
        backend="onnx",
        repo_id="onnx-community/BiRefNet-ONNX",
        filename="onnx/model_fp16.onnx",
        est_size_mb=215,
        description="轻量高精度角色抠图与发丝分割，支持 DirectML / CUDA 硬件加速，免装 PyTorch",
    ),
    ModelSpec(
        id="depth_onnx",
        name="Depth Anything V2 (ONNX FP16)",
        category="core",
        backend="onnx",
        repo_id="onnx-community/depth-anything-v2-small",
        filename="onnx/model_fp16.onnx",
        est_size_mb=49,
        description="轻量级人物法线重打光与前景深度自动遮挡，画质无损、体积减半",
    ),
    ModelSpec(
        id="birefnet_pt",
        name="BiRefNet_HR 抠图 (PyTorch)",
        category="core",
        backend="pytorch",
        repo_id="ZhengPeng7/BiRefNet_HR-matting",
        est_size_mb=424,
        description="PyTorch 满血高分辨率角色抠图（默认 1536px），适合已装 CUDA 环境",
    ),
    ModelSpec(
        id="depth_pt",
        name="Depth Anything V2 (PyTorch)",
        category="core",
        backend="pytorch",
        repo_id="depth-anything/Depth-Anything-V2-Small-hf",
        est_size_mb=95,
        description="PyTorch 版深度估计，用于 3D 法线打光与深度遮挡",
    ),
    ModelSpec(
        id="sam",
        name="Segment Anything (SAM-Base)",
        category="optional",
        backend="pytorch",
        repo_id="facebook/sam-vit-base",
        est_size_mb=358,
        description="可选：实景前景物体点选智能遮挡（未下载时自动使用轻量边缘分割）",
    ),
    ModelSpec(
        id="iclight",
        name="IC-Light AI 环境光场",
        category="optional",
        backend="pytorch",
        repo_id="lllyasviel/ic-light",
        filename="iclight_sd15_fbc.safetensors",
        extra_repo_ids=("stablediffusionapi/realistic-vision-v51",),
        ignore_patterns=("*.ckpt", "safety_checker/*", "feature_extractor/*"),
        est_size_mb=2400,
        description="可选：SD1.5 环境光场重打光（需 PyTorch + Diffusers 与 6GB+ 显存）",
    ),
)

MODEL_SPECS_BY_ID: dict[str, ModelSpec] = {m.id: m for m in MODEL_SPECS}


def detect_runtime_capabilities(preferred_backend: str = "auto") -> dict[str, Any]:
    """Detect available inference backends (PyTorch CUDA / ONNX Runtime DirectML / CUDA / CPU)."""
    importlib.invalidate_caches()
    torch_available = False
    cuda_available = False
    diffusers_available = False
    onnx_available = False
    onnx_providers: list[str] = []

    try:
        import torch  # type: ignore

        torch_available = True
        cuda_available = bool(torch.cuda.is_available())
    except Exception:
        pass

    try:
        import diffusers  # type: ignore  # noqa: F401

        diffusers_available = True
    except Exception:
        pass

    try:
        import onnxruntime as ort  # type: ignore

        onnx_available = True
        onnx_providers = list(ort.get_available_providers())
    except Exception:
        pass

    pref = (preferred_backend or "auto").lower()
    if pref == "onnx" and onnx_available:
        effective = "onnx"
    elif pref == "pytorch" and torch_available:
        effective = "pytorch"
    else:
        # Auto: prefer PyTorch CUDA if available, otherwise ONNX Runtime if available, else PyTorch CPU
        if torch_available and cuda_available:
            effective = "pytorch"
        elif onnx_available:
            effective = "onnx"
        elif torch_available:
            effective = "pytorch"
        else:
            effective = "none"

    return {
        "preferred_backend": pref,
        "effective_backend": effective,
        "torch_available": torch_available,
        "cuda_available": cuda_available,
        "diffusers_available": diffusers_available,
        "onnx_available": onnx_available,
        "onnx_providers": onnx_providers,
    }


def resolve_effective_backend(preferred_backend: str = "auto") -> Literal["onnx", "pytorch"]:
    caps = detect_runtime_capabilities(preferred_backend)
    if caps["effective_backend"] == "onnx":
        return "onnx"
    return "pytorch"


def select_onnx_providers() -> list[str]:
    """Return ordered ONNX Runtime execution providers prioritizing GPU acceleration."""
    try:
        import onnxruntime as ort  # type: ignore

        avail = set(ort.get_available_providers())
    except Exception:
        return ["CPUExecutionProvider"]

    ordered: list[str] = []
    for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider"):
        if p in avail:
            ordered.append(p)
    return ordered or ["CPUExecutionProvider"]


def _repo_cache_dir(repo_id: str) -> Path:
    folder = "models--" + repo_id.replace("/", "--")
    return MODELS_CACHE_DIR / folder


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for f in path.rglob("*"):
        if f.is_file():
            try:
                total += f.stat().st_size
            except OSError:
                pass
    return total


def _is_spec_downloaded(spec: ModelSpec) -> tuple[bool, int]:
    total_bytes = _dir_size_bytes(_repo_cache_dir(spec.repo_id))
    for extra in spec.extra_repo_ids:
        total_bytes += _dir_size_bytes(_repo_cache_dir(extra))

    # Consider downloaded if cache directory holds meaningful weight data (>1 MB)
    downloaded = total_bytes > 1024 * 1024
    return downloaded, total_bytes


def list_models_status(preferred_backend: str = "auto") -> dict[str, Any]:
    """Return runtime capabilities and per-model cache status & disk usage."""
    caps = detect_runtime_capabilities(preferred_backend)
    items: list[dict[str, Any]] = []
    total_bytes = 0

    for spec in MODEL_SPECS:
        downloaded, size_bytes = _is_spec_downloaded(spec)
        total_bytes += size_bytes

        supported = True
        unsupported_reason = ""
        if spec.backend == "onnx" and not caps["onnx_available"]:
            supported = False
            unsupported_reason = "未安装 onnxruntime（运行 pip install -r backend/requirements-lite.txt 启用）"
        elif spec.backend == "pytorch" and not caps["torch_available"]:
            supported = False
            unsupported_reason = "未安装 PyTorch（轻量 ONNX 模式下无需安装）"
        elif spec.id == "iclight" and not caps["diffusers_available"]:
            supported = False
            unsupported_reason = "未安装 diffusers（运行 pip install -r backend/requirements-iclight.txt 启用）"

        items.append(
            {
                "id": spec.id,
                "name": spec.name,
                "category": spec.category,
                "backend": spec.backend,
                "repo_id": spec.repo_id,
                "est_size_mb": spec.est_size_mb,
                "size_mb": round(size_bytes / (1024 * 1024), 1),
                "downloaded": downloaded,
                "supported": supported,
                "unsupported_reason": unsupported_reason,
                "description": spec.description,
            }
        )

    return {
        "runtime": caps,
        "total_cache_mb": round(total_bytes / (1024 * 1024), 1),
        "cache_dir": str(MODELS_CACHE_DIR),
        "models": items,
    }


def download_model(model_id: str) -> dict[str, Any]:
    """Download a single model's minimal required weight files into MODELS_CACHE_DIR."""
    spec = MODEL_SPECS_BY_ID.get(model_id)
    if spec is None:
        raise ValueError(f"未知模型 ID: {model_id}")

    from huggingface_hub import hf_hub_download, snapshot_download

    MODELS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_dir = str(MODELS_CACHE_DIR)

    if spec.filename:
        hf_hub_download(
            repo_id=spec.repo_id,
            filename=spec.filename,
            cache_dir=cache_dir,
        )
    else:
        snapshot_download(
            repo_id=spec.repo_id,
            cache_dir=cache_dir,
            ignore_patterns=list(spec.ignore_patterns) if spec.ignore_patterns else None,
        )

    for extra_repo in spec.extra_repo_ids:
        snapshot_download(
            repo_id=extra_repo,
            cache_dir=cache_dir,
            ignore_patterns=list(spec.ignore_patterns) if spec.ignore_patterns else None,
        )

    downloaded, size_bytes = _is_spec_downloaded(spec)
    return {
        "id": spec.id,
        "downloaded": downloaded,
        "size_mb": round(size_bytes / (1024 * 1024), 1),
    }


def delete_model_cache(model_id: str) -> dict[str, Any]:
    """Delete cached weight files for the given model ID to reclaim disk space."""
    spec = MODEL_SPECS_BY_ID.get(model_id)
    if spec is None:
        raise ValueError(f"未知模型 ID: {model_id}")

    freed = 0
    for repo in (spec.repo_id, *spec.extra_repo_ids):
        cdir = _repo_cache_dir(repo)
        if cdir.exists():
            freed += _dir_size_bytes(cdir)
            shutil.rmtree(cdir, ignore_errors=True)

    return {
        "id": spec.id,
        "freed_mb": round(freed / (1024 * 1024), 1),
        "downloaded": False,
    }


def setup_backend_mode(mode: str) -> dict[str, Any]:
    """One-click setup for 'onnx' (lightweight) or 'pytorch' (full) mode.

    - onnx: installs onnxruntime-directml if missing, downloads core ONNX FP16 models.
    - pytorch: verifies torch is installed, downloads core PyTorch models.
    """
    target = mode.strip().lower()
    if target not in ("onnx", "pytorch"):
        raise ValueError(f"不支持的模式: {mode}")

    steps_done: list[str] = []
    caps = detect_runtime_capabilities(target)

    if target == "onnx":
        if not caps["onnx_available"]:
            pkg = "onnxruntime-directml>=1.19.0" if sys.platform == "win32" else "onnxruntime>=1.19.0"
            proc = subprocess.run(
                [sys.executable, "-m", "pip", "install", "--quiet", pkg],
                capture_output=True,
                text=True,
                timeout=300,
            )
            if proc.returncode != 0:
                err_msg = (proc.stderr or proc.stdout or "").strip()[-400:]
                raise RuntimeError(f"自动安装 {pkg} 失败: {err_msg}")
            importlib.invalidate_caches()
            steps_done.append(f"已安装 {pkg}")

        for mid in ("birefnet_onnx", "depth_onnx"):
            spec = MODEL_SPECS_BY_ID[mid]
            downloaded, _ = _is_spec_downloaded(spec)
            if not downloaded:
                download_model(mid)
                steps_done.append(f"已下载 {spec.name}")
    else:
        if not caps["torch_available"]:
            raise RuntimeError(
                "当前 Python 环境未安装 PyTorch，请先运行 pip install -r backend/requirements-pytorch-cu128.txt 与 requirements.txt"
            )
        for mid in ("birefnet_pt", "depth_pt"):
            spec = MODEL_SPECS_BY_ID[mid]
            downloaded, _ = _is_spec_downloaded(spec)
            if not downloaded:
                download_model(mid)
                steps_done.append(f"已下载 {spec.name}")

    return {
        "mode": target,
        "steps_done": steps_done,
        "message": "、".join(steps_done) if steps_done else "核心运行库与模型已全部就绪",
    }
