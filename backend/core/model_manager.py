from __future__ import annotations

from typing import Literal


def resolve_effective_backend(preferred: str) -> Literal["onnx", "pytorch"]:
    try:
        import torch
    except ImportError:
        torch = None

    try:
        import onnxruntime
    except ImportError:
        onnxruntime = None

    if torch is not None and (preferred == "pytorch" or (preferred == "auto" and torch.cuda.is_available())):
        return "pytorch"
    if onnxruntime is not None:
        return "onnx"
    if torch is not None:
        return "pytorch"
    raise RuntimeError("缺少推理依赖，请安装 ONNX Runtime 或 PyTorch。")


def select_onnx_providers() -> list[str]:
    import onnxruntime

    available = onnxruntime.get_available_providers()
    preferred = ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider")
    return [provider for provider in preferred if provider in available]
