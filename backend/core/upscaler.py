from __future__ import annotations

import gc
import math
import threading
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


class _ResidualDenseBlock5C(nn.Module):
    def __init__(self, num_feat: int = 64, num_grow_ch: int = 32) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class _RRDB(nn.Module):
    def __init__(self, num_feat: int = 64, num_grow_ch: int = 32) -> None:
        super().__init__()
        self.rdb1 = _ResidualDenseBlock5C(num_feat, num_grow_ch)
        self.rdb2 = _ResidualDenseBlock5C(num_feat, num_grow_ch)
        self.rdb3 = _ResidualDenseBlock5C(num_feat, num_grow_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x


class RRDBNetAnime6B(nn.Module):
    """Exact RealESRGAN_x4plus_anime_6B architecture (zero basicsr dependency)."""

    def __init__(
        self,
        num_in_ch: int = 3,
        num_out_ch: int = 3,
        num_feat: int = 64,
        num_block: int = 6,
        num_grow_ch: int = 32,
    ) -> None:
        super().__init__()
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = nn.Sequential(*[_RRDB(num_feat, num_grow_ch) for _ in range(num_block)])
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.conv_first(x)
        body_feat = self.conv_body(self.body(feat))
        feat = feat + body_feat
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        return self.conv_last(self.lrelu(self.conv_hr(feat)))


class AnimeUpscaler:
    """Lazy-loaded RealESRGAN_x4plus_anime_6B upscaler with tiled inference & VRAM release."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._model: Optional[nn.Module] = None
        self._device: Optional[str] = None
        self._model_path: Optional[Path] = None

    def find_model_path(self, comfyui_dir: str) -> Optional[Path]:
        candidates = [
            Path(comfyui_dir) / "ComfyUI" / "models" / "upscale_models" / "RealESRGAN_x4plus_anime_6B.pth",
            Path(comfyui_dir) / "models" / "upscale_models" / "RealESRGAN_x4plus_anime_6B.pth",
        ]
        for p in candidates:
            if p.exists():
                return p
        return None

    def _ensure_loaded(self, model_path: Path) -> None:
        if self._model is not None and self._model_path == model_path:
            return
        self._unload_unlocked()

        device = "cuda" if torch.cuda.is_available() else "cpu"
        net = RRDBNetAnime6B(num_block=6)
        ckpt = torch.load(str(model_path), map_location="cpu", weights_only=True)
        if isinstance(ckpt, dict):
            state_dict = ckpt.get("params_ema") or ckpt.get("params") or ckpt
        else:
            state_dict = ckpt
        net.load_state_dict(state_dict, strict=True)
        net.eval().to(device)
        if device == "cuda":
            net.half()

        self._model = net
        self._device = device
        self._model_path = model_path

    def _unload_unlocked(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
            self._device = None
            self._model_path = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def unload(self) -> None:
        with self._lock:
            self._unload_unlocked()

    def upscale_rgb(
        self,
        rgb_img: Image.Image,
        comfyui_dir: str,
        scale: int = 2,
        tile: int = 512,
        tile_pad: int = 24,
        auto_unload: bool = True,
    ) -> Image.Image:
        model_path = self.find_model_path(comfyui_dir)
        if model_path is None:
            raise FileNotFoundError(
                "未找到 RealESRGAN_x4plus_anime_6B.pth，请确认 ComfyUI 目录配置正确"
            )

        arr = np.array(rgb_img.convert("RGB"), dtype=np.float32) / 255.0
        h, w = arr.shape[:2]
        out_4x = np.zeros((h * 4, w * 4, 3), dtype=np.float32)

        with self._lock:
            self._ensure_loaded(model_path)
            assert self._model is not None and self._device is not None

            tiles_x = max(1, math.ceil(w / tile))
            tiles_y = max(1, math.ceil(h / tile))
            with torch.no_grad():
                for y in range(tiles_y):
                    for x in range(tiles_x):
                        ofs_x = x * tile
                        ofs_y = y * tile
                        in_x0 = max(ofs_x - tile_pad, 0)
                        in_x1 = min(ofs_x + tile + tile_pad, w)
                        in_y0 = max(ofs_y - tile_pad, 0)
                        in_y1 = min(ofs_y + tile + tile_pad, h)

                        patch = arr[in_y0:in_y1, in_x0:in_x1, :]
                        t = (
                            torch.from_numpy(patch.transpose(2, 0, 1))
                            .unsqueeze(0)
                            .to(self._device)
                        )
                        if self._device == "cuda":
                            t = t.half()
                        pred = self._model(t).float().clamp(0.0, 1.0)[0].cpu().numpy()
                        pred = pred.transpose(1, 2, 0)

                        out_x0 = ofs_x * 4
                        out_x1 = min((ofs_x + tile) * 4, w * 4)
                        out_y0 = ofs_y * 4
                        out_y1 = min((ofs_y + tile) * 4, h * 4)

                        p_x0 = (ofs_x - in_x0) * 4
                        p_y0 = (ofs_y - in_y0) * 4
                        p_x1 = p_x0 + (out_x1 - out_x0)
                        p_y1 = p_y0 + (out_y1 - out_y0)
                        out_4x[out_y0:out_y1, out_x0:out_x1, :] = pred[p_y0:p_y1, p_x0:p_x1, :]

            if auto_unload:
                self._unload_unlocked()

        img_4x = Image.fromarray(
            np.clip(out_4x * 255.0, 0, 255).astype(np.uint8), mode="RGB"
        )
        if scale == 2:
            return img_4x.resize((w * 2, h * 2), Image.Resampling.LANCZOS)
        return img_4x


anime_upscaler = AnimeUpscaler()
