"""
2.5D Geometry & Anime Relighting Core (DA3-SMALL + DSINE + Plan A Micro-Rotation + 2D Raymarch Self-Shadow).

All heavy PyTorch models (DA3-SMALL 137MB, DSINE 291MB) are lazy-loaded on demand and cleanly
unloaded to share VRAM with BiRefNet / DepthAnythingV2 / SAM / IC-Light. When running in ONNX
lightweight mode or if weights are absent, callers gracefully fall back to existing DA2-Small
depth and smooth gradient normals while still gaining foreground-masked normalization,
2D screen-space self-shadowing, and Plan A 2.5D micro-rotation.
"""

from __future__ import annotations

import gc
import json
import math
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from backend.config import MODELS_CACHE_DIR, ROOT_DIR

THIRD_PARTY_DIR = ROOT_DIR / "backend" / "third_party"
DA3_REPO_SRC = THIRD_PARTY_DIR / "da3"
DSINE_REPO_DIR = THIRD_PARTY_DIR / "dsine"

DA3_WEIGHTS_DIR = MODELS_CACHE_DIR / "da3_small"
DSINE_CKPT_PATH = MODELS_CACHE_DIR / "dsine" / "dsine.pt"


def is_da3_available() -> bool:
    return (
        (DA3_WEIGHTS_DIR / "config.json").exists()
        and (DA3_WEIGHTS_DIR / "model.safetensors").exists()
        and (DA3_REPO_SRC / "depth_anything_3").exists()
    )


def is_dsine_available() -> bool:
    return DSINE_CKPT_PATH.exists() and (DSINE_REPO_DIR / "models" / "dsine" / "v02.py").exists()


def normalize_depth_in_mask(
    raw_depth: np.ndarray,
    alpha: Optional[np.ndarray] = None,
    low_pct: float = 1.0,
    high_pct: float = 99.5,
) -> np.ndarray:
    """Normalize depth to [0, 1] strictly inside foreground alpha > 0.5 (or inner 94% for scenes)."""
    d = raw_depth.astype(np.float32)
    if alpha is not None:
        mask = alpha > 0.5
        if int(mask.sum()) >= 64:
            lo, hi = np.percentile(d[mask], [low_pct, high_pct])
            return np.clip((d - float(lo)) / max(float(hi - lo), 1e-5), 0.0, 1.0).astype(np.float32)
    # Scene fallback: ignore outer 3% border to prevent dark UI/vignette borders crushing depth range
    h, w = d.shape[:2]
    my, mx = max(1, int(h * 0.03)), max(1, int(w * 0.03))
    inner = d[my : max(my + 1, h - my), mx : max(mx + 1, w - mx)]
    lo, hi = np.percentile(inner, [low_pct, high_pct])
    return np.clip((d - float(lo)) / max(float(hi - lo), 1e-5), 0.0, 1.0).astype(np.float32)


class DA3SmallEngine:
    """Lazy-loaded Depth Anything 3 Small (137MB, zero-bloat direct config loader)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._net = None
        self._device: Optional[str] = None

    @property
    def is_loaded(self) -> bool:
        return self._net is not None

    def _ensure_loaded(self) -> None:
        if self._net is not None:
            return
        if not is_da3_available():
            raise FileNotFoundError("DA3-SMALL weights or minimal source not found")

        import torch
        from omegaconf import OmegaConf
        from safetensors.torch import load_file

        if str(DA3_REPO_SRC) not in sys.path:
            sys.path.insert(0, str(DA3_REPO_SRC))
        from depth_anything_3.cfg import create_object

        device = "cuda" if torch.cuda.is_available() else "cpu"
        cfg = OmegaConf.create(json.loads((DA3_WEIGHTS_DIR / "config.json").read_text(encoding="utf-8"))["config"])
        net = create_object(cfg).to(device).eval()
        sd = load_file(str(DA3_WEIGHTS_DIR / "model.safetensors"))
        sd_clean = {k[6:] if k.startswith("model.") else k: v for k, v in sd.items()}
        net.load_state_dict(sd_clean, strict=False)
        del sd, sd_clean

        self._net = net
        self._device = device

    def _unload_unlocked(self) -> None:
        if self._net is not None:
            del self._net
            self._net = None
        self._device = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def unload(self) -> None:
        with self._lock:
            self._unload_unlocked()

    def predict_depth(
        self,
        pil_rgb: Image.Image,
        alpha: Optional[np.ndarray] = None,
        proc_res: int = 504,
        auto_unload: bool = False,
    ) -> np.ndarray:
        """Return normalized proximity float32 in [0, 1] (1 = closest, 0 = farthest)."""
        import torch
        import torch.nn.functional as F

        img_rgb = np.array(pil_rgb.convert("RGB"), dtype=np.uint8)
        h, w = img_rgb.shape[:2]

        with self._lock:
            self._ensure_loaded()
            assert self._net is not None and self._device is not None

            scale = proc_res / float(max(h, w))
            rh = max(14, int(round(h * scale / 14.0)) * 14)
            rw = max(14, int(round(w * scale / 14.0)) * 14)
            resized = cv2.resize(img_rgb, (rw, rh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            norm_img = (resized - mean) / std
            x = torch.from_numpy(norm_img).permute(2, 0, 1).unsqueeze(0).unsqueeze(0).to(self._device)

            with torch.no_grad():
                out = self._net(x)
                depth_t = out["depth"]  # (1, 1, rh, rw), distance (smaller = closer)

            depth_up = F.interpolate(depth_t, size=(h, w), mode="bicubic", align_corners=False).squeeze()
            dist = depth_up.detach().cpu().numpy().astype(np.float32)
            if auto_unload:
                self._unload_unlocked()

        # Convert distance -> inverse-depth proximity (1 = closest) and normalize inside foreground mask
        inv_d = 1.0 / np.maximum(dist, 1e-4)
        return normalize_depth_in_mask(inv_d, alpha=alpha)


class DSINEEngine:
    """Lazy-loaded DSINE surface normal estimator (291MB, fully offline without hub downloads)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._model = None
        self._device: Optional[str] = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        if not is_dsine_available():
            raise FileNotFoundError("DSINE checkpoint or minimal source not found")

        import torch

        if str(DSINE_REPO_DIR) not in sys.path:
            sys.path.insert(0, str(DSINE_REPO_DIR))
        import models.dsine.v02 as dsine_v02_mod
        import utils.utils as dsine_utils
        from models.dsine.v02 import DSINE_v02

        device = "cuda" if torch.cuda.is_available() else "cpu"
        args = SimpleNamespace(
            NNET_architecture="v02",
            NNET_output_dim=3,
            NNET_output_type="R",
            NNET_feature_dim=64,
            NNET_hidden_dim=64,
            NNET_encoder_B=5,
            NNET_decoder_NF=2048,
            NNET_decoder_BN=False,
            NNET_decoder_down=8,
            NNET_learned_upsampling=True,
            NRN_prop_ps=5,
            NRN_num_iter_train=5,
            NRN_num_iter_test=5,
            NRN_ray_relu=True,
        )

        # Override Encoder to pretrained=False so torch.hub never downloads ImageNet weights
        orig_encoder = dsine_v02_mod.Encoder
        dsine_v02_mod.Encoder = lambda B=5, pretrained=True: orig_encoder(B=B, pretrained=False)
        try:
            model = DSINE_v02(args).to(device)
        finally:
            dsine_v02_mod.Encoder = orig_encoder

        model = dsine_utils.load_checkpoint(str(DSINE_CKPT_PATH), model)
        model.eval()
        self._model = model
        self._device = device

    def _unload_unlocked(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
        self._device = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def unload(self) -> None:
        with self._lock:
            self._unload_unlocked()

    def predict_normal(
        self,
        pil_rgb: Image.Image,
        alpha: Optional[np.ndarray] = None,
        max_side: int = 1024,
        auto_unload: bool = False,
    ) -> np.ndarray:
        """Return unit surface normals (H, W, 3) float32 in AniMelt convention: +X right, +Y down, +Z toward camera."""
        import torch
        import torch.nn.functional as F
        from torchvision import transforms

        if str(DSINE_REPO_DIR) not in sys.path:
            sys.path.insert(0, str(DSINE_REPO_DIR))
        import utils.utils as dsine_utils
        from utils.projection import intrins_from_fov

        img_rgb = np.array(pil_rgb.convert("RGB"), dtype=np.uint8)
        orig_h, orig_w = img_rgb.shape[:2]
        if max(orig_h, orig_w) > max_side:
            scale = max_side / float(max(orig_h, orig_w))
            work_w = max(64, int(round(orig_w * scale)))
            work_h = max(64, int(round(orig_h * scale)))
            work_rgb = cv2.resize(img_rgb, (work_w, work_h), interpolation=cv2.INTER_AREA)
        else:
            work_w, work_h = orig_w, orig_h
            work_rgb = img_rgb

        with self._lock:
            self._ensure_loaded()
            assert self._model is not None and self._device is not None

            normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            t_img = (
                torch.from_numpy(work_rgb.astype(np.float32) / 255.0)
                .permute(2, 0, 1)
                .unsqueeze(0)
                .to(self._device)
            )
            lrtb = dsine_utils.get_padding(work_h, work_w)
            t_img = F.pad(t_img, lrtb, mode="constant", value=0.0)
            t_img = normalize(t_img)

            intrins = intrins_from_fov(new_fov=55.0, H=work_h, W=work_w, device=self._device).unsqueeze(0)
            intrins[:, 0, 2] += lrtb[0]
            intrins[:, 1, 2] += lrtb[2]

            with torch.no_grad():
                pred_norm = self._model(t_img, intrins=intrins)[-1]
                pred_norm = pred_norm[:, :, lrtb[2] : lrtb[2] + work_h, lrtb[0] : lrtb[0] + work_w]

            normal = pred_norm[0].detach().cpu().permute(1, 2, 0).numpy().astype(np.float32)
            if auto_unload:
                self._unload_unlocked()

        if (work_h, work_w) != (orig_h, orig_w):
            normal = cv2.resize(normal, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

        # Align Z convention with AniMelt (+Z toward camera)
        if alpha is not None and int((alpha > 0.5).sum()) >= 64:
            med_nz = float(np.median(normal[:, :, 2][alpha > 0.5]))
        else:
            med_nz = float(np.median(normal[:, :, 2]))
        if med_nz < 0.0:
            normal[:, :, 2] = -normal[:, :, 2]

        norm_len = np.linalg.norm(normal, axis=-1, keepdims=True)
        normal = normal / np.maximum(norm_len, 1e-6)
        return normal.astype(np.float32)


def clamp_foreground_depth(depth_norm: np.ndarray, fg_alpha: np.ndarray) -> np.ndarray:
    """Voronoi nearest-interior depth dilation to eliminate silhouette depth cliffs."""
    core = (fg_alpha > 0.85).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    core_eroded = cv2.erode(core, k, iterations=1)
    if int(core_eroded.sum()) < 100:
        core_eroded = core
    if int(core_eroded.sum()) < 16:
        return depth_norm.astype(np.float32)

    inv_mask = (1 - core_eroded).astype(np.uint8)
    _, labels = cv2.distanceTransformWithLabels(
        inv_mask, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    ys, xs = np.nonzero(core_eroded)
    clamped = depth_norm.astype(np.float32).copy()
    valid = (labels > 0) & (labels <= len(ys))
    idx = labels[valid] - 1
    clamped[valid] = depth_norm[ys[idx], xs[idx]]
    clamped = cv2.bilateralFilter(clamped, d=9, sigmaColor=0.10, sigmaSpace=9)
    return clamped


def _rotation_matrix_3d(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    y = math.radians(yaw_deg)
    p = math.radians(pitch_deg)
    rx = np.array(
        [[1.0, 0.0, 0.0], [0.0, math.cos(p), -math.sin(p)], [0.0, math.sin(p), math.cos(p)]],
        dtype=np.float32,
    )
    ry = np.array(
        [[math.cos(y), 0.0, math.sin(y)], [0.0, 1.0, 0.0], [-math.sin(y), 0.0, math.cos(y)]],
        dtype=np.float32,
    )
    return ry @ rx


def rotate_plan_a_continuous(
    img_rgba: np.ndarray,
    depth_norm: np.ndarray,
    normal_map: Optional[np.ndarray] = None,
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
    parallax_scale: float = 0.14,
) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """
    Plan A: Foreground-clamped continuous 2D cv2.remap parallax micro-rotation.
    - ZERO flying pixels, ZERO cracks
    - Synchronizes RGBA, Depth, and optional 3D Normal vectors (with R(yaw, pitch) rotation)
    """
    if abs(yaw_deg) < 0.05 and abs(pitch_deg) < 0.05:
        return img_rgba, depth_norm, normal_map

    h, w = img_rgba.shape[:2]
    max_dim = float(max(w, h))
    fg_alpha = img_rgba[:, :, 3].astype(np.float32) / 255.0

    depth_clamped = clamp_foreground_depth(depth_norm, fg_alpha)
    d_field = cv2.GaussianBlur(depth_clamped, (15, 15), 4.0)
    fg_vals = d_field[fg_alpha > 0.5]
    d_pivot = float(np.median(fg_vals)) if fg_vals.size > 0 else 0.5

    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w * 0.5, h * 0.5

    yaw_rad = math.radians(yaw_deg)
    pitch_rad = math.radians(pitch_deg)
    rel_d = d_field - d_pivot

    dx_parallax = math.sin(yaw_rad) * parallax_scale * max_dim * rel_d
    dy_parallax = math.sin(pitch_rad) * parallax_scale * max_dim * rel_d

    sx = 1.0 / max(0.85, math.cos(yaw_rad * 0.55))
    sy = 1.0 / max(0.85, math.cos(pitch_rad * 0.55))
    map_x = (xs - cx) * sx + cx - dx_parallax
    map_y = (ys - cy) * sy + cy - dy_parallax

    rgb_w = cv2.remap(
        img_rgba[:, :, :3], map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
    alpha_w = cv2.remap(
        img_rgba[:, :, 3], map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )
    rgba_w = np.dstack([rgb_w, alpha_w]).astype(np.uint8)
    depth_w = cv2.remap(
        depth_clamped, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    ).astype(np.float32)

    norm_rot: Optional[np.ndarray] = None
    if normal_map is not None:
        norm_w = cv2.remap(
            normal_map.astype(np.float32), map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        # Rotate normals in AniMelt (+Z toward camera) frame
        rot = _rotation_matrix_3d(-yaw_deg, pitch_deg)
        norm_rot = (norm_w.reshape(-1, 3) @ rot.T).reshape(h, w, 3)
        norm_rot /= np.maximum(np.linalg.norm(norm_rot, axis=-1, keepdims=True), 1e-6)
        norm_rot = norm_rot.astype(np.float32)

    return rgba_w, depth_w, norm_rot


def compute_screen_space_shadow(
    depth_norm: np.ndarray,
    fg_alpha: np.ndarray,
    light_dir_xy: tuple[float, float],
    light_z_slope: float = 0.011,
    steps: int = 20,
    step_px: Optional[float] = None,
) -> np.ndarray:
    """
    2D Screen-Space Depth Self-Shadowing (Raymarch) — 0 MB, pure 2D OpenCV!
    Marches along the 2D light direction; computes at <= 768px for sub-50ms responsiveness.
    Returns shadow_vis in [0.28, 1.0] (1 = lit, lower = self-shadowed).
    """
    orig_h, orig_w = depth_norm.shape[:2]
    max_side = max(orig_h, orig_w)
    if max_side > 768:
        r = 768.0 / float(max_side)
        sw = max(64, int(round(orig_w * r)))
        sh = max(64, int(round(orig_h * r)))
        d_work = cv2.resize(depth_norm.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
        a_work = cv2.resize(fg_alpha.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        d_work = depth_norm.astype(np.float32)
        a_work = fg_alpha.astype(np.float32)

    h, w = d_work.shape
    lx, ly = float(light_dir_xy[0]), float(light_dir_xy[1])
    l_len = math.hypot(lx, ly)
    if l_len < 1e-5:
        return np.ones((orig_h, orig_w), dtype=np.float32)
    lx, ly = lx / l_len, ly / l_len

    eff_step = step_px if step_px is not None else max(1.5, float(max(h, w)) * 0.0032)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    base_d = d_work * (a_work > 0.3).astype(np.float32)
    occ = np.zeros((h, w), dtype=np.float32)

    for s in range(1, steps + 1):
        sx = xs + lx * (s * eff_step)
        sy = ys + ly * (s * eff_step)
        sample_d = cv2.remap(
            base_d, sx, sy, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
        )
        ray_h = base_d + s * light_z_slope
        diff = sample_d - ray_h
        falloff = 1.0 - (s / (steps + 1.0))
        hit = np.clip(diff * 18.0, 0.0, 1.0) * falloff
        occ = np.maximum(occ, hit)

    shadow_vis = 1.0 - cv2.GaussianBlur(occ, (9, 9), 2.5) * 0.72
    shadow_vis = np.clip(shadow_vis, 0.28, 1.0).astype(np.float32)
    if (h, w) != (orig_h, orig_w):
        return cv2.resize(shadow_vis, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    return shadow_vis


da3_engine = DA3SmallEngine()
dsine_engine = DSINEEngine()
