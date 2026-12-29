from __future__ import annotations

import gc
import json
import threading
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from backend.config import MODELS_CACHE_DIR, load_config
from backend.core.geometry_25d import (
    compute_screen_space_shadow,
    da3_engine,
    dsine_engine,
    is_da3_available,
    is_dsine_available,
    normalize_depth_in_mask,
)
from backend.core.model_manager import resolve_effective_backend, select_onnx_providers
from backend.models import FusionSettings, ProjectState


class DepthEngine:
    """Lazy-loaded Depth Anything V2 Small supporting ONNX FP16 (49MB) and PyTorch (95MB)."""

    MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
    ONNX_REPO = "onnx-community/depth-anything-v2-small"
    ONNX_FILE = "onnx/model_fp16.onnx"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pipe = None
        self._onnx_session = None
        self._backend: Optional[str] = None

    @property
    def is_loaded(self) -> bool:
        return self._pipe is not None or self._onnx_session is not None

    def _ensure_loaded_pytorch(self) -> None:
        if self._pipe is not None and self._backend == "pytorch":
            return
        if self.is_loaded:
            self._unload_unlocked()
        import torch
        from transformers import pipeline

        device = 0 if torch.cuda.is_available() else -1
        self._pipe = pipeline(
            task="depth-estimation",
            model=self.MODEL_ID,
            device=device,
            model_kwargs={"cache_dir": str(MODELS_CACHE_DIR)},
        )
        self._backend = "pytorch"

    def _ensure_loaded_onnx(self) -> None:
        if self._onnx_session is not None and self._backend == "onnx":
            return
        if self.is_loaded:
            self._unload_unlocked()
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download

        onnx_path = hf_hub_download(
            repo_id=self.ONNX_REPO,
            filename=self.ONNX_FILE,
            cache_dir=str(MODELS_CACHE_DIR),
        )
        providers = select_onnx_providers()
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._onnx_session = ort.InferenceSession(
            onnx_path, sess_options=sess_opts, providers=providers
        )
        self._backend = "onnx"

    def _unload_unlocked(self) -> None:
        if self._pipe is not None:
            del self._pipe
            self._pipe = None
        if self._onnx_session is not None:
            del self._onnx_session
            self._onnx_session = None
        self._backend = None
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
        auto_unload: bool = False,
        backend: Optional[str] = None,
    ) -> np.ndarray:
        """Return normalized float32 depth in [0, 1] where 1=closer, 0=farther."""
        pref = backend or load_config().inference_backend
        eff_backend = resolve_effective_backend(pref)

        with self._lock:
            if eff_backend == "onnx":
                self._ensure_loaded_onnx()
                assert self._onnx_session is not None
                rgb_np = np.array(pil_rgb.convert("RGB"), dtype=np.uint8)
                # Depth Anything V2 standard 518x518 ViT-S/14 input
                inp_img = cv2.resize(rgb_np, (518, 518), interpolation=cv2.INTER_CUBIC)
                mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
                std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
                inp_f = ((inp_img.astype(np.float32) / 255.0) - mean) / std
                inp_nchw = np.transpose(inp_f, (2, 0, 1))[None, ...]
                in_meta = self._onnx_session.get_inputs()[0]
                in_dtype = np.float16 if "float16" in str(in_meta.type) else np.float32
                out = self._onnx_session.run(None, {in_meta.name: inp_nchw.astype(in_dtype)})
                depth = out[0].astype(np.float32).squeeze()
            else:
                self._ensure_loaded_pytorch()
                assert self._pipe is not None
                out = self._pipe(pil_rgb.convert("RGB"))
                depth = np.array(out["depth"], dtype=np.float32)

            if depth.shape[:2] != (pil_rgb.height, pil_rgb.width):
                depth = cv2.resize(
                    depth, (pil_rgb.width, pil_rgb.height), interpolation=cv2.INTER_CUBIC
                )
            dmin, dmax = float(depth.min()), float(depth.max())
            if dmax - dmin > 1e-6:
                depth = (depth - dmin) / (dmax - dmin)
            else:
                depth = np.zeros_like(depth)
            if auto_unload:
                self._unload_unlocked()
            return depth


class ICLightEngine:
    """Lazy-loaded open-source IC-Light v1 (fbc: foreground + background conditioned) on SD1.5.

    Runs comfortably in 4-6GB VRAM (FP16) and unloads cleanly after computing the cached relit crop.
    """

    BASE_ID = "stablediffusionapi/realistic-vision-v51"
    ICLIGHT_REPO = "lllyasviel/ic-light"
    ICLIGHT_FILE = "iclight_sd15_fbc.safetensors"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pipe = None

    @property
    def is_loaded(self) -> bool:
        return self._pipe is not None

    def _ensure_loaded(self) -> None:
        if self._pipe is not None:
            return
        import torch
        import torch.nn as nn
        from diffusers import (
            AutoencoderKL,
            DPMSolverMultistepScheduler,
            StableDiffusionPipeline,
            UNet2DConditionModel,
        )
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        from transformers import CLIPTextModel, CLIPTokenizer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        cache_dir = str(MODELS_CACHE_DIR)

        tokenizer = CLIPTokenizer.from_pretrained(
            self.BASE_ID, subfolder="tokenizer", cache_dir=cache_dir
        )

        def _load_fp16_prefer(cls, subfolder: str):
            """Prefer FP16 variant weights to halve disk footprint when available."""
            if dtype == torch.float16:
                try:
                    return cls.from_pretrained(
                        self.BASE_ID,
                        subfolder=subfolder,
                        torch_dtype=dtype,
                        variant="fp16",
                        cache_dir=cache_dir,
                    )
                except Exception:
                    pass
            return cls.from_pretrained(
                self.BASE_ID,
                subfolder=subfolder,
                torch_dtype=dtype,
                cache_dir=cache_dir,
            )

        text_encoder = _load_fp16_prefer(CLIPTextModel, "text_encoder")
        vae = _load_fp16_prefer(AutoencoderKL, "vae")
        unet = _load_fp16_prefer(UNet2DConditionModel, "unet")

        # Expand conv_in from 4 -> 12 channels (noise + fg_latent + bg_latent)
        with torch.no_grad():
            new_conv_in = nn.Conv2d(
                12,
                unet.conv_in.out_channels,
                unet.conv_in.kernel_size,
                unet.conv_in.stride,
                unet.conv_in.padding,
            )
            new_conv_in.weight.zero_()
            new_conv_in.weight[:, :4, :, :].copy_(unet.conv_in.weight)
            new_conv_in.bias.copy_(unet.conv_in.bias)
            unet.conv_in = new_conv_in.to(dtype=dtype)

        fbc_path = hf_hub_download(
            repo_id=self.ICLIGHT_REPO, filename=self.ICLIGHT_FILE, cache_dir=cache_dir
        )
        sd_offset = load_file(fbc_path)
        sd_origin = unet.state_dict()
        sd_merged = {
            k: sd_origin[k] + sd_offset[k].to(sd_origin[k].dtype) for k in sd_origin.keys()
        }
        unet.load_state_dict(sd_merged, strict=True)
        del sd_offset, sd_origin, sd_merged

        orig_forward = unet.forward

        def hooked_forward(sample, timestep, encoder_hidden_states, **kwargs):
            c_concat = kwargs["cross_attention_kwargs"]["concat_conds"].to(sample)
            c_concat = torch.cat(
                [c_concat] * (sample.shape[0] // c_concat.shape[0]), dim=0
            )
            new_sample = torch.cat([sample, c_concat], dim=1)
            kwargs["cross_attention_kwargs"] = {
                k: v
                for k, v in kwargs["cross_attention_kwargs"].items()
                if k != "concat_conds"
            }
            return orig_forward(new_sample, timestep, encoder_hidden_states, **kwargs)

        unet.forward = hooked_forward

        scheduler = DPMSolverMultistepScheduler(
            num_train_timesteps=1000,
            beta_start=0.00085,
            beta_end=0.012,
            algorithm_type="dpmsolver++",
            use_karras_sigmas=True,
        )

        pipe = StableDiffusionPipeline(
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            unet=unet,
            scheduler=scheduler,
            safety_checker=None,
            feature_extractor=None,
            requires_safety_checker=False,
        ).to(device)
        # Keep native fused SDPA on >=8GB GPUs for ~30% faster inference; only slice on low-VRAM cards
        try:
            vram_gb = (
                torch.cuda.get_device_properties(0).total_memory / (1024**3)
                if device == "cuda"
                else 0.0
            )
            if vram_gb < 7.5:
                pipe.enable_attention_slicing()
        except Exception:
            pass
        self._pipe = pipe

    def _unload_unlocked(self) -> None:
        if self._pipe is not None:
            del self._pipe
            self._pipe = None
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
            except Exception:
                pass

    def unload(self) -> None:
        with self._lock:
            self._unload_unlocked()

    def relight_crop(
        self,
        fg_on_gray_u8: np.ndarray,
        bg_crop_u8: np.ndarray,
        prompt: str,
        seed: int = 42,
        steps: int = 12,
        auto_unload: bool = True,
    ) -> np.ndarray:
        """Run IC-Light fbc on matching HxW (divisible by 64) foreground & background crops."""
        import torch

        with self._lock:
            self._ensure_loaded()
            assert self._pipe is not None
            pipe = self._pipe
            device = pipe.device
            dtype = pipe.unet.dtype
            h, w = fg_on_gray_u8.shape[:2]

            def to_latent(img_u8: np.ndarray) -> torch.Tensor:
                t = (
                    torch.from_numpy(img_u8.astype(np.float32) / 127.5 - 1.0)
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    .to(device, dtype=dtype)
                )
                return pipe.vae.encode(t).latent_dist.mode() * pipe.vae.config.scaling_factor

            with torch.no_grad():
                fg_lat = to_latent(fg_on_gray_u8)
                bg_lat = to_latent(bg_crop_u8)
                concat_conds = torch.cat([fg_lat, bg_lat], dim=1)
                gen = torch.Generator(device=device).manual_seed(seed)
                out = pipe(
                    prompt=prompt,
                    negative_prompt="lowres, bad anatomy, cropped, worst quality, blurry",
                    width=w,
                    height=h,
                    num_inference_steps=steps,
                    guidance_scale=2.0,
                    generator=gen,
                    cross_attention_kwargs={"concat_conds": concat_conds},
                ).images[0]

            result = np.array(out, dtype=np.float32) / 255.0
            if auto_unload:
                self._unload_unlocked()
            return result


depth_engine = DepthEngine()
iclight_engine = ICLightEngine()


# ---------------------------------------------------------------------------
# Pure Physical Optics & Computer Vision Building Blocks (Route 1 + Route 2)
# ---------------------------------------------------------------------------


def ensure_bg_depth(project_dir: Path, bg_rgb_pil: Image.Image, auto_unload: bool = False) -> np.ndarray:
    """Compute or load cached background depth map (float32 [0,1], 1=closer)."""
    cache_path = project_dir / "assets" / "bg_depth.png"
    target_w, target_h = bg_rgb_pil.size
    if cache_path.exists():
        d_img = Image.open(cache_path).convert("L")
        if d_img.size != (target_w, target_h):
            d_img = d_img.resize((target_w, target_h), Image.Resampling.BICUBIC)
        return np.array(d_img, dtype=np.float32) / 255.0

    # Infer on max 1024px for speed & low VRAM
    max_s = max(target_w, target_h)
    if max_s > 1024:
        r = 1024.0 / max_s
        inf_img = bg_rgb_pil.resize(
            (max(64, int(target_w * r)), max(64, int(target_h * r))),
            Image.Resampling.LANCZOS,
        )
    else:
        inf_img = bg_rgb_pil
    d_small = depth_engine.predict_depth(inf_img, auto_unload=auto_unload)
    d_u8 = np.clip(d_small * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(d_u8, mode="L").save(cache_path, format="PNG")
    if d_small.shape[:2] != (target_h, target_w):
        return cv2.resize(d_small, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
    return d_small


def ensure_char_depth(
    project_dir: Path,
    cutout_pil: Image.Image,
    cutout_version: int,
    auto_unload: bool = False,
) -> np.ndarray:
    """Compute or load cached character depth map (float32 [0,1], 1=closer).

    Prefers DA3-SMALL in PyTorch mode (faster + cleaner 3D volume gradient), and always
    normalizes strictly inside foreground alpha > 0.5 to avoid border extremes crushing range.
    """
    eff_backend = resolve_effective_backend(load_config().inference_backend)
    use_da3 = eff_backend == "pytorch" and is_da3_available()
    prefix = "char_depth_da3" if use_da3 else "char_depth"
    cache_path = project_dir / "assets" / f"{prefix}_v{cutout_version}.png"
    cw, ch = cutout_pil.size
    if cache_path.exists():
        d_img = Image.open(cache_path).convert("L")
        if d_img.size != (cw, ch):
            d_img = d_img.resize((cw, ch), Image.Resampling.BICUBIC)
        return np.array(d_img, dtype=np.float32) / 255.0

    assets_dir = project_dir / "assets"
    for old in assets_dir.glob(f"{prefix}_v*.png"):
        try:
            old.unlink()
        except Exception:
            pass

    rgba = cutout_pil.convert("RGBA")
    alpha_full = np.array(rgba.split()[3], dtype=np.float32) / 255.0
    on_white = Image.new("RGB", (cw, ch), (255, 255, 255))
    on_white.paste(rgba, mask=rgba.split()[3])
    max_s = max(cw, ch)
    if max_s > 768:
        r = 768.0 / max_s
        sw, sh = max(64, int(cw * r)), max(64, int(ch * r))
        inf_img = on_white.resize((sw, sh), Image.Resampling.LANCZOS)
        inf_alpha = cv2.resize(alpha_full, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        inf_img = on_white
        inf_alpha = alpha_full

    d_small: Optional[np.ndarray] = None
    if use_da3:
        try:
            d_small = da3_engine.predict_depth(inf_img, alpha=inf_alpha, auto_unload=auto_unload)
        except Exception:
            d_small = None

    if d_small is None:
        raw_d = depth_engine.predict_depth(inf_img, auto_unload=auto_unload)
        d_small = normalize_depth_in_mask(raw_d, alpha=inf_alpha)

    d_u8 = np.clip(d_small * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(d_u8, mode="L").save(cache_path, format="PNG")
    if d_small.shape[:2] != (ch, cw):
        return cv2.resize(d_small, (cw, ch), interpolation=cv2.INTER_CUBIC)
    return d_small


def ensure_char_normal(
    project_dir: Path,
    cutout_pil: Image.Image,
    cutout_version: int,
    auto_unload: bool = False,
) -> Optional[np.ndarray]:
    """Compute or load cached DSINE surface normals (H, W, 3) float32 in AniMelt (+Z camera) frame.

    Returns None in ONNX mode or when DSINE weights are absent so callers fall back seamlessly.
    """
    eff_backend = resolve_effective_backend(load_config().inference_backend)
    if eff_backend != "pytorch" or not is_dsine_available():
        return None

    cache_path = project_dir / "assets" / f"char_normal_dsine_v{cutout_version}.npy"
    cw, ch = cutout_pil.size
    if cache_path.exists():
        try:
            arr = np.load(str(cache_path)).astype(np.float32)
            if arr.ndim == 3 and arr.shape[2] == 3:
                if arr.shape[:2] != (ch, cw):
                    arr = cv2.resize(arr, (cw, ch), interpolation=cv2.INTER_LINEAR)
                    arr /= np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), 1e-6)
                return arr
        except Exception:
            pass

    assets_dir = project_dir / "assets"
    for old in assets_dir.glob("char_normal_dsine_v*.npy"):
        try:
            old.unlink()
        except Exception:
            pass

    rgba = cutout_pil.convert("RGBA")
    alpha_full = np.array(rgba.split()[3], dtype=np.float32) / 255.0
    on_white = Image.new("RGB", (cw, ch), (255, 255, 255))
    on_white.paste(rgba, mask=rgba.split()[3])
    try:
        normal = dsine_engine.predict_normal(on_white, alpha=alpha_full, max_side=1024, auto_unload=auto_unload)
    except Exception:
        return None

    try:
        np.save(str(cache_path), normal.astype(np.float16))
    except Exception:
        pass
    return normal


def estimate_auto_light(bg_rgb: np.ndarray) -> tuple[float, float, float]:
    """Estimate dominant light source (x, y, z) from real photo.

    Locks onto bright sun/lamp discs via connected-component peak centroid,
    and automatically switches to backlit (negative light_z) when a strong
    direct light source sits behind the subject inside the frame.
    """
    small = cv2.resize(bg_rgb, (160, 160), interpolation=cv2.INTER_AREA)
    luma = (0.2126 * small[..., 0] + 0.7152 * small[..., 1] + 0.0722 * small[..., 2]).astype(
        np.float32
    )
    # Focus on upper 75% (sky / sun / windows / ceiling lights)
    top_h = 120
    top = luma[:top_h, :]
    p25 = float(np.percentile(luma, 25))
    p98 = float(np.percentile(top, 98))

    # 1) Try to lock onto a concentrated bright sun/lamp disc (luma >= 0.93)
    sun_thresh = max(0.92, float(np.percentile(top, 96)))
    sun_mask = (top >= sun_thresh).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(sun_mask, connectivity=8)

    best_idx = -1
    best_score = -1.0
    total_area = float(top_h * 160)
    for idx in range(1, num_labels):
        area = float(stats[idx, cv2.CC_STAT_AREA])
        area_ratio = area / total_area
        if area < 6 or area_ratio > 0.42:
            continue
        comp_luma = top[labels == idx]
        peak = float(comp_luma.max())
        mean_v = float(comp_luma.mean())
        # Favor compact, ultra-bright discs (sun / window highlight)
        score = (peak * 0.6 + mean_v * 0.4) * (min(area_ratio, 0.14) ** 0.35)
        if score > best_score:
            best_score = score
            best_idx = idx

    if best_idx > 0:
        ys, xs = np.where(labels == best_idx)
        weights = np.clip(top[ys, xs] - 0.85, 0.02, 1.0) ** 2
        lx = float(np.clip(np.average(xs, weights=weights) / 160.0, 0.06, 0.94))
        ly = float(np.clip(np.average(ys, weights=weights) / 160.0, 0.05, 0.68))
        comp_peak = float(top[ys, xs].max())
        # Strong sun/bright source directly visible inside upper frame + real contrast => backlit!
        is_strong_backlight = (comp_peak >= 0.95) and ((p98 - p25) >= 0.42)
        lz = -0.68 if is_strong_backlight else 0.15
        return round(lx, 3), round(ly, 3), round(lz, 2)

    # 2) Fallback: weighted centroid of top 8% brightest upper pixels
    thresh = float(np.percentile(top, 92))
    ys, xs = np.where(top >= thresh)
    if len(xs) == 0:
        return 0.25, 0.20, 0.25
    weights = np.clip(top[ys, xs] - thresh + 0.02, 0.01, 1.0)
    lx = float(np.clip(np.average(xs, weights=weights) / 160.0, 0.08, 0.92))
    ly = float(np.clip(np.average(ys, weights=weights) / 160.0, 0.06, 0.65))
    return round(lx, 3), round(ly, 3), 0.20


def estimate_auto_light_pos(bg_rgb: np.ndarray) -> tuple[float, float]:
    """Backward-compatible wrapper returning (light_x, light_y)."""
    lx, ly, _ = estimate_auto_light(bg_rgb)
    return lx, ly


def depth_to_smooth_normals(
    depth: np.ndarray,
    alpha: np.ndarray,
    strength: float = 2.6,
) -> np.ndarray:
    """Compute smooth anime-friendly 3D surface normals (Nx, Ny, Nz) in [-1, 1].

    Normals are smooth low-frequency fields, so computing at <= 1024px and upsampling
    is visually identical while ~20-30x faster on 4K-6K full-res exports.
    """
    orig_h, orig_w = depth.shape
    max_side = max(orig_h, orig_w)
    if max_side > 1024:
        r = 1024.0 / float(max_side)
        sw = max(64, int(round(orig_w * r)))
        sh = max(64, int(round(orig_h * r)))
        d_work = cv2.resize(depth.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
        a_work = cv2.resize(alpha.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        d_work = depth.astype(np.float32)
        a_work = alpha.astype(np.float32)

    h, w = d_work.shape
    a_bin = (a_work > 0.25).astype(np.uint8)
    dist = cv2.distanceTransform(a_bin, cv2.DIST_L2, 5).astype(np.float32)
    max_d = max(1.0, float(dist.max()))
    pillow = np.sqrt(np.clip(dist / (max_d * 0.45), 0.0, 1.0)).astype(np.float32)

    k = max(5, int(round(min(h, w) * 0.032)) | 1)
    d_smooth = cv2.GaussianBlur(d_work, (k, k), 0)
    mask = a_work > 0.25
    if np.any(mask):
        p5, p95 = np.percentile(d_smooth[mask], [5, 95])
        d_norm = np.clip((d_smooth - float(p5)) / max(1e-4, float(p95 - p5)), 0.0, 1.0).astype(
            np.float32
        )
    else:
        d_norm = d_smooth

    combined = (0.65 * d_norm + 0.35 * pillow).astype(np.float32)
    combined = cv2.GaussianBlur(combined, (k, k), 0).astype(np.float32)

    gx = cv2.Sobel(combined, cv2.CV_32F, 1, 0, ksize=5) / 16.0
    gy = cv2.Sobel(combined, cv2.CV_32F, 0, 1, ksize=5) / 16.0

    scale = float(min(h, w)) * 0.015 * strength
    nx = -gx * scale
    ny = -gy * scale
    nz = np.ones_like(nx, dtype=np.float32)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    N_small = np.stack([nx / norm, ny / norm, nz / norm], axis=-1)
    if (h, w) != (orig_h, orig_w):
        return cv2.resize(N_small, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    return N_small


def sample_scene_lighting(
    bg_rgb: np.ndarray,
    light_x: float,
    light_y: float,
    light_z: float = 0.25,
) -> dict:
    """Analyze real photo shadow floor, daylight/indoor key tint, sky fill, and directional vector."""
    # Downsample to <= 360px for O(1) ms statistical sampling on 24MP+ exports
    orig_h, orig_w = bg_rgb.shape[:2]
    if max(orig_h, orig_w) > 360:
        r = 360.0 / float(max(orig_h, orig_w))
        sample_bg = cv2.resize(
            bg_rgb,
            (max(32, int(round(orig_w * r))), max(32, int(round(orig_h * r)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        sample_bg = bg_rgb

    h, w = sample_bg.shape[:2]
    luma = 0.2126 * sample_bg[..., 0] + 0.7152 * sample_bg[..., 1] + 0.0722 * sample_bg[..., 2]

    p05 = float(np.percentile(luma, 5))
    p15 = float(np.percentile(luma, 15))
    p50 = float(np.percentile(luma, 50))
    p85 = float(np.percentile(luma, 85))

    dark_px = sample_bg[luma <= max(p15, 0.08)]
    shadow_rgb = (
        np.median(dark_px, axis=0)
        if len(dark_px)
        else np.array([0.07, 0.08, 0.10], dtype=np.float32)
    )
    sky_rgb = np.median(sample_bg[: max(1, h // 3), :].reshape(-1, 3), axis=0)
    ground_rgb = np.median(sample_bg[int(h * 0.75) :, :].reshape(-1, 3), axis=0)

    # Neutral high-luminance key tint (prevents saturated walls/signs from dyeing hair!)
    hi_mask = luma >= p85
    if np.any(hi_mask):
        hi_px = sample_bg[hi_mask]
        hi_sat = hi_px.max(axis=1) - hi_px.min(axis=1)
        neutral_hi = hi_px[hi_sat <= np.percentile(hi_sat, 50) + 0.06]
        raw_key = np.median(neutral_hi, axis=0) if len(neutral_hi) else np.median(hi_px, axis=0)
    else:
        raw_key = np.array([0.98, 0.96, 0.93], dtype=np.float32)
    raw_key = raw_key / max(0.3, float(raw_key.max()))
    key_luma = float(0.2126 * raw_key[0] + 0.7152 * raw_key[1] + 0.0722 * raw_key[2])
    desat_key = key_luma + (raw_key - key_luma) * 0.28
    desat_key = desat_key / max(0.3, float(desat_key.max()))
    key_tint = np.array([1.0, 0.97, 0.92], dtype=np.float32) * 0.55 + desat_key * 0.45
    key_tint = key_tint / max(0.3, float(key_tint.max()))

    # Convert canvas light handle (light_x, light_y, light_z) -> 3D light vector pointing toward source
    dx = (light_x - 0.5) * 2.0  # -1 (left) .. +1 (right)
    dy = (light_y - 0.5) * 2.0  # -1 (top) .. +1 (bottom)
    dz = float(np.clip(light_z, -0.85, 1.0))  # negative = backlit, 0 = side, positive = front
    lvec = np.array([dx, dy, dz], dtype=np.float32)
    lvec /= np.linalg.norm(lvec) + 1e-6

    l2d = np.array([dx, dy], dtype=np.float32)
    l2d_norm = float(np.linalg.norm(l2d))
    if l2d_norm > 1e-4:
        l2d /= l2d_norm
    else:
        l2d = np.array([0.0, -1.0], dtype=np.float32)

    return {
        "p05": p05,
        "p50": p50,
        "shadow_rgb": shadow_rgb.astype(np.float32),
        "sky_rgb": sky_rgb.astype(np.float32),
        "ground_rgb": ground_rgb.astype(np.float32),
        "key_tint": key_tint.astype(np.float32),
        "light_dir": lvec,
        "light_dir_2d": l2d,
        "light_x": light_x,
        "light_y": light_y,
        "light_z": dz,
    }


def _extract_lineart_protect_mask(char_rgb: np.ndarray, char_a: np.ndarray) -> np.ndarray:
    """Return float32 mask in [0.15, 1.0] where dark anime ink outlines are near 0.15 so highlights never wash them out."""
    luma = (0.2126 * char_rgb[..., 0] + 0.7152 * char_rgb[..., 1] + 0.0722 * char_rgb[..., 2]).astype(
        np.float32
    )
    h, w = luma.shape
    max_s = max(h, w)
    if max_s > 1024:
        r = 1024.0 / float(max_s)
        sw = max(64, int(round(w * r)))
        sh = max(64, int(round(h * r)))
        l_s = cv2.resize(luma, (sw, sh), interpolation=cv2.INTER_AREA)
        blur_s = cv2.GaussianBlur(l_s, (0, 0), sigmaX=3.5, sigmaY=3.5)
        local_dark_s = np.clip((blur_s - l_s - 0.08) / 0.18, 0.0, 1.0)
        ink_s = local_dark_s * np.clip((0.32 - l_s) / 0.24, 0.0, 1.0)
        ink = cv2.resize(ink_s, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        blur = cv2.GaussianBlur(luma, (0, 0), sigmaX=3.5, sigmaY=3.5)
        local_dark = np.clip((blur - luma - 0.08) / 0.18, 0.0, 1.0)
        ink = local_dark * np.clip((0.32 - luma) / 0.24, 0.0, 1.0)
    return np.clip(1.0 - ink * 0.85 * (char_a > 0.2).astype(np.float32), 0.15, 1.0).astype(np.float32)


def build_auto_iclight_prompt(bg_rgb: np.ndarray) -> str:
    """Automatically build a clean environment lighting prompt for IC-Light from photo stats."""
    luma = float(np.mean(0.2126 * bg_rgb[..., 0] + 0.7152 * bg_rgb[..., 1] + 0.0722 * bg_rgb[..., 2]))
    mean_rgb = bg_rgb.reshape(-1, 3).mean(axis=0)
    warmth = float(mean_rgb[0] - mean_rgb[2])
    if luma < 0.25:
        mood = "night scene ambient lighting, soft moody shadows"
    elif warmth > 0.08:
        mood = "warm golden hour sunlight, soft natural shadows"
    elif warmth < -0.06:
        mood = "natural outdoor daylight, clear blue sky ambient light"
    else:
        mood = "natural soft daylight, balanced ambient illumination"
    return f"anime illustration character, {mood}, detailed, high quality"


def estimate_sensor_noise_sigma(bg_rgb: np.ndarray) -> float:
    """Robustly estimate true fine-grain camera sensor noise sigma (fast strided tile sampling)."""
    h, w = bg_rgb.shape[:2]
    # Sample at most an 8x8 grid of 96x96 native-pixel tiles (O(1) ms even on 50MP photos)
    tile = min(96, max(32, min(h, w) // 4))
    step_y = max(tile, (h - tile) // 8) if h > tile else tile
    step_x = max(tile, (w - tile) // 8) if w > tile else tile
    kernel = np.array([[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]], dtype=np.float32) / np.sqrt(20.0)
    sigmas: list[float] = []
    for y in range(0, max(1, h - tile + 1), step_y):
        for x in range(0, max(1, w - tile + 1), step_x):
            patch_rgb = bg_rgb[y : y + tile, x : x + tile]
            patch = (
                0.2126 * patch_rgb[..., 0]
                + 0.7152 * patch_rgb[..., 1]
                + 0.0722 * patch_rgb[..., 2]
            ).astype(np.float32)
            mean_v = float(patch.mean())
            if mean_v < 0.06 or mean_v > 0.94:
                continue
            hp = cv2.filter2D(patch, cv2.CV_32F, kernel)
            mad = float(np.median(np.abs(hp)))
            sigmas.append(1.4826 * mad)
    if not sigmas:
        return 0.010
    est = float(np.percentile(sigmas, 20))
    return float(np.clip(est, 0.004, 0.024))


def generate_fine_sensor_grain(
    rgb: np.ndarray,
    sigma: float,
    seed: int = 42,
    alpha_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Generate clean, non-blotchy fine DSLR sensor grain (only inside character bbox when mask given)."""
    if sigma <= 1e-5:
        return rgb
    h, w = rgb.shape[:2]
    if alpha_mask is not None:
        ys, xs = np.where(alpha_mask > 0.01)
        if len(xs) == 0:
            return rgb
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        sub = rgb[y0:y1, x0:x1]
        sh, sw = sub.shape[:2]
        rng = np.random.default_rng(seed)
        luma_n = rng.normal(0.0, sigma, size=(sh, sw, 1)).astype(np.float32)
        chroma_n = rng.normal(0.0, sigma * 0.22, size=(sh, sw, 3)).astype(np.float32)
        noise = luma_n * 0.92 + chroma_n
        luma = (0.2126 * sub[..., 0] + 0.7152 * sub[..., 1] + 0.0722 * sub[..., 2])[..., None]
        mid_w = 1.0 - 0.50 * np.abs(2.0 * luma - 1.0)
        out = rgb.copy()
        out[y0:y1, x0:x1] = np.clip(sub + noise * mid_w, 0.0, 1.0)
        return out

    rng = np.random.default_rng(seed)
    luma_n = rng.normal(0.0, sigma, size=(h, w, 1)).astype(np.float32)
    chroma_n = rng.normal(0.0, sigma * 0.22, size=(h, w, 3)).astype(np.float32)
    noise = luma_n * 0.92 + chroma_n
    luma = (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2])[..., None]
    mid_w = 1.0 - 0.50 * np.abs(2.0 * luma - 1.0)
    return np.clip(rgb + noise * mid_w, 0.0, 1.0)


def masked_lowpass(img: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    orig_h, orig_w = img.shape[:2]
    if max(orig_h, orig_w) > 1024 and sigma >= 6.0:
        r = 1024.0 / float(max(orig_h, orig_w))
        sw = max(64, int(round(orig_w * r)))
        sh = max(64, int(round(orig_h * r)))
        img_s = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
        m_s = cv2.resize(mask.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
        sig_s = max(1.0, sigma * r)
        num = cv2.GaussianBlur(img_s * m_s[..., None], (0, 0), sigmaX=sig_s, sigmaY=sig_s)
        den = cv2.GaussianBlur(m_s, (0, 0), sigmaX=sig_s, sigmaY=sig_s)[..., None]
        res_s = num / np.maximum(den, 1e-4)
        return cv2.resize(res_s, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    m = mask[..., None].astype(np.float32)
    num = cv2.GaussianBlur(img * m, (0, 0), sigmaX=sigma, sigmaY=sigma)
    den = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigmaX=sigma, sigmaY=sigma)[..., None]
    return num / np.maximum(den, 1e-4)


def render_auto_cast_shadow(
    bg_rgb: np.ndarray,
    char_a: np.ndarray,
    fusion: FusionSettings,
    lighting: dict,
) -> np.ndarray:
    """Render physically grounded automatic cast shadow + tight contact AO onto bg_rgb."""
    if fusion.shadow_mode == "none" or fusion.shadow_opacity <= 1e-4:
        return bg_rgb
    if not np.any(char_a > 0.2):
        return bg_rgb

    h, w = bg_rgb.shape[:2]
    ys, xs = np.where(char_a > 0.2)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    bh = max(1, y1 - y0)
    bw = max(1, x1 - x0)

    # Light direction opposite vector determines shadow throw
    throw_x = -(fusion.light_x - 0.5) * 1.35  # light on left -> shadow goes right
    # Higher light (light_y near 0) -> shorter shadow; lower light -> longer shadow
    elev = float(np.clip(0.22 + fusion.light_y * 0.55, 0.18, 0.72))

    bg_luma = 0.2126 * bg_rgb[..., 0] + 0.7152 * bg_rgb[..., 1] + 0.0722 * bg_rgb[..., 2]
    # Background luminance protection: real shadows don't double-darken already dark ground shadows!
    luma_guard = np.clip((bg_luma - 0.08) / 0.35, 0.15, 1.0)
    # Shadow tint matches real photo shadow color (cool sky-tinted dark, never muddy pure black)
    shd_tint = np.clip(lighting["shadow_rgb"] * 0.55 + 0.06, 0.04, 0.28)

    if fusion.shadow_mode == "wall":
        # Offset soft drop shadow behind character on nearby wall
        ox = int(round(throw_x * bw * 0.14))
        oy = int(round((0.5 - fusion.light_y) * bh * 0.08 + bh * 0.03))
        M = np.array([[1.0, 0.0, float(ox)], [0.0, 1.0, float(oy)]], dtype=np.float32)
        shd = cv2.warpAffine(char_a, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0)
        sigma = max(4.0, bh * 0.035)
        shd_soft = cv2.GaussianBlur(shd, (0, 0), sigmaX=sigma, sigmaY=sigma)
        # Tight contact AO right around silhouette edge
        ao = cv2.GaussianBlur(char_a, (0, 0), sigmaX=max(2.0, bh * 0.012), sigmaY=max(2.0, bh * 0.012))
        mask = np.clip(shd_soft * 0.75 + ao * 0.35, 0.0, 1.0) * fusion.shadow_opacity * luma_guard
        out = bg_rgb * (1.0 - mask[..., None]) + (bg_rgb * shd_tint[None, None, :]) * mask[..., None]
        return np.clip(out, 0.0, 1.0)

    # Ground cast shadow: shear & flatten silhouette anchored at feet baseline y1
    shear = throw_x * 0.85
    scale_y = -elev * 0.42  # flatten onto ground plane
    # Map (x, y) -> (x + shear * (y1 - y), y1 + (y1 - y) * (-scale_y))
    # Using affine matrix around baseline y = y1
    M = np.array(
        [
            [1.0, -shear, shear * y1],
            [0.0, scale_y, y1 * (1.0 - scale_y)],
        ],
        dtype=np.float32,
    )
    raw_shd = cv2.warpAffine(char_a, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0)

    # Distance-dependent progressive blur (compute at <= 1024px since cast shadows are pure low-frequency!)
    max_s = max(h, w)
    if max_s > 1024:
        r = 1024.0 / float(max_s)
        sw = max(64, int(round(w * r)))
        sh = max(64, int(round(h * r)))
        shd_s = cv2.resize(raw_shd, (sw, sh), interpolation=cv2.INTER_AREA)
        s_near = max(1.5, bh * 0.012 * r)
        s_mid = max(4.0, bh * 0.035 * r)
        s_far = max(8.0, bh * 0.075 * r)
        b_near_s = cv2.GaussianBlur(shd_s, (0, 0), sigmaX=s_near, sigmaY=s_near)
        b_mid_s = cv2.GaussianBlur(shd_s, (0, 0), sigmaX=s_mid, sigmaY=s_mid)
        b_far_s = cv2.GaussianBlur(shd_s, (0, 0), sigmaX=s_far, sigmaY=s_far)
        y1_s = y1 * r
        yy_s = np.arange(sh, dtype=np.float32)[:, None]
        dist_y_s = np.clip((yy_s - float(y1_s)) / max(4.0, bh * elev * 0.45 * r), 0.0, 1.0)
        w_near_s = np.clip(1.0 - dist_y_s * 2.0, 0.0, 1.0)
        w_far_s = np.clip((dist_y_s - 0.35) / 0.65, 0.0, 1.0)
        w_mid_s = np.clip(1.0 - w_near_s - w_far_s, 0.0, 1.0)
        cast_s = (b_near_s * w_near_s + b_mid_s * w_mid_s + b_far_s * w_far_s) * (1.0 - 0.45 * dist_y_s)
        cast = cv2.resize(cast_s, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        s_near = max(2.0, bh * 0.012)
        s_mid = max(6.0, bh * 0.035)
        s_far = max(14.0, bh * 0.075)
        b_near = cv2.GaussianBlur(raw_shd, (0, 0), sigmaX=s_near, sigmaY=s_near)
        b_mid = cv2.GaussianBlur(raw_shd, (0, 0), sigmaX=s_mid, sigmaY=s_mid)
        b_far = cv2.GaussianBlur(raw_shd, (0, 0), sigmaX=s_far, sigmaY=s_far)

        yy = np.arange(h, dtype=np.float32)[:, None]
        dist_y = np.clip((yy - float(y1)) / max(10.0, bh * elev * 0.45), 0.0, 1.0)
        w_near = np.clip(1.0 - dist_y * 2.0, 0.0, 1.0)
        w_far = np.clip((dist_y - 0.35) / 0.65, 0.0, 1.0)
        w_mid = np.clip(1.0 - w_near - w_far, 0.0, 1.0)
        cast = (b_near * w_near + b_mid * w_mid + b_far * w_far) * (1.0 - 0.45 * dist_y)

    # Tight Contact AO right under bottom 4% of character
    foot_band = np.zeros_like(char_a)
    fy0 = max(0, y1 - max(4, int(bh * 0.045)))
    foot_band[fy0 : min(h, y1 + 2), x0 : min(w, x1 + 1)] = char_a[
        fy0 : min(h, y1 + 2), x0 : min(w, x1 + 1)
    ]
    if max_s > 1024:
        r = 1024.0 / float(max_s)
        sw = max(64, int(round(w * r)))
        sh = max(64, int(round(h * r)))
        fb_s = cv2.resize(foot_band, (sw, sh), interpolation=cv2.INTER_AREA)
        ao_s = cv2.GaussianBlur(
            fb_s, (0, 0), sigmaX=max(1.5, bw * 0.045 * r), sigmaY=max(1.2, bh * 0.014 * r)
        )
        ao = cv2.resize(ao_s, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        ao = cv2.GaussianBlur(
            foot_band, (0, 0), sigmaX=max(3.0, bw * 0.045), sigmaY=max(2.0, bh * 0.014)
        )
    ao = np.clip(ao * 1.45, 0.0, 1.0)

    total_shd = np.clip(cast * 0.72 + ao * 0.58, 0.0, 1.0) * fusion.shadow_opacity * luma_guard
    out = bg_rgb * (1.0 - total_shd[..., None]) + (bg_rgb * shd_tint[None, None, :]) * total_shd[..., None]
    return np.clip(out, 0.0, 1.0)


def compute_ai_relight_cache(
    project_dir: Path,
    state: ProjectState,
    auto_unload: bool = True,
) -> Path:
    """Compute & cache Route 2 IC-Light fbc relit crop for the character's current placement."""
    bg_path = project_dir / "assets" / "bg_preview.jpg"
    if not bg_path.exists() and state.bg_filename:
        bg_path = project_dir / "assets" / state.bg_filename
    cutout_path = project_dir / "assets" / "char_cutout.png"
    if not bg_path.exists() or not cutout_path.exists():
        raise ValueError("需要同时导入实景底图和角色抠图后才能计算 AI 环境光场")

    bg_pil = Image.open(bg_path).convert("RGB")
    bg_w, bg_h = bg_pil.size
    char_pil = Image.open(cutout_path).convert("RGBA")
    if state.transform.flip_x:
        char_pil = char_pil.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

    char_canvas = _warp_rgba_to_canvas(char_pil, state, bg_w, bg_h)
    bg_rgb = np.array(bg_pil, dtype=np.float32) / 255.0

    ys, xs = np.where(char_canvas[..., 3] > 0.15)
    if len(xs) == 0:
        raise ValueError("角色不在画布可见范围内")
    dx0, dx1 = int(xs.min()), int(xs.max()) + 1
    dy0, dy1 = int(ys.min()), int(ys.max()) + 1
    cw, ch = max(1, dx1 - dx0), max(1, dy1 - dy0)

    pad_x = int(cw * 0.30)
    pad_y = int(ch * 0.25)
    rx0 = max(0, dx0 - pad_x)
    ry0 = max(0, dy0 - pad_y)
    rx1 = min(bg_w, dx1 + pad_x)
    ry1 = min(bg_h, dy1 + pad_y)
    crop_w, crop_h = max(16, rx1 - rx0), max(16, ry1 - ry0)

    max_side = 512
    r_scale = max_side / float(max(crop_w, crop_h))
    inf_w = max(256, int(round(crop_w * r_scale / 64.0)) * 64)
    inf_h = max(256, int(round(crop_h * r_scale / 64.0)) * 64)

    c_crop_rgb = char_canvas[ry0:ry1, rx0:rx1, :3]
    c_crop_a = char_canvas[ry0:ry1, rx0:rx1, 3:4]
    fg_on_gray = c_crop_rgb * c_crop_a + 0.5 * (1.0 - c_crop_a)
    bg_crop = bg_rgb[ry0:ry1, rx0:rx1]

    fg_inf = cv2.resize(
        (np.clip(fg_on_gray, 0, 1) * 255).astype(np.uint8), (inf_w, inf_h), interpolation=cv2.INTER_AREA
    )
    bg_inf = cv2.resize(
        (np.clip(bg_crop, 0, 1) * 255).astype(np.uint8), (inf_w, inf_h), interpolation=cv2.INTER_AREA
    )

    prompt = build_auto_iclight_prompt(bg_rgb)
    relit_inf = iclight_engine.relight_crop(
        fg_inf, bg_inf, prompt=prompt, seed=42, steps=12, auto_unload=auto_unload
    )

    out_img_path = project_dir / "assets" / "ai_relit_crop.jpg"
    meta_path = project_dir / "assets" / "ai_relit_meta.json"
    Image.fromarray((np.clip(relit_inf, 0, 1) * 255).astype(np.uint8)).save(
        out_img_path, format="JPEG", quality=94
    )
    meta = {
        "rx0": rx0 / float(bg_w),
        "ry0": ry0 / float(bg_h),
        "rx1": rx1 / float(bg_w),
        "ry1": ry1 / float(bg_h),
        "cutout_version": state.cutout_version,
        "prompt": prompt,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_img_path


def _warp_rgba_to_canvas(
    char_pil: Image.Image,
    state: ProjectState,
    out_w: int,
    out_h: int,
) -> np.ndarray:
    """Affine-warp character RGBA into full canvas coordinates (premultiplied before resize to avoid dark fringes)."""
    cw, ch = char_pil.size
    target_char_h = max(1, int(round(state.transform.scale * out_h)))
    target_char_w = max(1, int(round(target_char_h * (cw / max(1.0, float(ch))))))

    raw_arr = np.array(char_pil, dtype=np.float32) / 255.0
    raw_premult = np.empty_like(raw_arr)
    raw_premult[..., :3] = raw_arr[..., :3] * raw_arr[..., 3:4]
    raw_premult[..., 3] = raw_arr[..., 3]
    resize_interp = (
        cv2.INTER_AREA
        if (target_char_w < cw or target_char_h < ch)
        else cv2.INTER_CUBIC
    )
    premult = cv2.resize(
        raw_premult, (target_char_w, target_char_h), interpolation=resize_interp
    )
    np.clip(premult, 0.0, 1.0, out=premult)

    cx_px = state.transform.cx * out_w
    cy_px = state.transform.cy * out_h
    angle_rad = np.deg2rad(state.transform.rotation)
    cos_a = float(np.cos(angle_rad))
    sin_a = float(np.sin(angle_rad))
    half_w = target_char_w * 0.5
    half_h = target_char_h * 0.5
    tx = cx_px - (cos_a * half_w - sin_a * half_h)
    ty = cy_px - (sin_a * half_w + cos_a * half_h)
    M = np.array([[cos_a, -sin_a, tx], [sin_a, cos_a, ty]], dtype=np.float32)

    warped = cv2.warpAffine(
        premult,
        M,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0.0, 0.0, 0.0, 0.0),
    )
    a = np.clip(warped[..., 3], 0.0, 1.0)
    rgb = np.where(a[..., None] > 1e-4, warped[..., :3] / np.maximum(a[..., None], 1e-4), 0.0)
    return np.dstack([np.clip(rgb, 0.0, 1.0), a])


def _warp_gray_to_canvas(
    gray_f32: np.ndarray,
    state: ProjectState,
    out_w: int,
    out_h: int,
) -> np.ndarray:
    ch, cw = gray_f32.shape[:2]
    target_char_h = max(1, int(round(state.transform.scale * out_h)))
    target_char_w = max(1, int(round(target_char_h * (cw / max(1.0, float(ch))))))
    resized = cv2.resize(gray_f32, (target_char_w, target_char_h), interpolation=cv2.INTER_CUBIC)
    cx_px = state.transform.cx * out_w
    cy_px = state.transform.cy * out_h
    angle_rad = np.deg2rad(state.transform.rotation)
    cos_a = float(np.cos(angle_rad))
    sin_a = float(np.sin(angle_rad))
    half_w = target_char_w * 0.5
    half_h = target_char_h * 0.5
    tx = cx_px - (cos_a * half_w - sin_a * half_h)
    ty = cy_px - (sin_a * half_w + cos_a * half_h)
    M = np.array([[cos_a, -sin_a, tx], [sin_a, cos_a, ty]], dtype=np.float32)
    return cv2.warpAffine(
        resized.astype(np.float32),
        M,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )


def _enhance_dsine_with_silhouette_normals(
    N_dsine: np.ndarray,
    alpha: np.ndarray,
    xy_gain: float = 1.65,
) -> np.ndarray:
    """Combine DSINE's crisp interior normals (hair/folds/face) with smooth silhouette pillow normals.

    Raw DSINE normals on 2D anime art tend to stay near-frontal (median Nz ~0.81, 5th pct ~0.57),
    which starves Fresnel rim lighting and flattens directional key contrast. Boosting tangential
    (Nx, Ny) relief and blending silhouette pillow normals near the outer contour restores rich
    golden backlit rims while keeping DSINE's fine interior shading intact.
    """
    h, w = alpha.shape[:2]
    # 1. Boost interior tangential relief so directional key/shadow contrast stays crisp
    nx = N_dsine[..., 0] * xy_gain
    ny = N_dsine[..., 1] * xy_gain
    nz = np.clip(N_dsine[..., 2], 0.05, 1.0)
    n_len = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    N_boost = np.stack([nx / n_len, ny / n_len, nz / n_len], axis=-1).astype(np.float32)

    # 2. Compute smooth outward silhouette pillow normals from alpha distance transform
    a_bin = (alpha > 0.25).astype(np.uint8)
    dist = cv2.distanceTransform(a_bin, cv2.DIST_L2, 5).astype(np.float32)
    max_d = max(1.0, float(dist.max()))
    norm_d = np.clip(dist / (max_d * 0.38), 0.0, 1.0)
    pillow = np.sqrt(norm_d).astype(np.float32)
    k = max(5, int(round(min(h, w) * 0.022)) | 1)
    pillow_s = cv2.GaussianBlur(pillow, (k, k), 0)

    gx = cv2.Sobel(pillow_s, cv2.CV_32F, 1, 0, ksize=5) / 16.0
    gy = cv2.Sobel(pillow_s, cv2.CV_32F, 0, 1, ksize=5) / 16.0
    p_scale = float(min(h, w)) * 0.036
    px = -gx * p_scale
    py = -gy * p_scale
    pz = np.ones_like(px, dtype=np.float32)
    p_len = np.sqrt(px * px + py * py + pz * pz) + 1e-6
    N_pillow = np.stack([px / p_len, py / p_len, pz / p_len], axis=-1).astype(np.float32)

    # 3. Blend silhouette pillow strongly near outer rim (norm_d -> 0), keep DSINE pure inside
    edge_w = ((1.0 - norm_d) ** 1.6 * 0.78)[..., None].astype(np.float32)
    N_mix = N_boost * (1.0 - edge_w) + N_pillow * edge_w
    m_len = np.linalg.norm(N_mix, axis=-1, keepdims=True)
    return (N_mix / np.maximum(m_len, 1e-6)).astype(np.float32)


def _warp_normal_to_canvas(
    normal_f32: np.ndarray,
    state: ProjectState,
    out_w: int,
    out_h: int,
) -> np.ndarray:
    """Warp (H, W, 3) character-space normals into canvas space, applying 2D rotation to (Nx, Ny)."""
    ch, cw = normal_f32.shape[:2]
    target_char_h = max(1, int(round(state.transform.scale * out_h)))
    target_char_w = max(1, int(round(target_char_h * (cw / max(1.0, float(ch))))))
    resized = cv2.resize(normal_f32, (target_char_w, target_char_h), interpolation=cv2.INTER_LINEAR)
    cx_px = state.transform.cx * out_w
    cy_px = state.transform.cy * out_h
    angle_rad = np.deg2rad(state.transform.rotation)
    cos_a = float(np.cos(angle_rad))
    sin_a = float(np.sin(angle_rad))
    half_w = target_char_w * 0.5
    half_h = target_char_h * 0.5
    tx = cx_px - (cos_a * half_w - sin_a * half_h)
    ty = cy_px - (sin_a * half_w + cos_a * half_h)
    M = np.array([[cos_a, -sin_a, tx], [sin_a, cos_a, ty]], dtype=np.float32)
    warped = cv2.warpAffine(
        resized.astype(np.float32),
        M,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0.0, 0.0, 1.0),
    )
    if abs(state.transform.rotation) > 1e-3:
        nx = warped[..., 0] * cos_a - warped[..., 1] * sin_a
        ny = warped[..., 0] * sin_a + warped[..., 1] * cos_a
        warped[..., 0] = nx
        warped[..., 1] = ny
    norm = np.linalg.norm(warped, axis=-1, keepdims=True)
    return (warped / np.maximum(norm, 1e-6)).astype(np.float32)


def apply_auto_fusion(
    project_dir: Path,
    state: ProjectState,
    bg_rgb: np.ndarray,
    bg_pil: Image.Image,
    char_pil: Image.Image,
    char_rgb: np.ndarray,
    char_a: np.ndarray,
    auto_unload_depth: bool = False,
    pre_char_depth: Optional[np.ndarray] = None,
    pre_char_normal: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply Route 1 (+ optional Route 2 IC-Light) physical auto-fusion.

    Returns (updated_bg_with_shadow, fused_char_rgb, fused_char_a).
    """
    fusion = state.fusion
    has_any_char_fx = (
        fusion.strength > 1e-4
        or fusion.shadow_mode != "none"
        or fusion.glass_reflection > 1e-4
        or fusion.dof_blur > 1e-4
        or fusion.depth_occlude_enabled
    )
    if not fusion.enabled or not has_any_char_fx:
        return bg_rgb, char_rgb, char_a

    out_h, out_w = bg_rgb.shape[:2]
    strength = float(fusion.strength)
    # Consolidated 2-mode lighting: "original" (preserve native) vs "directional" (+ optional IC-Light base)
    preserve_native = (
        fusion.light_mode == "original"
        or (fusion.preserve_original_lighting and fusion.light_mode != "ai")
    )
    lighting = sample_scene_lighting(bg_rgb, fusion.light_x, fusion.light_y, fusion.light_z)

    # 1. Auto Cast Shadow & Contact AO on background (below character)
    bg_out = render_auto_cast_shadow(bg_rgb, char_a, fusion, lighting)

    # 2. Adaptive Dynamic Range & Contrast Matching (works on both B&W manga & pastel watercolor!)
    mask = char_a > 0.35
    out_rgb = char_rgb.copy()
    c_luma = 0.2126 * out_rgb[..., 0] + 0.7152 * out_rgb[..., 1] + 0.0722 * out_rgb[..., 2]
    bg_luma = 0.2126 * bg_rgb[..., 0] + 0.7152 * bg_rgb[..., 1] + 0.0722 * bg_rgb[..., 2]

    if strength > 1e-4 and np.any(mask):
        c_p50 = float(np.percentile(c_luma[mask], 50))
        b_p50 = float(lighting["p50"])
        if preserve_native:
            # Preserve Anima's native warm/cool highlights: only apply ultra-gentle exposure tug
            # when the background is significantly darker (e.g. night/dim indoor scene).
            if c_p50 > b_p50 + 0.22:
                target_mid = c_p50 * 0.76 + (b_p50 + 0.14) * 0.24
                gamma = float(np.clip(np.log(max(0.05, target_mid)) / np.log(max(0.05, c_p50)), 1.0, 1.24))
                gamma_rgb = np.power(np.clip(out_rgb, 1e-4, 1.0), gamma)
                out_rgb = out_rgb * (1.0 - strength * 0.45) + gamma_rgb * (strength * 0.45)
        elif c_p50 > b_p50 + 0.08:
            target_mid = c_p50 * 0.48 + (b_p50 + 0.10) * 0.52
            gamma = float(np.clip(np.log(max(0.05, target_mid)) / np.log(max(0.05, c_p50)), 1.0, 1.55))
            gamma_rgb = np.power(np.clip(out_rgb, 1e-4, 1.0), gamma)
            out_rgb = out_rgb * (1.0 - strength * 0.78) + gamma_rgb * (strength * 0.78)

        # Lift ONLY dead-black pixels below real photo shadow floor (never washes out pastel midtones!)
        floor_scale = 0.68 if preserve_native else 0.80
        floor = np.clip(lighting["shadow_rgb"] * floor_scale, 0.015, 0.085)[None, None, :]
        out_rgb = np.maximum(out_rgb, floor * strength + out_rgb * (1.0 - strength))

    # 3. Optional IC-Light (SD1.5 fbc) Ambient Environment Base — runs BEFORE directional key/rim
    # so both combine cleanly without double-darkening!
    chroma_allow = float(np.clip(1.0 - fusion.chroma_protect, 0.05, 0.75))
    relit_crop_path = project_dir / "assets" / "ai_relit_crop.jpg"
    relit_meta_path = project_dir / "assets" / "ai_relit_meta.json"
    active_ai_w = 0.0
    if (
        not preserve_native
        and resolve_effective_backend(load_config().inference_backend) != "onnx"
        and strength > 1e-4
        and fusion.ai_relight_enabled
        and fusion.ai_relight_strength > 1e-4
        and relit_crop_path.exists()
        and relit_meta_path.exists()
    ):
        try:
            meta = json.loads(relit_meta_path.read_text(encoding="utf-8"))
            rx0 = max(0, int(round(meta["rx0"] * out_w)))
            ry0 = max(0, int(round(meta["ry0"] * out_h)))
            rx1 = min(out_w, int(round(meta["rx1"] * out_w)))
            ry1 = min(out_h, int(round(meta["ry1"] * out_h)))
            if rx1 > rx0 + 8 and ry1 > ry0 + 8:
                relit_crop = np.array(
                    Image.open(relit_crop_path).convert("RGB").resize((rx1 - rx0, ry1 - ry0), Image.Resampling.BICUBIC),
                    dtype=np.float32,
                ) / 255.0
                relit_full = bg_rgb.copy()
                relit_full[ry0:ry1, rx0:rx1] = relit_crop

                m_f = (char_a > 0.25).astype(np.float32)
                sigma_lf = max(8.0, out_h * 0.024)
                L_orig = masked_lowpass(char_rgb, m_f, sigma_lf)
                L_relit = masked_lowpass(relit_full, m_f, sigma_lf)

                y_orig = 0.2126 * L_orig[..., 0] + 0.7152 * L_orig[..., 1] + 0.0722 * L_orig[..., 2]
                y_relit = 0.2126 * L_relit[..., 0] + 0.7152 * L_relit[..., 1] + 0.0722 * L_relit[..., 2]

                luma_ratio = np.clip((y_relit + 0.14) / (y_orig + 0.14), 0.66, 1.28)[..., None]
                rgb_ratio = np.clip((L_relit + 0.14) / (L_orig + 0.14), 0.62, 1.32)
                # Strict albedo protection: chroma tint capped strongly on bright hair/skin!
                shadow_weight = np.clip(1.15 - y_relit * 1.1, 0.25, 1.0)[..., None]
                eff_chroma = float(np.clip(chroma_allow * 0.95, 0.04, 0.45)) * shadow_weight
                ai_ratio = luma_ratio * (1.0 - eff_chroma) + rgb_ratio * eff_chroma

                active_ai_w = float(np.clip(strength * fusion.ai_relight_strength, 0.0, 1.0))
                out_rgb = np.clip(out_rgb * ((1.0 - active_ai_w) + active_ai_w * ai_ratio), 0.0, 1.0)
        except Exception:
            active_ai_w = 0.0

    # 4. Directional Sunlight, DSINE Normals, 2D Depth Self-Shadow & Backlit Rim Engine
    if not preserve_native and strength > 1e-4 and fusion.light_strength > 1e-4:
        char_depth = (
            pre_char_depth
            if pre_char_depth is not None
            else ensure_char_depth(
                project_dir, char_pil, state.cutout_version, auto_unload=auto_unload_depth
            )
        )
        if state.transform.flip_x:
            char_depth = char_depth[:, ::-1]
        depth_canvas = _warp_gray_to_canvas(char_depth, state, out_w, out_h)

        char_normal: Optional[np.ndarray] = None
        if fusion.use_dsine_normal:
            char_normal = (
                pre_char_normal
                if pre_char_normal is not None
                else ensure_char_normal(
                    project_dir, char_pil, state.cutout_version, auto_unload=auto_unload_depth
                )
            )
        if char_normal is not None:
            if state.transform.flip_x:
                char_normal = char_normal[:, ::-1, :].copy()
                char_normal[..., 0] = -char_normal[..., 0]
            N_raw = _warp_normal_to_canvas(char_normal, state, out_w, out_h)
            N = _enhance_dsine_with_silhouette_normals(N_raw, char_a, xy_gain=1.65)
        else:
            N = depth_to_smooth_normals(depth_canvas, char_a, strength=2.8)

        line_protect = _extract_lineart_protect_mask(out_rgb, char_a)[..., None]

        L = lighting["light_dir"]
        L2d = lighting["light_dir_2d"]
        lz = float(lighting["light_z"])
        backlit = float(np.clip(-lz / 0.85, 0.0, 1.0))
        hardness = float(np.clip(fusion.light_hardness, 0.0, 1.0))
        warmth = float(np.clip(fusion.light_warmth, -1.0, 1.0))
        self_shadow_w = float(np.clip(getattr(fusion, "self_shadow", 0.42), 0.0, 1.0))

        ndotl = np.clip(N[..., 0] * L[0] + N[..., 1] * L[1] + N[..., 2] * L[2], -1.0, 1.0)
        soft_key = np.clip((ndotl + 0.30) / 1.30, 0.0, 1.0) ** 0.85
        # Anime Toon Ramp Sigmoid for crisp cel terminator when hardness rises (DSINE-optimized)
        toon_slope = 5.5 + 4.5 * hardness
        hard_key = (1.0 / (1.0 + np.exp(-toon_slope * (ndotl - 0.04)))).astype(np.float32)
        key_factor = soft_key * (1.0 - hardness) + hard_key * hardness

        # 2D Screen-Space Depth Self-Shadowing (Raymarch along 2D light vector)
        if self_shadow_w > 1e-3:
            shadow_vis = compute_screen_space_shadow(
                depth_canvas,
                char_a,
                light_dir_xy=(float(L2d[0]), float(L2d[1])),
                light_z_slope=0.011,
                steps=20,
            )
            eff_vis = (1.0 - self_shadow_w) + self_shadow_w * shadow_vis
            key_factor = key_factor * eff_vis

        shadow_side = 1.0 - key_factor

        # Albedo-safe sun color + user warmth override (warm golden sun <-> cool moonlight)
        sun_raw = lighting["key_tint"].copy()
        if warmth > 1e-3:
            golden = np.array([1.0, 0.86, 0.62], dtype=np.float32)
            sun_raw = sun_raw * (1.0 - warmth * 0.65) + golden * (warmth * 0.65)
        elif warmth < -1e-3:
            cool = np.array([0.74, 0.89, 1.0], dtype=np.float32)
            sun_raw = sun_raw * (1.0 + warmth * 0.65) + cool * (-warmth * 0.65)
        sun_raw = sun_raw / max(0.3, float(sun_raw.max()))
        sun_luma = float(0.2126 * sun_raw[0] + 0.7152 * sun_raw[1] + 0.0722 * sun_raw[2])
        sun_color = (sun_luma + (sun_raw - sun_luma) * (0.42 + 0.58 * chroma_allow)) * (
            1.14 + 0.14 * hardness
        )

        sky_norm = lighting["sky_rgb"] / max(0.3, float(lighting["sky_rgb"].max()))
        sky_luma = float(0.2126 * sky_norm[0] + 0.7152 * sky_norm[1] + 0.0722 * sky_norm[2])
        shd_tint = sky_luma + (sky_norm - sky_luma) * (0.22 + 0.58 * chroma_allow)
        # Anti-double-darkening: when IC-Light ambient base is active, ease shadow-side darkening!
        # Stronger front-side darkening in true backlit scenes so character matches backlit environment.
        base_shd_depth = 0.72 - 0.28 * backlit - 0.08 * hardness
        shd_depth = base_shd_depth + (1.0 - base_shd_depth) * (0.52 * active_ai_w)
        shd_color = (0.42 + 0.58 * shd_tint) * shd_depth

        # Subtle ground bounce radiosity on downward-facing surfaces
        bounce_w = np.clip(N[..., 1], 0.0, 1.0) * shadow_side * 0.10
        gnd_norm = lighting["ground_rgb"] / max(0.25, float(lighting["ground_rgb"].max()))
        shading = (
            key_factor[..., None] * sun_color[None, None, :]
            + shadow_side[..., None] * shd_color[None, None, :]
            + bounce_w[..., None] * gnd_norm[None, None, :]
        )
        s_w = float(np.clip(strength * fusion.light_strength * (0.84 + 0.10 * backlit), 0.0, 0.96))
        lit_rgb = np.clip(out_rgb * ((1.0 - s_w) + s_w * shading), 0.0, 1.0)

        # In strong backlight, gently tame bright front-facing highlights on skin/clothes
        if backlit > 0.08:
            front_facing = np.clip(N[..., 2], 0.0, 1.0)
            tame = 1.0 - (0.16 * backlit * strength * fusion.light_strength) * (front_facing ** 1.4)
            lit_rgb = np.clip(lit_rgb * tame[..., None], 0.0, 1.0)

        # Crisp direct-sun specular lift on the brightest lit plane (line-art protected)
        direct_hit = np.clip((key_factor - 0.55) / 0.45, 0.0, 1.0) ** (1.4 - 0.4 * hardness)
        direct_add = (
            direct_hit[..., None]
            * sun_raw[None, None, :]
            * line_protect
            * (0.18 * (1.0 - 0.65 * backlit) * strength * fusion.light_strength)
        )
        lit_rgb = 1.0 - (1.0 - lit_rgb) * (1.0 - np.clip(direct_add, 0.0, 0.42))

        # Distance-aware sun proximity field (pixels closer to the light handle get stronger rim & glare)
        yy_n = (np.arange(out_h, dtype=np.float32) / max(1.0, float(out_h)))[:, None]
        xx_n = (np.arange(out_w, dtype=np.float32) / max(1.0, float(out_w)))[None, :]
        aspect = float(out_w) / max(1.0, float(out_h))
        dist_sun = np.sqrt(((xx_n - fusion.light_x) * aspect) ** 2 + (yy_n - fusion.light_y) ** 2)
        sun_prox = np.exp(-((dist_sun / 0.58) ** 2)).astype(np.float32)

        # Dynamic Directional & Backlit Rim Light (tracks 2D light handle + boosts strongly near sun when backlit!)
        fresnel_pow = 2.15 - 0.65 * hardness - 0.25 * backlit
        fresnel = np.clip(1.0 - np.clip(N[..., 2], 0.0, 1.0), 0.0, 1.0) ** max(1.1, fresnel_pow)
        dir_2d = N[..., 0] * L2d[0] + N[..., 1] * L2d[1]
        rim_side = np.clip((dir_2d + 0.30) / 1.30, 0.0, 1.0)
        prox_boost = 0.55 + 0.85 * sun_prox
        rim_mask = fresnel * (rim_side * (1.0 - 0.32 * backlit) + 0.32 * backlit) * (
            1.0 * (1.0 - backlit) + prox_boost * backlit
        )
        rim_gain = (0.30 + 0.82 * backlit + 0.18 * hardness) * strength * fusion.light_strength
        rim_tint = sun_raw * 0.72 + np.array([1.0, 0.94, 0.82], dtype=np.float32) * 0.28
        rim_add = rim_mask[..., None] * rim_tint[None, None, :] * line_protect * rim_gain
        out_rgb = 1.0 - (1.0 - lit_rgb) * (1.0 - np.clip(rim_add, 0.0, 0.84))

        # Backlit Lens Veiling Glare (soft radial sun haze washing gently over hair & shoulders near sun)
        if backlit > 0.10:
            glare_falloff = np.exp(-((dist_sun / 0.46) ** 2)).astype(np.float32)
            glare_w = glare_falloff * (0.28 * backlit * strength * fusion.light_strength)
            glare_color = (sun_raw * 0.65 + np.array([1.0, 0.95, 0.86], dtype=np.float32) * 0.35)[
                None, None, :
            ]
            # Screen blend softly lifts blacks & blends character into sun glare without hard clipping
            glare_layer = np.clip(glare_color * glare_w[..., None], 0.0, 0.38)
            out_rgb = 1.0 - (1.0 - out_rgb) * (1.0 - glare_layer)

    # 5. Dual-Scale Silhouette Lens Light Wrap (tight crisp edge + wide backlit sun bleed!)
    if strength > 1e-4 and fusion.light_wrap > 1e-4:
        backlit_w = float(np.clip(-float(lighting["light_z"]) / 0.85, 0.0, 1.0)) if not preserve_native else 0.0
        bright_gate = np.clip((bg_luma - 0.25) / 0.62, 0.0, 1.0) ** 1.35
        bg_emit = bg_rgb * bright_gate[..., None]
        inv_a = 1.0 - char_a
        scale = out_h / 2000.0
        s1 = max(1.0, 3.0 * scale)
        bg_b1 = cv2.GaussianBlur(bg_emit, (0, 0), sigmaX=s1, sigmaY=s1)
        h1 = cv2.GaussianBlur(inv_a, (0, 0), sigmaX=s1, sigmaY=s1)
        bg_b1_luma = (0.2126 * bg_b1[..., 0] + 0.7152 * bg_b1[..., 1] + 0.0722 * bg_b1[..., 2])[..., None]
        bg_b1_soft = bg_b1_luma * (0.45 + 0.35 * fusion.chroma_protect) + bg_b1 * (0.55 - 0.35 * fusion.chroma_protect)
        wrap_tight = bg_b1_soft * h1[..., None] * (strength * fusion.light_wrap * (0.70 + 0.25 * backlit_w))

        # Wide soft halo wrap for bright skies/sun behind hair & shoulders
        s2 = max(3.5, (11.0 + 7.0 * backlit_w) * scale)
        hi_gate = np.clip((bg_luma - 0.65) / 0.35, 0.0, 1.0) ** 1.5
        bg_hi = bg_rgb * hi_gate[..., None]
        bg_b2 = cv2.GaussianBlur(bg_hi, (0, 0), sigmaX=s2, sigmaY=s2)
        h2 = cv2.GaussianBlur(inv_a, (0, 0), sigmaX=s2, sigmaY=s2)
        wrap_wide = bg_b2 * h2[..., None] * (strength * fusion.light_wrap * (0.22 + 0.42 * backlit_w))

        wrap = np.clip(wrap_tight + wrap_wide, 0.0, 0.68)
        out_rgb = 1.0 - (1.0 - out_rgb) * (1.0 - wrap)

    # 5a. Edge Ambient Spill (subtle diffuse color bleed on silhouette edge for dark/colored scenes
    # where bright-only Light Wrap doesn't trigger, preventing a "glowing sticker" cutout edge)
    scale = out_h / 2000.0
    if strength > 1e-4:
        s_spill = max(1.2, 2.2 * scale)
        inv_a_spill = cv2.GaussianBlur(1.0 - char_a, (0, 0), sigmaX=s_spill, sigmaY=s_spill)
        # Inner silhouette ring right inside the outer 1~3px boundary
        inner_edge = np.clip(inv_a_spill * 2.2, 0.0, 1.0) * (char_a > 0.05).astype(np.float32)
        bg_local = cv2.GaussianBlur(bg_rgb, (0, 0), sigmaX=max(2.0, 4.5 * scale), sigmaY=max(2.0, 4.5 * scale))
        # Desaturate local spill slightly according to chroma_protect so vibrant signs don't dye skin
        bg_loc_luma = (
            0.2126 * bg_local[..., 0] + 0.7152 * bg_local[..., 1] + 0.0722 * bg_local[..., 2]
        )[..., None]
        sat_keep = float(np.clip(0.85 - 0.55 * fusion.chroma_protect, 0.25, 0.85))
        bg_spill = bg_loc_luma * (1.0 - sat_keep) + bg_local * sat_keep
        spill_w = np.clip(inner_edge * strength * 0.16, 0.0, 0.22)[..., None]
        out_rgb = out_rgb * (1.0 - spill_w) + bg_spill * spill_w

    # 5b. Glass / Window Reflection Overlay (simulates viewing character through glass pane)
    if fusion.glass_reflection > 1e-4:
        g_str = float(fusion.glass_reflection)
        # Extract true specular highlights (higher threshold prevents bright walls/sky from washing out skin)
        refl_gate = np.clip((bg_luma - 0.34) / 0.56, 0.0, 1.0) ** 1.65
        refl_spec = bg_rgb * refl_gate[..., None]
        # Slight glass-surface defocus so reflection feels optically separated from character plane
        s_glass = max(1.2, (out_h / 2000.0) * 2.2)
        refl_soft = cv2.GaussianBlur(refl_spec, (0, 0), sigmaX=s_glass, sigmaY=s_glass)
        # Gentle transmittance contrast softening + specular Screen overlay
        out_rgb = out_rgb * (1.0 - 0.08 * g_str) + bg_rgb * (0.06 * g_str)
        screen_layer = np.clip(refl_soft * (g_str * 0.82), 0.0, 0.78)
        out_rgb = 1.0 - (1.0 - np.clip(out_rgb, 0.0, 1.0)) * (1.0 - screen_layer)

    # 6. Camera Optics Match (Edge-Only Optical Softness + Subtle Edge CA + optional DOF blur + fine grain)
    out_a = char_a
    if strength > 1e-4 and fusion.dof_blur <= 1e-4:
        # 6a. Edge-Only Optical Anti-Aliasing & Softness:
        # Soften only the 1~3px outer contour band so eyes/face/lineart stay 100% razor sharp
        # while the silhouette sits naturally into the real camera lens plane.
        k_e = max(3, int(round(3.0 * scale)) | 1)
        k_edge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_e, k_e))
        a_dil = cv2.dilate(out_a, k_edge, iterations=1)
        a_ero = cv2.erode(out_a, k_edge, iterations=1)
        edge_band = np.clip((a_dil - a_ero) * 1.35, 0.0, 1.0)

        sigma_edge = max(0.35, 0.72 * scale) * min(1.0, strength)
        premult = np.dstack([out_rgb * out_a[..., None], out_a])
        blurred = cv2.GaussianBlur(premult, (0, 0), sigmaX=sigma_edge, sigmaY=sigma_edge)
        # Blend premultiplied edge band cleanly before unpremultiplying
        ew = (edge_band * min(0.82, 0.78 * strength))[..., None]
        merged_pm = premult * (1.0 - ew) + blurred * ew
        out_a = np.clip(merged_pm[..., 3], 0.0, 1.0)
        out_rgb = np.where(
            out_a[..., None] > 1e-4,
            merged_pm[..., :3] / np.maximum(out_a[..., None], 1e-4),
            0.0,
        )

        # 6b. Subtle Edge Lateral Chromatic Aberration (0.45~0.85px R/B micro-shift on contour only)
        ca_px = max(0.35, 0.65 * scale) * min(1.0, strength)
        if ca_px >= 0.30 and np.any(edge_band > 0.05):
            m_r = np.array([[1.0, 0.0, ca_px], [0.0, 1.0, 0.0]], dtype=np.float32)
            m_b = np.array([[1.0, 0.0, -ca_px], [0.0, 1.0, 0.0]], dtype=np.float32)
            r_shift = cv2.warpAffine(
                out_rgb[..., 0], m_r, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
            b_shift = cv2.warpAffine(
                out_rgb[..., 2], m_b, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
            ca_w = np.clip(edge_band * 0.24 * strength, 0.0, 0.26)
            out_rgb = out_rgb.copy()
            out_rgb[..., 0] = out_rgb[..., 0] * (1.0 - ca_w) + r_shift * ca_w
            out_rgb[..., 2] = out_rgb[..., 2] * (1.0 - ca_w) + b_shift * ca_w
    elif fusion.dof_blur > 1e-4:
        sigma_dof = float(fusion.dof_blur) * 4.5 * scale
        if sigma_dof > 0.12:
            premult = np.dstack([out_rgb * out_a[..., None], out_a])
            blurred = cv2.GaussianBlur(premult, (0, 0), sigmaX=sigma_dof, sigmaY=sigma_dof)
            out_a = np.clip(blurred[..., 3], 0.0, 1.0)
            out_rgb = np.where(
                out_a[..., None] > 1e-4,
                blurred[..., :3] / np.maximum(out_a[..., None], 1e-4),
                0.0,
            )
    if strength > 1e-4 and fusion.noise_match > 1e-4:
        est_sigma = estimate_sensor_noise_sigma(bg_rgb)
        # Keep grain ultra-fine & restrained: at 0.35 -> ~0.35x of measured sigma, max ~0.018
        eff_sigma = min(0.018, est_sigma * float(fusion.noise_match) * strength * 0.95)
        out_rgb = generate_fine_sensor_grain(out_rgb, eff_sigma, seed=42, alpha_mask=out_a)

    # 7. Automatic Depth Occlusion (Depth Anything V2 slider: foreground objects occlude character)
    if fusion.depth_occlude_enabled:
        bg_depth = ensure_bg_depth(project_dir, bg_pil, auto_unload=auto_unload_depth)
        if bg_depth.shape[:2] != (out_h, out_w):
            bg_depth = cv2.resize(bg_depth, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
        # bg_depth: 1 = closest to camera, 0 = infinity.
        # Foreground occludes character where bg_depth > char_depth_z (with smooth transition band)
        band = 0.045
        visible = np.clip((fusion.char_depth_z - bg_depth + band) / (2.0 * band), 0.0, 1.0).astype(
            np.float32
        )
        # Light edge-preserving smoothing
        visible = cv2.GaussianBlur(visible, (3, 3), 0.6)
        out_a = out_a * visible

    return bg_out, np.clip(out_rgb, 0.0, 1.0), np.clip(out_a, 0.0, 1.0)
