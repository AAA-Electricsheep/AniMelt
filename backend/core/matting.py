from __future__ import annotations

import gc
import threading
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from backend.config import MODELS_CACHE_DIR, load_config
from backend.core.model_manager import resolve_effective_backend, select_onnx_providers


class MattingEngine:
    """Lazy-loaded BiRefNet engine supporting both ONNX FP16 (DirectML/CUDA) and PyTorch CUDA."""

    ONNX_REPO = "onnx-community/BiRefNet-ONNX"
    ONNX_FILE = "onnx/model_fp16.onnx"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._model = None
        self._onnx_session = None
        self._model_id: Optional[str] = None
        self._backend: Optional[str] = None
        self._device: Optional[str] = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None or self._onnx_session is not None

    @property
    def loaded_model_id(self) -> Optional[str]:
        return self._model_id

    @property
    def active_backend(self) -> Optional[str]:
        return self._backend

    def _ensure_loaded_pytorch(self, model_id: str) -> None:
        import torch
        from transformers import AutoModelForImageSegmentation

        if self._model is not None and self._model_id == model_id and self._backend == "pytorch":
            return

        if self.is_loaded:
            self._unload_unlocked()

        device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.set_float32_matmul_precision("high")
        model = AutoModelForImageSegmentation.from_pretrained(
            model_id,
            trust_remote_code=True,
            cache_dir=str(MODELS_CACHE_DIR),
        )
        model.to(device)
        model.eval()
        if device == "cuda":
            model.half()

        self._model = model
        self._model_id = model_id
        self._backend = "pytorch"
        self._device = device

    def _ensure_loaded_onnx(self) -> None:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download

        if self._onnx_session is not None and self._backend == "onnx":
            return

        if self.is_loaded:
            self._unload_unlocked()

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
        self._model_id = f"{self.ONNX_REPO}/{self.ONNX_FILE}"
        self._backend = "onnx"
        self._device = self._onnx_session.get_providers()[0]

    def _unload_unlocked(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
        if self._onnx_session is not None:
            del self._onnx_session
            self._onnx_session = None
        self._model_id = None
        self._backend = None
        self._device = None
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

    def predict_alpha(
        self,
        rgb_image: Image.Image,
        model_id: str = "ZhengPeng7/BiRefNet_HR-matting",
        resolution: int = 1536,
        auto_unload: bool = False,
        backend: Optional[str] = None,
    ) -> np.ndarray:
        """Predict soft alpha matte in [0, 255] uint8 matching rgb_image size."""
        pref = backend or load_config().inference_backend
        eff_backend = resolve_effective_backend(pref)

        # ONNX BiRefNet uses standard 1024x1024 spatial input; PyTorch BiRefNet_HR supports up to 2048px
        target_res = 1024 if eff_backend == "onnx" else resolution
        res = max(512, min(2048, (int(target_res) // 32) * 32))
        orig_w, orig_h = rgb_image.size
        rgb_np = np.array(rgb_image.convert("RGB"), dtype=np.uint8)

        scale = float(res) / float(max(orig_w, orig_h))
        new_w = max(1, min(res, int(round(orig_w * scale))))
        new_h = max(1, min(res, int(round(orig_h * scale))))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        resized_np = cv2.resize(rgb_np, (new_w, new_h), interpolation=interp)

        pad_left = (res - new_w) // 2
        pad_right = res - new_w - pad_left
        pad_top = (res - new_h) // 2
        pad_bottom = res - new_h - pad_top
        padded_np = cv2.copyMakeBorder(
            resized_np,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            borderType=cv2.BORDER_REPLICATE,
        )

        if eff_backend == "onnx":
            # ImageNet normalize in pure NumPy (zero PyTorch/torchvision dependency)
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            inp_np = ((padded_np.astype(np.float32) / 255.0) - mean) / std
            inp_nchw = np.transpose(inp_np, (2, 0, 1))[None, ...]

            with self._lock:
                self._ensure_loaded_onnx()
                assert self._onnx_session is not None
                in_meta = self._onnx_session.get_inputs()[0]
                in_dtype = np.float16 if "float16" in str(in_meta.type) else np.float32
                outputs = self._onnx_session.run(
                    None, {in_meta.name: inp_nchw.astype(in_dtype)}
                )
                raw = outputs[-1].astype(np.float32).squeeze()
                # Apply sigmoid if output is logits outside [0, 1]
                if float(raw.min()) < -0.05 or float(raw.max()) > 1.05:
                    pred = 1.0 / (1.0 + np.exp(-np.clip(raw, -20.0, 20.0)))
                else:
                    pred = np.clip(raw, 0.0, 1.0)
                if auto_unload:
                    self._unload_unlocked()
        else:
            import torch
            from torchvision import transforms

            padded_pil = Image.fromarray(padded_np, mode="RGB")
            transform = transforms.Compose(
                [
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225],
                    ),
                ]
            )

            with self._lock:
                self._ensure_loaded_pytorch(model_id)
                assert self._model is not None
                assert self._device is not None

                inp = transform(padded_pil).unsqueeze(0).to(self._device)
                if self._device == "cuda":
                    inp = inp.half()

                with torch.no_grad():
                    preds = self._model(inp)[-1].sigmoid().float().cpu()

                pred = preds[0].squeeze().numpy()
                if auto_unload:
                    self._unload_unlocked()

        # Crop back to the unpadded valid content region before resizing to original size
        pred_valid = pred[pad_top : pad_top + new_h, pad_left : pad_left + new_w]
        alpha_f32 = cv2.resize(
            pred_valid.astype(np.float32), (orig_w, orig_h), interpolation=cv2.INTER_LINEAR
        )
        # Snap soft alpha boundary onto true RGB lineart / hair edges via Fast Guided Filter
        alpha_refined = refine_alpha_guided(rgb_np, alpha_f32, radius=6, eps=2e-4)
        return np.clip(alpha_refined * 255.0, 0, 255).astype(np.uint8)


matting_engine = MattingEngine()


def has_meaningful_alpha(img: Image.Image) -> bool:
    """Check if an uploaded PNG already has transparent background pixels."""
    if img.mode != "RGBA":
        return False
    alpha = np.array(img.getchannel("A"), dtype=np.uint8)
    transparent_ratio = float(np.mean(alpha < 250))
    opaque_ratio = float(np.mean(alpha > 20))
    return transparent_ratio > 0.02 and opaque_ratio > 0.02


def is_bw_manga_white_bg(rgb_img: Image.Image) -> bool:
    """Detect white-background B&W manga/lineart where BiRefNet tends to punch holes in white hair/clothes."""
    small = np.array(rgb_img.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    chroma = float(np.mean(small.max(axis=2) - small.min(axis=2)))
    if chroma > 0.045:
        return False
    # Check top, left, right border brightness
    top = small[:6, :, :].mean(axis=2)
    left = small[:, :6, :].mean(axis=2)
    right = small[:, -6:, :].mean(axis=2)
    border_white = float(
        (np.mean(top > 0.90) + np.mean(left > 0.90) + np.mean(right > 0.90)) / 3.0
    )
    return border_white > 0.45


def predict_manga_solid_alpha(rgb_img: Image.Image) -> np.ndarray:
    """Solid silhouette alpha for white-background B&W manga/lineart (keeps white hair & shirt opaque)."""
    rgb = np.array(rgb_img.convert("RGB"), dtype=np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape

    # Trim 2px scanner border artifacts on outer edges before flood-filling
    work = gray.copy()
    if h > 16 and w > 16:
        work[:2, :] = 255
        work[:, :2] = 255
        work[:, -2:] = 255

    ink = (work < 238).astype(np.uint8) * 255
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    sealed_ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, k_close, iterations=1)

    bg_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    fillable = (sealed_ink == 0).astype(np.uint8) * 255
    seeds = []
    for x in range(0, w, 4):
        if fillable[0, x] > 0:
            seeds.append((x, 0))
    for y in range(0, max(1, h - 10), 4):
        if fillable[y, 0] > 0:
            seeds.append((0, y))
        if fillable[y, w - 1] > 0:
            seeds.append((w - 1, y))
    for sx, sy in seeds:
        if bg_mask[sy + 1, sx + 1] == 0:
            cv2.floodFill(
                fillable,
                bg_mask,
                (sx, sy),
                128,
                flags=4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY,
            )

    ext_bg = (bg_mask[1:-1, 1:-1] > 0).astype(np.uint8)
    fg = (1 - ext_bg).astype(np.float32)
    fg = np.maximum(fg, (work < 220).astype(np.float32))
    fg_u8 = (np.clip(fg, 0, 1) * 255).astype(np.uint8)

    # Keep main connected component so stray border specks vanish
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        (fg_u8 > 127).astype(np.uint8), connectivity=8
    )
    if num_labels > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        fg_u8 = np.where(labels == largest, 255, 0).astype(np.uint8)

    alpha = cv2.GaussianBlur(fg_u8.astype(np.float32), (3, 3), 0.55)
    return np.clip(alpha, 0, 255).astype(np.uint8)


def refine_alpha_guided(
    rgb_u8: np.ndarray,
    alpha_f32: np.ndarray,
    radius: int = 6,
    eps: float = 2e-4,
) -> np.ndarray:
    """Fast Color Guided Filter (He & Sun 2015) restricted to the boundary transition band.

    Snaps upsampled neural alpha edges onto true high-res anime lineart and fine hair wisps
    without introducing semi-transparent holes inside solid character interiors.
    """
    h, w = alpha_f32.shape[:2]
    alpha = np.clip(alpha_f32.astype(np.float32), 0.0, 1.0)
    rgb = rgb_u8.astype(np.float32) / 255.0

    # Restrict refinement strictly to the edge transition band (+3px safety margin)
    edge_core = ((alpha > 0.015) & (alpha < 0.985)).astype(np.uint8)
    if not np.any(edge_core):
        return alpha
    k_band = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    edge_band = cv2.dilate(edge_core, k_band, iterations=1).astype(np.float32)
    edge_band = cv2.GaussianBlur(edge_band, (5, 5), 1.0)

    # Subsample 2x on large images (>1400px) for fast linear-coefficient estimation
    sub = 2 if max(h, w) > 1400 else 1
    if sub > 1:
        sw, sh = max(32, w // sub), max(32, h // sub)
        I_s = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
        p_s = cv2.resize(alpha, (sw, sh), interpolation=cv2.INTER_AREA)
        r_s = max(2, int(round(radius / sub)))
    else:
        I_s = rgb
        p_s = alpha
        r_s = max(2, int(radius))

    ksize = (2 * r_s + 1, 2 * r_s + 1)
    r_ch, g_ch, b_ch = I_s[..., 0], I_s[..., 1], I_s[..., 2]

    mean_r = cv2.boxFilter(r_ch, cv2.CV_32F, ksize)
    mean_g = cv2.boxFilter(g_ch, cv2.CV_32F, ksize)
    mean_b = cv2.boxFilter(b_ch, cv2.CV_32F, ksize)
    mean_p = cv2.boxFilter(p_s, cv2.CV_32F, ksize)

    cov_rp = cv2.boxFilter(r_ch * p_s, cv2.CV_32F, ksize) - mean_r * mean_p
    cov_gp = cv2.boxFilter(g_ch * p_s, cv2.CV_32F, ksize) - mean_g * mean_p
    cov_bp = cv2.boxFilter(b_ch * p_s, cv2.CV_32F, ksize) - mean_b * mean_p

    var_rr = cv2.boxFilter(r_ch * r_ch, cv2.CV_32F, ksize) - mean_r * mean_r + eps
    var_rg = cv2.boxFilter(r_ch * g_ch, cv2.CV_32F, ksize) - mean_r * mean_g
    var_rb = cv2.boxFilter(r_ch * b_ch, cv2.CV_32F, ksize) - mean_r * mean_b
    var_gg = cv2.boxFilter(g_ch * g_ch, cv2.CV_32F, ksize) - mean_g * mean_g + eps
    var_gb = cv2.boxFilter(g_ch * b_ch, cv2.CV_32F, ksize) - mean_g * mean_b
    var_bb = cv2.boxFilter(b_ch * b_ch, cv2.CV_32F, ksize) - mean_b * mean_b + eps

    # Analytic 3x3 symmetric covariance inverse (cofactors / determinant)
    c_rr = var_gg * var_bb - var_gb * var_gb
    c_rg = var_gb * var_rb - var_rg * var_bb
    c_rb = var_rg * var_gb - var_gg * var_rb
    c_gg = var_rr * var_bb - var_rb * var_rb
    c_gb = var_rg * var_rb - var_rr * var_gb
    c_bb = var_rr * var_gg - var_rg * var_rg

    det = var_rr * c_rr + var_rg * c_rg + var_rb * c_rb
    inv_det = 1.0 / np.maximum(det, 1e-10)

    a_r = (c_rr * cov_rp + c_rg * cov_gp + c_rb * cov_bp) * inv_det
    a_g = (c_rg * cov_rp + c_gg * cov_gp + c_gb * cov_bp) * inv_det
    a_b = (c_rb * cov_rp + c_gb * cov_gp + c_bb * cov_bp) * inv_det
    b_coef = mean_p - (a_r * mean_r + a_g * mean_g + a_b * mean_b)

    mean_ar = cv2.boxFilter(a_r, cv2.CV_32F, ksize)
    mean_ag = cv2.boxFilter(a_g, cv2.CV_32F, ksize)
    mean_ab = cv2.boxFilter(a_b, cv2.CV_32F, ksize)
    mean_b_coef = cv2.boxFilter(b_coef, cv2.CV_32F, ksize)

    if sub > 1:
        mean_ar = cv2.resize(mean_ar, (w, h), interpolation=cv2.INTER_LINEAR)
        mean_ag = cv2.resize(mean_ag, (w, h), interpolation=cv2.INTER_LINEAR)
        mean_ab = cv2.resize(mean_ab, (w, h), interpolation=cv2.INTER_LINEAR)
        mean_b_coef = cv2.resize(mean_b_coef, (w, h), interpolation=cv2.INTER_LINEAR)

    q = np.clip(
        mean_ar * rgb[..., 0] + mean_ag * rgb[..., 1] + mean_ab * rgb[..., 2] + mean_b_coef,
        0.0,
        1.0,
    )
    # Blend guided result gently on boundary band (0.72 keeps neural semantics while snapping crisp edges)
    blend_w = edge_band * 0.72
    return np.clip(alpha * (1.0 - blend_w) + q * blend_w, 0.0, 1.0)


def _fb_blur_fusion_step(
    image: np.ndarray,
    F: np.ndarray,
    B: np.ndarray,
    alpha: np.ndarray,
    r: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Single scale step of PhotoRoom ICIP 2021 Approximate Fast Foreground Colour Estimation."""
    k = max(3, int(r) | 1)
    ksize = (k, k)
    a3 = alpha[..., None]
    inv_a = 1.0 - alpha
    inv_a3 = inv_a[..., None]

    blurred_alpha = cv2.blur(alpha, ksize)
    blurred_FA = cv2.blur(F * a3, ksize)
    blurred_F = blurred_FA / (blurred_alpha[..., None] + 1e-5)

    blurred_inv_alpha = cv2.blur(inv_a, ksize)
    blurred_B1A = cv2.blur(B * inv_a3, ksize)
    blurred_B = blurred_B1A / (blurred_inv_alpha[..., None] + 1e-5)

    residual = image - a3 * blurred_F - inv_a3 * blurred_B
    F_new = np.clip(blurred_F + a3 * residual, 0.0, 1.0)
    B_new = np.clip(blurred_B + inv_a3 * residual, 0.0, 1.0)
    return F_new, B_new


def decontaminate_foreground(
    rgb_u8: np.ndarray,
    alpha_u8: np.ndarray,
) -> np.ndarray:
    """Multi-scale Blur Fusion foreground color decontamination (ICIP 2021).

    Jointly estimates clean foreground F and background B across coarse-to-fine radii
    to eliminate white/colored halos on semi-transparent hair strands & lineart while
    preserving 100% original pixels inside solid foreground interiors.
    """
    alpha = alpha_u8.astype(np.float32) / 255.0
    rgb = rgb_u8.astype(np.float32) / 255.0

    # Fast exit if there are no meaningful semi-transparent edge pixels
    has_fg = np.any(alpha > 0.5)
    has_edge = np.any((alpha > 0.004) & (alpha < 0.985))
    if not has_fg or not has_edge:
        return rgb_u8

    h, w = alpha.shape[:2]
    scale = float(max(h, w)) / 1500.0
    r_coarse = max(31, min(141, int(round(90 * scale)) | 1))
    r_mid = max(13, min(45, int(round(25 * scale)) | 1))
    r_fine = max(5, min(15, int(round(7 * scale)) | 1))

    # Fast pyramid Blur Fusion: run coarse & mid scales on downsampled grids (O(1/16) & O(1/4) cost)
    # then refine at full resolution for crisp 1px hair wisps.
    if max(h, w) > 800:
        w4, h4 = max(32, w // 4), max(32, h // 4)
        rgb4 = cv2.resize(rgb, (w4, h4), interpolation=cv2.INTER_AREA)
        a4 = cv2.resize(alpha, (w4, h4), interpolation=cv2.INTER_AREA)
        F4, B4 = _fb_blur_fusion_step(rgb4, rgb4, rgb4, a4, r=max(7, (r_coarse // 4) | 1))

        w2, h2 = max(64, w // 2), max(64, h // 2)
        rgb2 = cv2.resize(rgb, (w2, h2), interpolation=cv2.INTER_AREA)
        a2 = cv2.resize(alpha, (w2, h2), interpolation=cv2.INTER_AREA)
        F2 = cv2.resize(F4, (w2, h2), interpolation=cv2.INTER_LINEAR)
        B2 = cv2.resize(B4, (w2, h2), interpolation=cv2.INTER_LINEAR)
        F2, B2 = _fb_blur_fusion_step(rgb2, F2, B2, a2, r=max(5, (r_mid // 2) | 1))

        F = cv2.resize(F2, (w, h), interpolation=cv2.INTER_LINEAR)
        B = cv2.resize(B2, (w, h), interpolation=cv2.INTER_LINEAR)
        F, _ = _fb_blur_fusion_step(rgb, F, B, alpha, r=r_fine)
    else:
        F, B = _fb_blur_fusion_step(rgb, rgb, rgb, alpha, r=r_coarse)
        F, B = _fb_blur_fusion_step(rgb, F, B, alpha, r=r_mid)
        F, _ = _fb_blur_fusion_step(rgb, F, B, alpha, r=r_fine)

    # Blend estimated foreground smoothly into semi-transparent boundary band (alpha < 0.98)
    # Interior opaque pixels (alpha >= 0.98) remain 100% untouched.
    edge_w = np.clip((0.98 - alpha) / 0.45, 0.0, 1.0) * (alpha > 0.004).astype(np.float32)
    # Smoothstep curve for artifact-free transition
    edge_w = edge_w * edge_w * (3.0 - 2.0 * edge_w)
    out_rgb = rgb * (1.0 - edge_w[..., None]) + F * edge_w[..., None]
    return np.clip(out_rgb * 255.0, 0, 255).astype(np.uint8)


def remove_alpha_islands(
    alpha_u8: np.ndarray,
    min_area_ratio: float = 0.005,
    threshold: int = 32,
    keep_margin_px: int = 3,
) -> np.ndarray:
    """Remove small disconnected alpha fragments (e.g. wall-edge lines, stray specks).

    Components smaller than ``min_area_ratio`` of the largest component are dropped.
    Soft edges within ``keep_margin_px`` of kept components are preserved.
    """
    binary = (alpha_u8 > threshold).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num <= 2:
        return alpha_u8
    areas = stats[1:, cv2.CC_STAT_AREA]
    min_area = max(64, int(areas.max() * float(min_area_ratio)))
    keep_ids = np.where(areas >= min_area)[0] + 1
    kept = np.isin(labels, keep_ids).astype(np.uint8)
    if keep_margin_px > 0:
        k = 2 * int(keep_margin_px) + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        kept = cv2.dilate(kept, kernel, iterations=1)
    return (alpha_u8 * kept).astype(np.uint8)


def apply_erode_and_postprocess(
    raw_rgb_u8: np.ndarray,
    raw_alpha_u8: np.ndarray,
    holes_mask_u8: Optional[np.ndarray] = None,
    erode_px: float = 0.0,
    decontaminate: bool = True,
    remove_islands: bool = True,
) -> np.ndarray:
    """Produce final RGBA uint8 from raw RGB + raw Alpha + optional magic-wand holes + erode."""
    alpha = raw_alpha_u8.copy()

    # Apply magic wand holes (holes_mask_u8: 255 = punched hole -> alpha = 0)
    if holes_mask_u8 is not None and holes_mask_u8.shape == alpha.shape:
        hole_inv = (255 - holes_mask_u8).astype(np.float32) / 255.0
        alpha = np.clip(alpha.astype(np.float32) * hole_inv, 0, 255).astype(np.uint8)

    # Hair-preserving sub-pixel erosion (0 ~ 3px):
    # Fine hair strands / ahoge detected via morphological opening residual are protected
    # from being eaten away while solid body/clothing boundaries tighten cleanly.
    if erode_px > 1e-3:
        r_int = int(np.floor(erode_px))
        frac = float(erode_px - r_int)
        eroded = alpha
        if r_int >= 1:
            k = 2 * r_int + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            eroded = cv2.erode(alpha, kernel, iterations=1)
        if frac > 1e-3:
            k_next = 2 * (r_int + 1) + 1
            kernel_next = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_next, k_next))
            eroded_next = cv2.erode(alpha, kernel_next, iterations=1)
            eroded = np.clip(
                eroded.astype(np.float32) * (1.0 - frac)
                + eroded_next.astype(np.float32) * frac,
                0,
                255,
            ).astype(np.uint8)

        # Detect thin hair/wisp structures that morphological opening would erase
        k_fine = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        body = cv2.morphologyEx(alpha, cv2.MORPH_OPEN, k_fine)
        fine_mask = np.clip(
            (alpha.astype(np.float32) - body.astype(np.float32)) / 255.0, 0.0, 1.0
        )
        # Soften fine protection mask slightly & tighten faint fringe via mild gamma
        fine_mask = cv2.GaussianBlur(fine_mask, (3, 3), 0.7)
        alpha_f = alpha.astype(np.float32) / 255.0
        hair_choked = np.power(np.clip(alpha_f, 0.0, 1.0), 1.0 + 0.14 * float(erode_px)) * 255.0
        # Keep eroded alpha on solid contours, preserve gently-choked alpha on fine hair wisps
        protect_w = np.clip(fine_mask * 0.85, 0.0, 0.85)
        alpha = np.clip(
            eroded.astype(np.float32) * (1.0 - protect_w) + hair_choked * protect_w,
            0,
            255,
        ).astype(np.uint8)

    if remove_islands:
        alpha = remove_alpha_islands(alpha)

    rgb = (
        decontaminate_foreground(raw_rgb_u8, alpha)
        if decontaminate
        else raw_rgb_u8.copy()
    )
    return np.dstack([rgb, alpha])


def magic_wand_punch(
    rgb_u8: np.ndarray,
    current_alpha_u8: np.ndarray,
    existing_holes_u8: np.ndarray,
    x_norm: float,
    y_norm: float,
    tolerance: int = 24,
    expand_px: int = 1,
) -> tuple[np.ndarray, int]:
    """Flood-fill enclosed background gap in Lab color space and add to holes mask.

    Returns (updated_holes_u8, newly_removed_pixel_count).
    """
    h, w = rgb_u8.shape[:2]
    seed_x = int(np.clip(round(x_norm * (w - 1)), 0, w - 1))
    seed_y = int(np.clip(round(y_norm * (h - 1)), 0, h - 1))

    # Convert to Lab for perceptual color matching (better on neutral grey/white gaps)
    lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB)
    ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    tol = int(np.clip(tolerance, 1, 120))
    flags = 4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE
    cv2.floodFill(
        lab,
        ff_mask,
        (seed_x, seed_y),
        0,
        loDiff=(tol, tol, tol),
        upDiff=(tol, tol, tol),
        flags=flags,
    )
    region = ff_mask[1:-1, 1:-1]
    # Keep only pixels that were actually part of current opaque cutout
    region = np.where(current_alpha_u8 > 10, region, 0).astype(np.uint8)

    if expand_px > 0 and np.any(region > 0):
        k = 2 * int(expand_px) + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        region = cv2.dilate(region, kernel, iterations=1)
        # Soft 1px feather on hole edge so lineart boundary doesn't look jagged
        region = cv2.GaussianBlur(region, (3, 3), 0.6)

    removed_count = int(np.sum(region > 127))
    updated = np.maximum(existing_holes_u8, region)
    return updated, removed_count


def save_rgba_png(rgba_u8: np.ndarray, path: Path) -> None:
    Image.fromarray(rgba_u8, mode="RGBA").save(path, format="PNG")
