from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from backend.core.auto_fusion import (
    apply_auto_fusion,
    ensure_char_depth,
    ensure_char_normal,
)
from backend.core.geometry_25d import rotate_plan_a_continuous
from backend.core.color_ops import (
    apply_bloom_halation,
    apply_color_grading,
    apply_film_grain,
    apply_film_preset,
    apply_vignette,
)
from backend.models import ExportRequest, ProjectState


def _load_optional_rgba(path: Path, target_w: int, target_h: int) -> Optional[np.ndarray]:
    if not path.exists():
        return None
    img = Image.open(path).convert("RGBA")
    if img.size != (target_w, target_h):
        img = img.resize((target_w, target_h), Image.Resampling.BILINEAR)
    return np.array(img, dtype=np.float32) / 255.0


def _load_optional_mask(path: Path, target_w: int, target_h: int) -> Optional[np.ndarray]:
    if not path.exists():
        return None
    img = Image.open(path).convert("L")
    if img.size != (target_w, target_h):
        img = img.resize((target_w, target_h), Image.Resampling.BILINEAR)
    return np.array(img, dtype=np.float32) / 255.0


def _alpha_over(dst_rgb: np.ndarray, src_rgb: np.ndarray, src_a: np.ndarray) -> np.ndarray:
    a = src_a[..., None]
    return src_rgb * a + dst_rgb * (1.0 - a)


def _hex_to_rgb01(hex_color: str) -> np.ndarray:
    clean = hex_color.lstrip("#")
    if len(clean) == 3:
        clean = "".join(c * 2 for c in clean)
    try:
        v = int(clean, 16)
        return np.array([(v >> 16) & 255, (v >> 8) & 255, v & 255], dtype=np.float32) / 255.0
    except Exception:
        return np.array([1.0, 0.88, 0.7], dtype=np.float32)


def _apply_directional_relight(
    char_rgb: np.ndarray,
    char_a: np.ndarray,
    direction: str,
    strength: float,
    color_hex: str,
) -> np.ndarray:
    """Apply directional soft relighting across the character bounding box (key screen + opposite shadow)."""
    if strength <= 1e-4 or not np.any(char_a > 0.05):
        return char_rgb
    ys, xs = np.where(char_a > 0.05)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    bh, bw = max(1, y1 - y0), max(1, x1 - x0)

    sub_rgb = char_rgb[y0:y1, x0:x1]
    light_rgb = _hex_to_rgb01(color_hex)[None, None, :]

    if direction == "ambient":
        grad = np.full((bh, bw), 0.5, dtype=np.float32)
    elif direction == "left":
        grad = np.linspace(1.0, 0.0, bw, dtype=np.float32)[None, :]
    elif direction == "right":
        grad = np.linspace(0.0, 1.0, bw, dtype=np.float32)[None, :]
    else:  # top
        grad = np.linspace(1.0, 0.0, bh, dtype=np.float32)[:, None]

    # Lit side gets soft screen tint; opposite side gets gentle shadow darkening
    key_w = np.clip((grad - 0.35) / 0.65, 0.0, 1.0) * float(strength) * 0.55
    shd_w = np.clip((0.55 - grad) / 0.55, 0.0, 1.0) * float(strength) * 0.32

    screened = 1.0 - (1.0 - sub_rgb) * (1.0 - light_rgb)
    lit = sub_rgb * (1.0 - key_w[..., None]) + screened * key_w[..., None]
    lit = lit * (1.0 - shd_w[..., None])

    out = char_rgb.copy()
    out[y0:y1, x0:x1] = np.clip(lit, 0.0, 1.0)
    return out


def _apply_dissolve_effect(
    char_rgb: np.ndarray,
    char_a: np.ndarray,
    direction: str,
    start: float,
    blur_px: float,
    ghost_opacity: float,
    out_h: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Atmosphere preset: motion-blurred ghost underlay + smooth directional alpha fade."""
    if not np.any(char_a > 0.05):
        return char_rgb, char_a
    ys, xs = np.where(char_a > 0.05)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    bh, bw = max(1, y1 - y0), max(1, x1 - x0)

    # Compute 0..1 progress along dissolve direction inside character bbox
    if direction == "bottom":
        t = np.linspace(0.0, 1.0, bh, dtype=np.float32)[:, None]
        t = np.broadcast_to(t, (bh, bw))
        k_w, k_h = 1, max(3, int(round(blur_px * (out_h / 2000.0))) | 1)
    elif direction == "top":
        t = np.linspace(1.0, 0.0, bh, dtype=np.float32)[:, None]
        t = np.broadcast_to(t, (bh, bw))
        k_w, k_h = 1, max(3, int(round(blur_px * (out_h / 2000.0))) | 1)
    elif direction == "right":
        t = np.linspace(0.0, 1.0, bw, dtype=np.float32)[None, :]
        t = np.broadcast_to(t, (bh, bw))
        k_w, k_h = max(3, int(round(blur_px * (out_h / 2000.0))) | 1), 1
    else:  # left
        t = np.linspace(1.0, 0.0, bw, dtype=np.float32)[None, :]
        t = np.broadcast_to(t, (bh, bw))
        k_w, k_h = max(3, int(round(blur_px * (out_h / 2000.0))) | 1), 1

    # Visibility ramps from 1 -> 0 starting at `start`
    fade = 1.0 - np.clip((t - float(start)) / max(0.05, 1.0 - float(start)), 0.0, 1.0)
    fade_mask = np.ones_like(char_a)
    fade_mask[y0:y1, x0:x1] = fade

    # Ghost underlay: directional motion blur of the faded portion
    premult = np.dstack([char_rgb * char_a[..., None], char_a])
    kernel = np.ones((k_h, k_w), dtype=np.float32) / float(k_w * k_h)
    ghost = cv2.filter2D(premult, -1, kernel)
    ghost_a = np.clip(ghost[..., 3] * (1.0 - fade_mask * 0.5) * float(ghost_opacity), 0.0, 1.0)
    ghost_rgb = np.where(
        ghost[..., 3:4] > 1e-4,
        ghost[..., :3] / np.maximum(ghost[..., 3:4], 1e-4),
        0.0,
    )

    main_a = char_a * fade_mask
    # Composite main character over ghost underlay
    out_a = main_a + ghost_a * (1.0 - main_a)
    out_rgb = np.where(
        out_a[..., None] > 1e-4,
        (char_rgb * main_a[..., None] + ghost_rgb * ghost_a[..., None] * (1.0 - main_a[..., None]))
        / np.maximum(out_a[..., None], 1e-4),
        0.0,
    )
    return np.clip(out_rgb, 0.0, 1.0), np.clip(out_a, 0.0, 1.0)


def compose_layers(
    project_dir: Path,
    state: ProjectState,
    bg_img: Image.Image,
    auto_unload_depth: bool = False,
) -> dict:
    """Core compositing pipeline returning both final composite and individual PS-ready layers."""
    out_w, out_h = bg_img.size
    orig_bg_rgb = np.array(bg_img, dtype=np.float32) / 255.0
    canvas_rgb = orig_bg_rgb.copy()
    masks_dir = project_dir / "masks"

    char_raw_rgba: Optional[np.ndarray] = None
    char_fused_rgba: Optional[np.ndarray] = None
    shadow_rgba: Optional[np.ndarray] = None

    # 1. Manual contact shadow layer (below character, if any)
    contact_rgba = _load_optional_rgba(masks_dir / "contact_shadow.png", out_w, out_h)
    if contact_rgba is not None:
        c_rgb = contact_rgba[..., :3]
        c_a = contact_rgba[..., 3]
        mult = canvas_rgb * c_rgb
        canvas_rgb = _alpha_over(canvas_rgb, mult, c_a)

    # 2. Character group (transformed into background space)
    cutout_path = project_dir / "assets" / "char_cutout.png"
    if state.has_cutout and cutout_path.exists():
        raw_char_img = Image.open(cutout_path).convert("RGBA")
        pre_char_depth: Optional[np.ndarray] = None
        pre_char_normal: Optional[np.ndarray] = None

        # 2.0 Optional Plan A 2.5D Micro-Rotation (before flip/resize/composite, zero flying pixels)
        yaw_deg = float(getattr(state.transform, "yaw", 0.0))
        pitch_deg = float(getattr(state.transform, "pitch", 0.0))
        if abs(yaw_deg) >= 0.05 or abs(pitch_deg) >= 0.05:
            eff_yaw = -yaw_deg if state.transform.flip_x else yaw_deg
            char_depth = ensure_char_depth(
                project_dir, raw_char_img, state.cutout_version, auto_unload=auto_unload_depth
            )
            char_normal = (
                ensure_char_normal(
                    project_dir, raw_char_img, state.cutout_version, auto_unload=auto_unload_depth
                )
                if state.fusion.use_dsine_normal
                else None
            )
            raw_rgba_u8 = np.array(raw_char_img, dtype=np.uint8)
            rot_rgba_u8, pre_char_depth, pre_char_normal = rotate_plan_a_continuous(
                raw_rgba_u8,
                char_depth,
                char_normal,
                yaw_deg=eff_yaw,
                pitch_deg=pitch_deg,
            )
            raw_char_img = Image.fromarray(rot_rgba_u8, mode="RGBA")

        char_img = (
            raw_char_img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if state.transform.flip_x
            else raw_char_img
        )

        cw, ch = char_img.size
        target_char_h = max(1, int(round(state.transform.scale * out_h)))
        target_char_w = max(1, int(round(target_char_h * (cw / max(1.0, float(ch))))))

        # Premultiply BEFORE resizing to prevent Lanczos negative-lobe ringing / dark halos
        # on transparent boundaries. Use INTER_AREA for downscaling, INTER_CUBIC for upscaling.
        raw_arr = np.array(char_img, dtype=np.float32) / 255.0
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
        char_a = np.clip(warped[..., 3], 0.0, 1.0)
        char_rgb = np.where(
            char_a[..., None] > 1e-4,
            warped[..., :3] / np.maximum(char_a[..., None], 1e-4),
            0.0,
        )
        char_rgb = np.clip(char_rgb, 0.0, 1.0)
        char_raw_rgba = np.dstack([char_rgb, char_a])

        # 2a. Route 1 + Route 2 Unified Physical Auto-Fusion Engine
        if state.fusion.enabled:
            canvas_rgb, char_rgb, char_a = apply_auto_fusion(
                project_dir=project_dir,
                state=state,
                bg_rgb=canvas_rgb,
                bg_pil=bg_img,
                char_pil=raw_char_img,
                char_rgb=char_rgb,
                char_a=char_a,
                auto_unload_depth=auto_unload_depth,
                pre_char_depth=pre_char_depth,
                pre_char_normal=pre_char_normal,
            )
        else:
            # Legacy manual grading/relight only when new Auto-Fusion is explicitly disabled
            char_rgb = apply_color_grading(char_rgb, state.color_grading)
            if state.atmosphere.relight_enabled:
                char_rgb = _apply_directional_relight(
                    char_rgb,
                    char_a,
                    direction=state.atmosphere.relight_direction,
                    strength=state.atmosphere.relight_strength,
                    color_hex=state.atmosphere.relight_color,
                )

        shadow_paint_rgba = _load_optional_rgba(masks_dir / "paint_shadow.png", out_w, out_h)
        if shadow_paint_rgba is not None:
            s_rgb = shadow_paint_rgba[..., :3]
            s_a = shadow_paint_rgba[..., 3]
            mult = char_rgb * s_rgb
            char_rgb = _alpha_over(char_rgb, mult, s_a)

        rim_rgba = _load_optional_rgba(masks_dir / "paint_rim.png", out_w, out_h)
        if rim_rgba is not None:
            r_rgb = rim_rgba[..., :3]
            r_a = rim_rgba[..., 3]
            screened = 1.0 - (1.0 - char_rgb) * (1.0 - r_rgb)
            char_rgb = _alpha_over(char_rgb, screened, r_a)

        if state.color_grading.blur_px > 1e-3:
            scale_factor = out_h / 2000.0
            sigma = max(0.15, float(state.color_grading.blur_px) * scale_factor)
            premult_blur = np.dstack([char_rgb * char_a[..., None], char_a])
            blurred = cv2.GaussianBlur(premult_blur, (0, 0), sigmaX=sigma, sigmaY=sigma)
            char_a = np.clip(blurred[..., 3], 0.0, 1.0)
            char_rgb = np.where(
                char_a[..., None] > 1e-4,
                blurred[..., :3] / np.maximum(char_a[..., None], 1e-4),
                0.0,
            )
            char_rgb = np.clip(char_rgb, 0.0, 1.0)

        if state.atmosphere.dissolve_enabled:
            char_rgb, char_a = _apply_dissolve_effect(
                char_rgb,
                char_a,
                direction=state.atmosphere.dissolve_direction,
                start=state.atmosphere.dissolve_start,
                blur_px=state.atmosphere.dissolve_blur_px,
                ghost_opacity=state.atmosphere.dissolve_ghost_opacity,
                out_h=out_h,
            )

        # 2e. Spatial manual occlusion mask (white=visible, black=occluded)
        occ_mask = _load_optional_mask(masks_dir / "occlusion.png", out_w, out_h)
        if occ_mask is not None:
            char_a = char_a * occ_mask

        char_fused_rgba = np.dstack([np.clip(char_rgb, 0.0, 1.0), np.clip(char_a, 0.0, 1.0)])
        bg_with_shadow = canvas_rgb.copy()
        canvas_rgb = _alpha_over(canvas_rgb, char_rgb, char_a)
    else:
        bg_with_shadow = canvas_rgb.copy()

    # Extract standalone Multiply-ready shadow layer (manual contact + auto cast shadow)
    shadow_diff = np.max(np.clip(orig_bg_rgb - bg_with_shadow, 0.0, 1.0), axis=-1)
    if float(shadow_diff.max()) > 0.008:
        denom = np.maximum(orig_bg_rgb, 0.04)
        ratio = np.clip(bg_with_shadow / denom, 0.0, 1.0)
        shd_a = np.clip(shadow_diff * 1.15, 0.0, 1.0)
        # Keep subtle shadows crisp while dropping near-zero noise
        shd_a = np.where(shd_a > 0.008, shd_a, 0.0)
        # Since PSD layer uses Multiply mode, un-multiply ratio by alpha against white (1.0)
        inv_a = np.maximum(shd_a[..., None], 1e-3)
        shd_rgb = np.where(
            shd_a[..., None] > 0.008,
            np.clip(1.0 - (1.0 - ratio) / inv_a, 0.0, 1.0),
            1.0,
        )
        shadow_rgba = np.dstack([shd_rgb, shd_a])

    # 3. Global optical finishing (Bloom/Halation -> Film Color Preset -> Vignette)
    if state.fusion.bloom_strength > 1e-4:
        canvas_rgb = apply_bloom_halation(canvas_rgb, state.fusion.bloom_strength)
    if state.fusion.film_preset != "none" and state.fusion.film_strength > 1e-4:
        canvas_rgb = apply_film_preset(
            canvas_rgb, state.fusion.film_preset, state.fusion.film_strength
        )
    if not state.fusion.enabled and state.global_effects.grain_strength > 1e-4:
        canvas_rgb = apply_film_grain(canvas_rgb, state.global_effects.grain_strength)
    if state.global_effects.vignette_strength > 1e-4:
        canvas_rgb = apply_vignette(canvas_rgb, state.global_effects.vignette_strength)

    depth_path = project_dir / "assets" / "bg_depth.png"
    depth_gray = _load_optional_mask(depth_path, out_w, out_h) if depth_path.exists() else None

    return {
        "composite_rgb": np.clip(canvas_rgb, 0.0, 1.0),
        "bg_rgb": orig_bg_rgb,
        "shadow_rgba": shadow_rgba,
        "char_fused_rgba": char_fused_rgba,
        "char_raw_rgba": char_raw_rgba,
        "depth_gray": depth_gray,
        "width": out_w,
        "height": out_h,
    }


def compose_canvas(
    project_dir: Path,
    state: ProjectState,
    bg_img: Image.Image,
    auto_unload_depth: bool = False,
) -> np.ndarray:
    """Core compositing pipeline shared by live fusion preview and high-res export."""
    return compose_layers(project_dir, state, bg_img, auto_unload_depth=auto_unload_depth)[
        "composite_rgb"
    ]


def render_fusion_preview_jpeg(
    project_dir: Path,
    state: ProjectState,
    max_side: int = 1800,
) -> bytes:
    """Fast backend preview render matching bg_preview native sharpness & export 1:1."""
    import io

    bg_path = project_dir / "assets" / "bg_preview.jpg"
    if not bg_path.exists() and state.bg_filename:
        bg_path = project_dir / "assets" / state.bg_filename
    if not bg_path.exists():
        raise ValueError("Project has no background image")

    bg_img = Image.open(bg_path).convert("RGB")
    w, h = bg_img.size
    if max(w, h) > max_side:
        r = max_side / float(max(w, h))
        bg_img = bg_img.resize(
            (max(1, int(round(w * r))), max(1, int(round(h * r)))),
            Image.Resampling.LANCZOS,
        )

    canvas_rgb = compose_canvas(project_dir, state, bg_img, auto_unload_depth=False)
    out_img = Image.fromarray(np.clip(canvas_rgb * 255.0, 0, 255).astype(np.uint8), mode="RGB")
    buf = io.BytesIO()
    out_img.save(buf, format="JPEG", quality=92, subsampling=0)
    return buf.getvalue()


def compose_export(
    project_dir: Path,
    state: ProjectState,
    req: ExportRequest,
) -> Path:
    """High-resolution lossless compositing pipeline matching fusion preview 1:1."""
    if not state.bg_filename:
        raise ValueError("Project has no background image")

    bg_path = project_dir / "assets" / state.bg_filename
    bg_img = Image.open(bg_path).convert("RGB")
    orig_w, orig_h = bg_img.size

    if req.mode == "aligned":
        max_dim = max(orig_w, orig_h)
        if max_dim > req.max_side:
            ratio = req.max_side / float(max_dim)
            out_w = max(1, int(round(orig_w * ratio)))
            out_h = max(1, int(round(orig_h * ratio)))
            bg_img = bg_img.resize((out_w, out_h), Image.Resampling.LANCZOS)

    canvas_rgb = compose_canvas(project_dir, state, bg_img, auto_unload_depth=True)

    exports_dir = project_dir / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    ext = "png" if req.format == "png" else "jpg"
    out_path = exports_dir / f"composite_{ts}.{ext}"
    out_img = Image.fromarray(np.clip(canvas_rgb * 255.0, 0, 255).astype(np.uint8), mode="RGB")
    if req.format == "png":
        out_img.save(out_path, format="PNG", compress_level=1)
    else:
        out_img.save(out_path, format="JPEG", quality=req.quality, subsampling=0)
    return out_path
