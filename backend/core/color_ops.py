from __future__ import annotations

import cv2
import numpy as np
from backend.models import AmbientSample, BBox, ColorGrading


def apply_color_grading(rgb: np.ndarray, grading: ColorGrading) -> np.ndarray:
    """Apply exposure, temperature/tint, saturation, and black-point lift.

    Input & output: float32 RGB in [0, 1], shape (H, W, 3).
    Keep this exact math synchronized with frontend/src/canvas/colorGrading.ts.
    """
    out = rgb.astype(np.float32, copy=True)

    # 1. Exposure
    if abs(grading.exposure) > 1e-5:
        out *= float(2.0 ** grading.exposure)

    # 2. Temperature & Tint
    if abs(grading.temperature) > 1e-5 or abs(grading.tint) > 1e-5:
        t = float(grading.temperature)
        ti = float(grading.tint)
        out[..., 0] *= 1.0 + t * 0.20 + ti * 0.08
        out[..., 1] *= 1.0 - ti * 0.14
        out[..., 2] *= 1.0 - t * 0.20 + ti * 0.08

    # 3. Saturation
    if abs(grading.saturation) > 1e-5:
        luma = (
            0.2126 * out[..., 0]
            + 0.7152 * out[..., 1]
            + 0.0722 * out[..., 2]
        )[..., None]
        out = luma + (out - luma) * (1.0 + float(grading.saturation))

    np.clip(out, 0.0, 1.0, out=out)

    # 4. Black-point lift (removes harsh anime pure-black lineart)
    if grading.black_lift > 1e-5:
        lift = float(grading.black_lift)
        out = lift + out * (1.0 - lift)

    return np.clip(out, 0.0, 1.0)


def apply_film_grain(
    rgb: np.ndarray,
    strength: float,
    seed: int = 42,
) -> np.ndarray:
    """Apply subtle monochrome film grain blended via soft-light/additive luminance."""
    if strength <= 1e-5:
        return rgb
    h, w = rgb.shape[:2]
    rng = np.random.default_rng(seed)
    # Scale noise sigma gently: strength=1.0 -> sigma ~0.075
    sigma = float(strength) * 0.075
    noise = rng.normal(0.0, sigma, size=(h, w, 1)).astype(np.float32)
    # Weight grain slightly stronger in midtones, softer in pure highlights/shadows
    luma = (
        0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    )[..., None]
    midtone_weight = 1.0 - 0.55 * np.abs(2.0 * luma - 1.0)
    return np.clip(rgb + noise * midtone_weight, 0.0, 1.0)


def apply_vignette(rgb: np.ndarray, strength: float) -> np.ndarray:
    """Apply smooth radial vignette."""
    if strength <= 1e-5:
        return rgb
    h, w = rgb.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    ny = (yy - h * 0.5) / (h * 0.5)
    nx = (xx - w * 0.5) / (w * 0.5)
    r2 = nx * nx + ny * ny
    # Start darkening softly from radius ~0.55 outward
    falloff = np.clip((r2 - 0.3) / 1.4, 0.0, 1.0).astype(np.float32)
    mask = 1.0 - float(strength) * 0.65 * (falloff * falloff)
    return np.clip(rgb * mask[..., None], 0.0, 1.0)


def apply_bloom_halation(rgb: np.ndarray, strength: float) -> np.ndarray:
    """Apply optical Black Pro-Mist bloom + subtle warm film halation on highlights.

    Computes multi-scale blur at <= 768px so 4K+ full-res exports stay sub-100ms.
    """
    if strength <= 1e-4:
        return rgb
    h, w = rgb.shape[:2]
    max_s = max(h, w)
    if max_s > 768:
        r = 768.0 / float(max_s)
        sw = max(64, int(round(w * r)))
        sh = max(64, int(round(h * r)))
        work = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        work = rgb
        sh, sw = h, w

    luma = 0.2126 * work[..., 0] + 0.7152 * work[..., 1] + 0.0722 * work[..., 2]
    # Soft-knee highlight extraction
    hi_mask = np.clip((luma - 0.56) / 0.44, 0.0, 1.0) ** 1.65
    hi_rgb = work * hi_mask[..., None]

    min_dim = float(min(sh, sw))
    s_tight = max(1.5, min_dim * 0.012)
    s_wide = max(4.0, min_dim * 0.044)
    g_tight = cv2.GaussianBlur(hi_rgb, (0, 0), sigmaX=s_tight, sigmaY=s_tight)
    g_wide = cv2.GaussianBlur(hi_rgb, (0, 0), sigmaX=s_wide, sigmaY=s_wide)

    # Subtle Kodak/Cinestill warm red-orange halation on tight specular spill
    hal_tint = np.array([1.0, 0.54, 0.30], dtype=np.float32)[None, None, :]
    g_tight_hal = g_tight * 0.74 + (g_tight * hal_tint) * 0.26
    glow_small = g_tight_hal * 0.54 + g_wide * 0.46

    if (sh, sw) != (h, w):
        glow = cv2.resize(glow_small, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        glow = glow_small

    w_eff = float(np.clip(strength, 0.0, 1.0)) * 0.78
    glow_scaled = np.clip(glow * w_eff, 0.0, 0.85)
    out = 1.0 - (1.0 - rgb) * (1.0 - glow_scaled)
    return np.clip(out, 0.0, 1.0)


def _apply_color_matrix(rgb: np.ndarray, mat: np.ndarray) -> np.ndarray:
    """Apply 3x3 color twist matrix (H, W, 3) @ mat.T."""
    return np.clip(np.einsum("hwc,dc->hwd", rgb, mat.astype(np.float32)), 0.0, 1.0)


def _apply_s_curve(rgb: np.ndarray, amount: float) -> np.ndarray:
    """Smooth filmic S-curve contrast boost (amount in [-0.5, 1.0])."""
    s = rgb * rgb * (3.0 - 2.0 * rgb)
    return np.clip(rgb * (1.0 - amount) + s * amount, 0.0, 1.0)


def _apply_stylized_halation(
    rgb: np.ndarray,
    threshold: float,
    tint_rgb: tuple[float, float, float],
    amount: float,
    sigma_frac: float = 0.012,
) -> np.ndarray:
    """Fast downsampled optical glow / halation built directly into stylized film presets."""
    if amount <= 1e-4:
        return rgb
    h, w = rgb.shape[:2]
    max_s = max(h, w)
    if max_s > 640:
        r = 640.0 / float(max_s)
        sw, sh = max(32, int(round(w * r))), max(32, int(round(h * r)))
        work = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        work = rgb
        sh, sw = h, w
    luma = 0.2126 * work[..., 0] + 0.7152 * work[..., 1] + 0.0722 * work[..., 2]
    gate = np.clip((luma - threshold) / max(0.05, 1.0 - threshold), 0.0, 1.0) ** 1.4
    hi = work * gate[..., None]
    sig = max(2.0, min(sw, sh) * sigma_frac)
    glow_s = cv2.GaussianBlur(hi, (0, 0), sigmaX=sig, sigmaY=sig)
    tint = np.array(tint_rgb, dtype=np.float32)[None, None, :]
    glow_s = glow_s * tint
    if (sh, sw) != (h, w):
        glow = cv2.resize(glow_s, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        glow = glow_s
    glow = np.clip(glow * amount, 0.0, 0.72)
    return np.clip(1.0 - (1.0 - rgb) * (1.0 - glow), 0.0, 1.0)


def apply_film_preset(rgb: np.ndarray, preset: str, strength: float) -> np.ndarray:
    """Apply distinct, cinema/film/anime-grade stylized global color grading presets."""
    if not preset or preset == "none" or strength <= 1e-4:
        return rgb

    # Backward-compatible aliases for legacy project files
    if preset == "overcast_cool":
        preset = "jp_airy"
    elif preset == "night_neon":
        preset = "cinestill"

    w = float(np.clip(strength, 0.0, 1.0))
    out = rgb.astype(np.float32, copy=True)

    if preset == "jp_airy":
        # Hideaki Hamada / Japanese Airy Cyan Film:
        # High-key lifted cyan-milk blacks, airy gentle highlights, soft pastel desaturation
        out = np.power(np.clip(out, 1e-4, 1.0), 0.84)
        out = out * 0.88 + 0.068  # unmistakable lifted matte black floor
        luma = (0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2])[..., None]
        out = luma + (out - luma) * 0.80
        shd_w = np.clip(1.0 - luma * 1.35, 0.0, 1.0)
        mid_w = np.clip(1.0 - np.abs(luma - 0.52) * 2.1, 0.0, 1.0)
        hi_w = np.clip((luma - 0.50) / 0.50, 0.0, 1.0)
        out += (
            shd_w * np.array([-0.045, 0.015, 0.068], dtype=np.float32)[None, None, :]
            + mid_w * np.array([-0.015, 0.012, 0.030], dtype=np.float32)[None, None, :]
            + hi_w * np.array([0.025, 0.022, 0.012], dtype=np.float32)[None, None, :]
        )
        out = _apply_stylized_halation(np.clip(out, 0.0, 1.0), 0.72, (0.94, 0.98, 1.0), 0.28, 0.016)

    elif preset == "shinkai":
        # Makoto Shinkai Anime Cinema:
        # Luminous cobalt-cyan skies, vivid warm-gold sunlit highlights, dreamy optical bloom & violet-blue shadows
        mat = np.array(
            [
                [1.06, -0.02, -0.02],
                [-0.02, 1.04, 0.02],
                [-0.03, 0.04, 1.10],
            ],
            dtype=np.float32,
        )
        out = _apply_color_matrix(out, mat)
        out = _apply_s_curve(out, 0.42)
        luma = (0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2])[..., None]
        out = luma + (out - luma) * 1.24
        shd_w = np.clip(1.0 - luma * 1.50, 0.0, 1.0)
        hi_w = np.clip((luma - 0.45) / 0.55, 0.0, 1.0)
        out += (
            shd_w * np.array([-0.030, -0.010, 0.075], dtype=np.float32)[None, None, :]
            + hi_w * np.array([0.065, 0.038, -0.020], dtype=np.float32)[None, None, :]
        )
        out = _apply_stylized_halation(np.clip(out, 0.0, 1.0), 0.66, (1.0, 0.92, 0.80), 0.48, 0.018)

    elif preset == "classic_neg":
        # Fujifilm Classic Negative (NC):
        # Punchy film contrast, cool teal-green shadows, muted rusty-red warm highlights, deep emerald foliage
        mat = np.array(
            [
                [1.08, -0.06, -0.02],
                [-0.03, 0.98, 0.05],
                [0.02, -0.05, 0.96],
            ],
            dtype=np.float32,
        )
        out = _apply_color_matrix(out, mat)
        out = out * 0.94 + 0.028
        out = _apply_s_curve(out, 0.52)
        luma = (0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2])[..., None]
        out = luma + (out - luma) * 0.88
        shd_w = np.clip(1.0 - luma * 1.45, 0.0, 1.0)
        hi_w = np.clip((luma - 0.45) / 0.55, 0.0, 1.0)
        out += (
            shd_w * np.array([-0.052, 0.018, 0.048], dtype=np.float32)[None, None, :]
            + hi_w * np.array([0.058, 0.012, -0.048], dtype=np.float32)[None, None, :]
        )

    elif preset == "film_warm":
        # Kodak Gold / Sunset Golden Hour Film:
        # Rich amber-gold highlights, soft warm glow, subtle slate-blue shadow anchor
        mat = np.array(
            [
                [1.10, 0.02, -0.04],
                [0.01, 1.01, -0.02],
                [-0.04, 0.00, 0.86],
            ],
            dtype=np.float32,
        )
        out = _apply_color_matrix(out, mat)
        out = out * 0.95 + 0.026
        out = _apply_s_curve(out, 0.36)
        luma = (0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2])[..., None]
        out = luma + (out - luma) * 1.08
        shd_w = np.clip(1.0 - luma * 1.45, 0.0, 1.0)
        hi_w = np.clip((luma - 0.36) / 0.64, 0.0, 1.0)
        out += (
            shd_w * np.array([-0.028, -0.005, 0.036], dtype=np.float32)[None, None, :]
            + hi_w * np.array([0.095, 0.046, -0.068], dtype=np.float32)[None, None, :]
        )
        out = _apply_stylized_halation(np.clip(out, 0.0, 1.0), 0.64, (1.0, 0.76, 0.42), 0.44, 0.016)

    elif preset == "cinestill":
        # CineStill 800T Tungsten Cinema (Teal & Orange + Red Halation):
        # Deep cyan-teal shadows, punchy warm-amber highlights, signature red-orange halation around bright lights
        mat = np.array(
            [
                [1.04, -0.04, -0.02],
                [-0.02, 1.02, 0.04],
                [-0.04, 0.06, 1.08],
            ],
            dtype=np.float32,
        )
        out = _apply_color_matrix(out, mat)
        out = _apply_s_curve(out, 0.56)
        luma = (0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2])[..., None]
        out = luma + (out - luma) * 1.12
        shd_w = np.clip(1.0 - luma * 1.42, 0.0, 1.0)
        hi_w = np.clip((luma - 0.48) / 0.52, 0.0, 1.0)
        out += (
            shd_w * np.array([-0.078, 0.022, 0.088], dtype=np.float32)[None, None, :]
            + hi_w * np.array([0.088, 0.028, -0.056], dtype=np.float32)[None, None, :]
        )
        out = _apply_stylized_halation(np.clip(out, 0.0, 1.0), 0.62, (1.0, 0.38, 0.18), 0.62, 0.014)

    elif preset == "wkw_green":
        # Wong Kar-wai 90s Hong Kong Cinema:
        # Deep emerald-green shadows, moody amber-yellow highlights, dramatic film contrast & vintage glow
        mat = np.array(
            [
                [1.02, 0.04, -0.06],
                [-0.03, 1.08, -0.02],
                [-0.04, 0.03, 0.84],
            ],
            dtype=np.float32,
        )
        out = _apply_color_matrix(out, mat)
        out = out * 0.94 + 0.020
        out = _apply_s_curve(out, 0.58)
        luma = (0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2])[..., None]
        out = luma + (out - luma) * 1.06
        shd_w = np.clip(1.0 - luma * 1.40, 0.0, 1.0)
        hi_w = np.clip((luma - 0.45) / 0.55, 0.0, 1.0)
        out += (
            shd_w * np.array([-0.065, 0.058, 0.012], dtype=np.float32)[None, None, :]
            + hi_w * np.array([0.082, 0.062, -0.065], dtype=np.float32)[None, None, :]
        )
        out = _apply_stylized_halation(np.clip(out, 0.0, 1.0), 0.65, (1.0, 0.78, 0.36), 0.36, 0.015)

    elif preset == "retro_ccd":
        # Y2K Retro CCD Compact Camera / Instant Film:
        # Faded cool-violet shadows, crisp slightly magenta-cool skin, bright bloomy highlights
        out = out * 0.90 + 0.052
        out = _apply_s_curve(out, 0.30)
        luma = (0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2])[..., None]
        out = luma + (out - luma) * 0.92
        shd_w = np.clip(1.0 - luma * 1.38, 0.0, 1.0)
        hi_w = np.clip((luma - 0.46) / 0.54, 0.0, 1.0)
        out += (
            shd_w * np.array([0.018, -0.012, 0.068], dtype=np.float32)[None, None, :]
            + hi_w * np.array([0.042, 0.010, 0.036], dtype=np.float32)[None, None, :]
        )
        out = _apply_stylized_halation(np.clip(out, 0.0, 1.0), 0.68, (0.96, 0.92, 1.0), 0.42, 0.015)

    elif preset == "bw_film":
        # High-Contrast Silver Gelatin B&W (Ilford HP5 / Fuji Acros with subtle selenium tone):
        # Red-weighted portrait channel keeps anime skin luminous while darkening skies for instant unity
        mono = np.clip(
            0.38 * out[..., 0] + 0.50 * out[..., 1] + 0.12 * out[..., 2],
            0.0,
            1.0,
        )
        mono = mono * 0.95 + 0.024
        mono = _apply_s_curve(mono, 0.62)
        out = np.stack(
            [
                np.clip(mono * 1.015, 0.0, 1.0),
                np.clip(mono * 1.000, 0.0, 1.0),
                np.clip(mono * 0.978, 0.0, 1.0),
            ],
            axis=-1,
        )
    else:
        return rgb

    np.clip(out, 0.0, 1.0, out=out)
    return np.clip(rgb * (1.0 - w) + out * w, 0.0, 1.0)


def _rgb_to_hex(rgb_u8: np.ndarray) -> str:
    r, g, b = [int(np.clip(round(float(v)), 0, 255)) for v in rgb_u8]
    return f"#{r:02x}{g:02x}{b:02x}"


def sample_ambient_around_bbox(
    bg_rgb_u8: np.ndarray,
    bbox: BBox | None,
) -> AmbientSample:
    """Sample pixels around BBox to suggest shadow/rim colors and initial grading."""
    h, w = bg_rgb_u8.shape[:2]
    if bbox is None:
        pixels = bg_rgb_u8.reshape(-1, 3)
    else:
        x0 = max(0, int((bbox.x - bbox.w * 0.18) * w))
        y0 = max(0, int((bbox.y - bbox.h * 0.12) * h))
        x1 = min(w, int((bbox.x + bbox.w * 1.18) * w))
        y1 = min(h, int((bbox.y + bbox.h * 1.12) * h))
        crop = bg_rgb_u8[y0:y1, x0:x1]
        if crop.size == 0:
            pixels = bg_rgb_u8.reshape(-1, 3)
        else:
            pixels = crop.reshape(-1, 3)

    # Subsample for speed on large images
    if len(pixels) > 40000:
        step = max(1, len(pixels) // 40000)
        pixels = pixels[::step]

    px_f = pixels.astype(np.float32) / 255.0
    luma = 0.2126 * px_f[:, 0] + 0.7152 * px_f[:, 1] + 0.0722 * px_f[:, 2]

    p05 = float(np.percentile(luma, 5))
    p15 = float(np.percentile(luma, 15))
    p50 = float(np.percentile(luma, 50))
    p85 = float(np.percentile(luma, 85))

    dark_mask = luma <= max(p15, 0.05)
    bright_mask = luma >= min(p85, 0.95)

    dark_rgb = np.median(pixels[dark_mask], axis=0) if np.any(dark_mask) else np.array([40, 35, 42])
    bright_rgb = np.median(pixels[bright_mask], axis=0) if np.any(bright_mask) else np.array([250, 232, 200])

    # Suggest black-point lift from local 5th percentile luminance (clamped softly)
    suggested_lift = float(np.clip(p05 * 0.65, 0.0, 0.12))
    # Suggest gentle exposure shift relative to neutral 0.45 mid-gray
    suggested_exp = float(np.clip((p50 - 0.48) * 0.9, -0.5, 0.35))
    # Suggest temperature from R-B balance of median local pixels
    med_rgb = np.median(px_f, axis=0)
    suggested_temp = float(np.clip((med_rgb[0] - med_rgb[2]) * 0.8, -0.35, 0.35))

    return AmbientSample(
        shadow_color=_rgb_to_hex(dark_rgb),
        rim_color=_rgb_to_hex(bright_rgb),
        suggested_exposure=round(suggested_exp, 2),
        suggested_black_lift=round(suggested_lift, 3),
        suggested_temperature=round(suggested_temp, 2),
    )


STANDARD_GEN_BUCKETS = [
    (832, 1216),
    (896, 1152),
    (1024, 1024),
    (1152, 896),
    (1216, 832),
    (768, 1344),
    (1344, 768),
]


def recommend_gen_size(bbox: BBox, bg_w: int, bg_h: int) -> str:
    """Pick the closest standard SDXL/Anima generation aspect ratio for the BBox."""
    if bg_w <= 0 or bg_h <= 0:
        return "832x1216"
    target_ratio = (bbox.w * bg_w) / max(1.0, bbox.h * bg_h)
    best = min(STANDARD_GEN_BUCKETS, key=lambda wh: abs((wh[0] / wh[1]) - target_ratio))
    return f"{best[0]}x{best[1]}"
