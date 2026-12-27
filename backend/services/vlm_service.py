from __future__ import annotations

import base64
import io
import json
import re
from pathlib import Path
from typing import Any, Literal, Optional

import httpx
import numpy as np
from PIL import Image, ImageDraw

from backend.config import AppConfig
from backend.core.camera_calib import camera_calib_engine
from backend.models import (
    AmbientSample,
    BBox,
    VLMAnalysisResult,
    VLMCameraInfo,
    VLMLightingInfo,
)

# Clean Anima (Qwen3-0.6B) backdrop & negative presets:
# Keep prompts concise and crisp—Anima degrades when flooded with 40+ negative tags
# or 5+ stacked diffuse-lighting synonyms.
CLEAN_LIGHT_BACKDROP = "solid neutral grey background, simple background"
CLEAN_DARK_BACKDROP = "solid dark charcoal background, simple dark background"
DRAMATIC_LIGHT_BACKDROP = "cinematic lighting, rim light, simple dark background"

BASE_NEGATIVE_TAGS = (
    "tilted camera, wall, doorway, pillar, frame, scenery, outdoors, stairs, cast shadow, "
    "halftone, screentone, multiple girls, 2girls, cropped, bad anatomy, bad hands, "
    "extra fingers, fused fingers, deformed fingers, blurry, worst quality, 3d, realistic"
)

CAMERA_ANGLE_TAGS: dict[str, dict[str, list[str]]] = {
    "high": {
        "pos": ["from above", "high angle", "looking up at viewer", "slight foreshortening"],
        "neg": ["from below", "low angle", "worm's-eye view"],
    },
    "slight_high": {
        "pos": ["slight high angle", "from slightly above", "looking up at viewer"],
        "neg": ["from below", "low angle", "top-down"],
    },
    "eye_level": {
        "pos": ["eye-level", "straight-on"],
        "neg": ["(high angle, from above, top-down:1.15)", "from below", "low angle"],
    },
    "low": {
        "pos": ["from below", "low angle", "looking down at viewer"],
        "neg": ["from above", "high angle", "top-down"],
    },
}

CONFLICTING_CAMERA_POS_RE = re.compile(
    r"\b("
    r"from\s+(?:slightly\s+)?above|from\s+below|"
    r"(?:slight\s+)?high[\s-]angle(?:\s+view)?|(?:slight\s+)?low[\s-]angle(?:\s+view)?|"
    r"top[\s-]down(?:\s+view)?|bird'?s[\s-]eye(?:\s+view)?|worm'?s[\s-]eye(?:\s+view)?|"
    r"straight[\s-]on(?:\s+view)?|eye[\s-]level(?:\s+view)?|"
    r"camera\s+at\s+waist\s+height|flat\s+perspective"
    r")\b",
    flags=re.IGNORECASE,
)

FACIAL_EXPRESSION_RE = re.compile(
    r"\b("
    r"smil\w*|grin\w*|blush\w*|open mouth|closed mouth|parted lips|frown\w*|angry|"
    r"happy|sad|crying|tears|wink\w*|looking at viewer|looking away|eye contact|"
    r"expression|smug|shy|surprised|embarrassed|sleepy eyes|half-closed eyes|"
    r"purple eyes|blue eyes|red eyes|brown eyes|green eyes|detailed eyes|detailed face"
    r")\b",
    flags=re.IGNORECASE,
)

BODY_BG_NOISE_FOR_FACE_RE = re.compile(
    r"\b("
    r"full body|head to toe|shoes|boots|loafers|socks|skirt|pants|trousers|"
    r"standing|walking|sitting|peeking|hand raised|hands|fingers|"
    r"simple .*background|dark backdrop|isolated character|flat perspective|"
    r"camera at waist height|straight-on view"
    r")\b",
    flags=re.IGNORECASE,
)


def is_night_or_dark_scene(ambient: AmbientSample) -> bool:
    return ambient.suggested_exposure < -0.15


def build_face_positive_prompt(main_positive: str) -> str:
    """Build a focused FaceDetailer positive prompt preserving character identity, expression & lighting."""
    parts = [p.strip() for p in main_positive.split(",") if p.strip()]
    kept: list[str] = []
    for p in parts:
        if BODY_BG_NOISE_FOR_FACE_RE.search(p):
            continue
        kept.append(p)
    base = ", ".join(kept[:12])
    boost = "detailed face, expressive eyes, clean crisp lineart"
    return f"{base}, {boost}" if base else boost


CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
PHOTOREAL_POS_RE = re.compile(
    r"\b(photorealistic(\s+face(\s+of)?)?|realistic\s+\w+|hyperrealistic|3d\s+render)\b",
    flags=re.IGNORECASE,
)
ANTI_ANIME_NEG_RE = re.compile(
    r"\b(cartoonish|cartoon|anime|2d|illustration|drawing)\b",
    flags=re.IGNORECASE,
)

DIRECTIONAL_LIGHT_POS_RE = re.compile(
    r"\b("
    r"(?:strong|dramatic|glowing|bright|warm|cool|subtle|soft|intense|sharp|colored|neon|golden|cyan|blue)?\s*rim\s*light(?:ing)?|"
    r"back\s*light(?:ing|lit)?|side\s*light(?:ing|lit)?|top\s*light(?:ing|lit)?|"
    r"directional\s*(?:light(?:ing)?|sunlight|highlights?|shadows?)|"
    r"dramatic\s*(?:lighting|shadows?|chiaroscuro|contrast)|chiaroscuro|"
    r"sunlight|sunbeams?|god\s*rays?|lens\s*flare|spotlight|volumetric\s*light(?:ing)?|"
    r"harsh\s*shadows?|cast\s*shadows?|high\s*contrast\s*(?:lighting|shading)|"
    r"glowing\s*(?:outline|edges?|highlights?)|"
    r"(?:warm|cool|golden|bright|strong|dramatic|harsh)?\s*light\s+from\s+(?:the\s+)?(?:left|right|above|behind|top|side|upper\s+\w+)"
    r")\b",
    flags=re.IGNORECASE,
)

DIFFUSE_CHINESE_HINT_RE = re.compile(
    r"(无明显光源|无主光源|无明确光源|无方向性|均匀漫射|漫射环境光|阴天散射|均匀平光|整体平光|柔和均匀)"
)

ANTI_DIRECTIONAL_LIGHT_NEG_TAGS = "rim light, backlighting"

DIFFUSE_LIGHT_MAIN_TAGS = ["soft even lighting"]

DIFFUSE_LIGHT_DETAIL_TAGS = ["soft even lighting"]

REDUNDANT_DIFFUSE_POS_RE = re.compile(
    r"\b("
    r"even\s+diffused\s+ambient\s+lighting|soft\s+omnidirectional\s+light|"
    r"gentle\s+uniform\s+shading|no\s+harsh\s+shadows|flat\s+lighting|"
    r"diffused\s+ambient\s+lighting|soft\s+uniform\s+shading|even\s+lighting"
    r")\b",
    flags=re.IGNORECASE,
)


def _dedupe_tags(tags: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for t in tags:
        clean = t.strip()
        if not clean:
            continue
        key = clean.lower()
        if key not in seen:
            seen.add(key)
            out.append(clean)
    return out


def _clean_positive_text(text: str) -> list[str]:
    parts = [p.strip() for p in text.replace("\n", ",").split(",") if p.strip()]
    cleaned: list[str] = []
    for p in parts:
        p = CJK_RE.sub("", p)
        p = PHOTOREAL_POS_RE.sub("", p)
        p = re.sub(r"\s{2,}", " ", p).strip(" ,.-_")
        if not p or p.lower() in ("of", "face of"):
            continue
        cleaned.append(p)
    return _dedupe_tags(cleaned)


def build_hand_positive_prompt(main_positive: str) -> str:
    """Create a dedicated HandDetailer positive prompt with facial expression tags stripped."""
    parts = _clean_positive_text(main_positive)
    filtered: list[str] = []
    for p in parts:
        if FACIAL_EXPRESSION_RE.search(p):
            continue
        filtered.append(p)
    hand_boost = [
        "clean crisp lineart",
        "detailed hands",
        "five fingers",
        "natural hand anatomy",
        "slender fingers",
    ]
    merged = _dedupe_tags(filtered[:10] + hand_boost)
    return ", ".join(merged)


def _strip_directional_light_tags(tags: list[str]) -> list[str]:
    out: list[str] = []
    for t in tags:
        if DIRECTIONAL_LIGHT_POS_RE.search(t) or REDUNDANT_DIFFUSE_POS_RE.search(t):
            continue
        out.append(t)
    return out


def _ensure_tri_prompts(
    pos: str,
    neg: str,
    face_pos: str | None,
    hand_pos: str | None,
    prompt_style: Literal["clean_backdrop", "dramatic_light"],
    dark_backdrop: bool,
    required_triggers: Optional[list[str]] = None,
    diffuse_lighting: bool = False,
    pitch_level: Literal["high", "slight_high", "eye_level", "low"] = "eye_level",
) -> tuple[str, str, str, str]:
    triggers = [t.strip() for t in (required_triggers or []) if t.strip()]
    style_triggers = [t for t in triggers if t.startswith("@") or "style" in t.lower()]
    cam_cfg = CAMERA_ANGLE_TAGS.get(pitch_level, CAMERA_ANGLE_TAGS["eye_level"])

    # 1. Clean & ensure main positive prompt (enforce coherent camera pitch tags)
    pos_tags = _clean_positive_text(pos)
    if diffuse_lighting:
        pos_tags = _strip_directional_light_tags(pos_tags)
    # Remove any conflicting camera pitch tags so Anima gets a single clear perspective signal
    pos_tags = [t for t in pos_tags if not CONFLICTING_CAMERA_POS_RE.search(t)]
    pos_lower_set = {t.lower() for t in pos_tags}
    prefix_main: list[str] = []
    for t in triggers:
        if t.lower() not in pos_lower_set:
            prefix_main.append(t)
    if "1girl" not in pos_lower_set and "1boy" not in pos_lower_set:
        prefix_main.append("1girl")
    if "solo" not in pos_lower_set:
        prefix_main.append("solo")
    # Place camera angle right after subject/triggers for high attention weight in Anima
    pos_tags = _dedupe_tags(prefix_main + cam_cfg["pos"] + pos_tags)

    if diffuse_lighting:
        pos_tags = _dedupe_tags(pos_tags + DIFFUSE_LIGHT_MAIN_TAGS)

    pos_joined_lower = ", ".join(pos_tags).lower()
    if "background" not in pos_joined_lower and "backdrop" not in pos_joined_lower:
        bg_str = (
            DRAMATIC_LIGHT_BACKDROP
            if (prompt_style == "dramatic_light" and not diffuse_lighting)
            else (CLEAN_DARK_BACKDROP if dark_backdrop else CLEAN_LIGHT_BACKDROP)
        )
        pos_tags = _dedupe_tags(pos_tags + [x.strip() for x in bg_str.split(",")])
    pos_clean = ", ".join(pos_tags)

    # 2. Clean, concise negative prompt (dynamic opposite-camera tags instead of banning high angle!)
    base_neg_parts = [t.strip() for t in BASE_NEGATIVE_TAGS.split(",") if t.strip()]
    extra_neg_parts = list(cam_cfg["neg"])
    if diffuse_lighting:
        extra_neg_parts += [t.strip() for t in ANTI_DIRECTIONAL_LIGHT_NEG_TAGS.split(",") if t.strip()]
    neg_clean = ", ".join(_dedupe_tags(extra_neg_parts + base_neg_parts))

    # 3. Clean, focused face positive prompt (keep crisp like Node 20)
    face_tags = _clean_positive_text(face_pos or "")
    if not face_tags:
        face_tags = _clean_positive_text(build_face_positive_prompt(pos_clean))
    if diffuse_lighting:
        face_tags = _dedupe_tags(_strip_directional_light_tags(face_tags) + DIFFUSE_LIGHT_DETAIL_TAGS)
    face_tags = _dedupe_tags(triggers + face_tags)
    face_clean = ", ".join(face_tags[:10])

    # 4. Clean, focused hand positive prompt (keep crisp like Node 21)
    light_tag = "soft even lighting" if diffuse_lighting else "natural lighting"
    hand_tags = _dedupe_tags(
        style_triggers
        + ["clean crisp lineart", "five fingers", "natural hand anatomy", light_tag]
    )
    hand_clean = ", ".join(hand_tags)

    return pos_clean, neg_clean, face_clean, hand_clean


def _encode_jpeg_data_url(img: Image.Image, max_side: int = 1024) -> str:
    im = img.convert("RGB")
    w, h = im.size
    if max(w, h) > max_side:
        ratio = max_side / float(max(w, h))
        im = im.resize((max(1, int(w * ratio)), max(1, int(h * ratio))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _prepare_vlm_images(bg_path: Path, bbox: Optional[BBox]) -> tuple[str, str]:
    """Return (global_with_red_bbox_data_url, local_crop_data_url)."""
    im = Image.open(bg_path).convert("RGB")
    w, h = im.size
    global_im = im.copy()

    if bbox is None:
        bbox = BBox(x=0.3, y=0.15, w=0.35, h=0.75)

    x0 = int(round(bbox.x * w))
    y0 = int(round(bbox.y * h))
    x1 = int(round((bbox.x + bbox.w) * w))
    y1 = int(round((bbox.y + bbox.h) * h))

    draw = ImageDraw.Draw(global_im)
    line_w = max(3, int(round(min(w, h) * 0.005)))
    draw.rectangle([x0, y0, x1, y1], outline=(239, 68, 68), width=line_w)

    pad_x = int(round((x1 - x0) * 0.5))
    pad_y = int(round((y1 - y0) * 0.35))
    cx0 = max(0, x0 - pad_x)
    cy0 = max(0, y0 - pad_y)
    cx1 = min(w, x1 + pad_x)
    cy1 = min(h, y1 + pad_y)
    crop_im = im.crop((cx0, cy0, cx1, cy1))

    return _encode_jpeg_data_url(global_im, 1024), _encode_jpeg_data_url(crop_im, 1024)


def _extract_json_block(text: str) -> dict:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        m = re.search(r"\{[\s\S]*\}", cleaned)
        if m:
            return json.loads(m.group(0))
        raise


def _estimate_lighting_directionality(
    bg_path: Optional[Path],
    bbox: Optional[BBox],
) -> dict[str, Any]:
    """Measure local luminance asymmetry & highlight contrast to detect diffuse vs directional light."""
    if bg_path is None or not bg_path.exists():
        return {
            "is_diffuse": True,
            "lr_diff": 0.0,
            "contrast": 0.0,
            "bright_side": "even",
            "hint_zh": "未检测到明显单侧强光，倾向均匀漫射环境光",
        }
    im = Image.open(bg_path).convert("RGB")
    im.thumbnail((512, 512), Image.Resampling.BILINEAR)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    h, w = arr.shape[:2]

    if bbox is not None:
        x0 = max(0, int((bbox.x - bbox.w * 0.25) * w))
        y0 = max(0, int((bbox.y - bbox.h * 0.15) * h))
        x1 = min(w, int((bbox.x + bbox.w * 1.25) * w))
        y1 = min(h, int((bbox.y + bbox.h * 1.15) * h))
        crop = arr[y0:y1, x0:x1]
        if crop.size >= 64:
            arr = crop
            h, w = arr.shape[:2]

    luma = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    left_mean = float(np.mean(luma[:, : max(1, w // 2)]))
    right_mean = float(np.mean(luma[:, max(1, w // 2) :]))
    lr_diff = abs(left_mean - right_mean)
    p10 = float(np.percentile(luma, 10))
    p95 = float(np.percentile(luma, 95))
    contrast = p95 - p10
    hi_ratio = float(np.mean(luma > 0.88))

    # A scene has strong directional lighting when there is clear left/right falloff
    # OR strong highlight-to-shadow dynamic range with concentrated bright areas.
    has_dir = (lr_diff >= 0.09) or (contrast >= 0.62 and 0.005 <= hi_ratio <= 0.22 and lr_diff >= 0.045)
    bright_side = (
        "left" if (lr_diff >= 0.06 and left_mean > right_mean)
        else "right" if (lr_diff >= 0.06 and right_mean > left_mean)
        else "even"
    )
    if not has_dir:
        hint_zh = (
            f"像素分布偏均匀（左右亮度差={lr_diff:.2f}，明暗跨度={contrast:.2f}），"
            "疑似无明显单侧光源/阴天或室内漫射光场景"
        )
    else:
        side_zh = "左侧偏亮" if bright_side == "left" else ("右侧偏亮" if bright_side == "right" else "存在局部高光对比")
        hint_zh = f"像素分布存在方向性明暗差（{side_zh}，左右差={lr_diff:.2f}，跨度={contrast:.2f}）"

    return {
        "is_diffuse": not has_dir,
        "lr_diff": round(lr_diff, 3),
        "contrast": round(contrast, 3),
        "bright_side": bright_side,
        "hint_zh": hint_zh,
    }


def build_local_heuristic_analysis(
    intent_text: str,
    ambient: AmbientSample,
    bbox: Optional[BBox],
    prompt_style: Literal["clean_backdrop", "dramatic_light"] = "clean_backdrop",
    pose_prompt_hint: str = "",
    required_triggers: Optional[list[str]] = None,
    bg_path: Optional[Path] = None,
    camera_pitch: Literal["auto", "high", "slight_high", "eye_level", "low"] = "auto",
    project_dir: Optional[Path] = None,
    auto_unload_vram: bool = True,
) -> VLMAnalysisResult:
    """Offline fallback when VLM API Key is not configured (powered by local camera pitch geometry)."""
    dark_bg = is_night_or_dark_scene(ambient)
    dir_info = _estimate_lighting_directionality(bg_path, bbox)
    is_diffuse = bool(dir_info["is_diffuse"])

    # Geometric camera pitch & horizon estimation (GeoCalib if installed, else Depth Anything V2)
    cam_geo = (
        camera_calib_engine.estimate_camera(
            bg_path, bbox=bbox, project_dir=project_dir, auto_unload=auto_unload_vram
        )
        if (bg_path is not None and bg_path.exists())
        else {
            "source": "default",
            "pitch_deg": 0.0,
            "horizon_y": 0.5,
            "pitch_level": "eye_level",
            "pitch_zh": "平视（默认）",
        }
    )
    eff_pitch: Literal["high", "slight_high", "eye_level", "low"] = (
        camera_pitch if camera_pitch != "auto" else cam_geo["pitch_level"]
    )
    cam_pos_tags = ", ".join(CAMERA_ANGLE_TAGS[eff_pitch]["pos"])

    temp_desc = (
        "soft warm ambient tone"
        if ambient.suggested_temperature > 0.05
        else "soft cool ambient tone"
        if ambient.suggested_temperature < -0.05
        else "neutral balanced ambient tone"
    )
    if is_diffuse:
        exp_desc = "dim soft even lighting" if dark_bg else "soft even lighting"
    elif prompt_style == "dramatic_light":
        exp_desc = (
            "dramatic lighting, rim light"
            if dark_bg
            else "cinematic sunlight, warm rim light"
        )
    else:
        side_tag = (
            "soft light from left"
            if dir_info["bright_side"] == "left"
            else "soft light from right"
            if dir_info["bright_side"] == "right"
            else "soft even lighting"
        )
        exp_desc = f"low-key night lighting, {side_tag}" if dark_bg else side_tag

    intent_clean = intent_text.strip()
    char_tags = "1girl, solo"
    if "红莉栖" in intent_clean or "kurisu" in intent_clean.lower():
        char_tags = "1girl, solo, kurisu makise, steins;gate, long auburn hair, purple eyes"
    elif "莫妮卡" in intent_clean or "monika" in intent_clean.lower():
        char_tags = "1girl, solo, akilora-Monika-Doki-Doki-Literature-Club, high ponytail, white ribbon"
    elif "栗山未来" in intent_clean or "mirai" in intent_clean.lower():
        char_tags = "1girl, solo, kuriyama mirai, short auburn hair, red glasses"

    if pose_prompt_hint.strip():
        pose_tags = pose_prompt_hint.strip()
    else:
        pose_tags = "standing, full body, head to toe" if (bbox and bbox.h > 0.55) else "upper body, cowboy shot"
        if "探头" in intent_clean:
            pose_tags = "peeking out playfully, leaning upper body slightly, head tilted gently, full body"

    if "风衣" in intent_clean:
        pose_tags += ", open beige trench coat"

    camera_tags = cam_pos_tags
    backdrop = (
        DRAMATIC_LIGHT_BACKDROP
        if (prompt_style == "dramatic_light" and not is_diffuse)
        else (CLEAN_DARK_BACKDROP if dark_bg else CLEAN_LIGHT_BACKDROP)
    )

    pos = f"@anifr, {char_tags}, {pose_tags}, {camera_tags}, {temp_desc}, {exp_desc}, {backdrop}"
    if intent_clean and all(ord(c) < 128 for c in intent_clean):
        pos = f"{pos}, {intent_clean}"

    pos, neg, face_pos, hand_pos = _ensure_tri_prompts(
        pos,
        "",
        None,
        None,
        prompt_style,
        dark_bg,
        required_triggers=required_triggers,
        diffuse_lighting=is_diffuse,
        pitch_level=eff_pitch,
    )
    bg_note = "暗场自动深色底防灰边" if dark_bg else "常规柔和素底"
    light_note = "均匀漫射环境光（已抑制强方向光）" if is_diffuse else "存在方向性光影"
    pitch_label_zh = {
        "high": "俯拍（高机位）",
        "slight_high": "微俯拍",
        "eye_level": "平视机位",
        "low": "仰拍（低机位）",
    }[eff_pitch]
    return VLMAnalysisResult(
        lighting=VLMLightingInfo(
            has_directional_light=not is_diffuse,
            direction="无明显单侧光源（均匀漫射环境光）" if is_diffuse else f"按站位周边像素估算（{dir_info['bright_side']} 偏亮）",
            color_temp=temp_desc,
            shadow_side=f"暗部 {ambient.shadow_color} / 亮部 {ambient.rim_color}",
            summary=f"离线估算：{light_note} · {bg_note}",
        ),
        camera=VLMCameraInfo(
            pitch_level=eff_pitch,
            pitch_deg=float(cam_geo.get("pitch_deg", 0.0)),
            horizon_y=float(cam_geo.get("horizon_y", 0.5)),
            calib_source="manual" if camera_pitch != "auto" else str(cam_geo.get("source", "")),
            angle=pitch_label_zh,
            height=f"地平线位于画面 {int(round(float(cam_geo.get('horizon_y', 0.5)) * 100))}% 高度",
            perspective_tags=camera_tags,
            summary=f"{pitch_label_zh}（俯仰约 {float(cam_geo.get('pitch_deg', 0.0)):+.1f}°）",
        ),
        positive_prompt=pos,
        negative_prompt=neg,
        face_positive_prompt=face_pos,
        hand_positive_prompt=hand_pos,
        prompt_style=prompt_style,
        dark_backdrop=dark_bg,
        source="local_heuristic",
    )


def _build_vlm_system_prompt(
    prompt_style: Literal["clean_backdrop", "dramatic_light"],
    dark_backdrop: bool,
) -> str:
    bg_hint = (
        "当前实景偏暗/夜景，背景词用 `solid dark charcoal background, simple dark background`。"
        if dark_backdrop
        else "当前实景亮度正常，背景词用 `solid neutral grey background, simple background`。"
    )

    return f"""你是 Anima (Qwen3-0.6B) 二次元立绘提示词助手。你会看到带站位框的实景全局图、局部裁切图，以及用户的角色/服饰/表情/动作意图。

核心原则（Anima 吃精简精准词，忌堆砌废话）：
1. **角色与意图忠实度（极其重要）**：
   - 若用户明确写了角色名、服装、鞋袜或表情，必须 100% 准确翻译保留；
   - 若工作流已挂载角色 LoRA 触发词且用户未指定其他角色，必须直接使用该 LoRA 触发词作为主角，**严禁擅自臆造或套用其他未提及的角色**！
2. **如实判断光线，用词极简克制**：
   - 若站位处**无明显单侧光源**（阴天、阴影、均匀室内）：设 `lighting.has_directional_light=false`，正面光线词只写 1 句 `soft even lighting`（绝不堆砌多个平光近义词，也绝不编造侧光/逆光/轮廓光）。
   - 若站位处**确实有明确方向光源**（直射阳光、明显窗光/霓虹）：设 `lighting.has_directional_light=true`，用 1~2 个简短词写清方位与色温（如 `warm light from left, subtle rim light`）。
3. **机位与透视（直接按肉眼观察实景判断，禁止无脑平视）**：
   - 先观察实景**地平线高度**与地面/桌椅/道路的俯仰倾斜，再对照红框（人物站位）判断 `camera.pitch_level`：
     - `high`（明显俯拍：地平线高于人物头顶、能明显看到地面/桌椅顶面）→ 正面必须写 `from above, high angle, looking up at viewer, slight foreshortening`；
     - `slight_high`（微俯拍：地平线在头顶附近）→ `slight high angle, from slightly above, looking up at viewer`；
     - `eye_level`（平视：地平线穿过胸口至视线）→ `eye-level, straight-on`；
     - `low`（仰拍：地平线在腰部以下/地面）→ `from below, low angle, looking down at viewer`。
   - 同时结合构图自然给出人物朝向（如 `three-quarter view` 微侧身或 `facing viewer`），避免生硬证件照立正。
4. {bg_hint}
5. **所有四个提示词字段必须 100% 纯英文 Danbooru 标签，严禁中文！** 严禁正面写 `photorealistic`/`3d`，严禁负面写 `cartoonish`/`anime`。
6. `positive_prompt` 控制在 18~28 个精炼标签，顺序：风格触发词 → 角色触发词 → `1girl, solo` → 构图与机位 → 动作与表情 → 服装细节 → 1~2 个光线词 → 简洁背景词。
7. `face_positive_prompt` 极简（6~8 个词）：风格触发词 + 角色触发词 + 表情 + 1 个光线词 + `clean crisp lineart`。
8. `hand_positive_prompt` 极简（5~6 个词）：风格触发词 + `clean crisp lineart, five fingers, natural hand anatomy` + 1 个光线词（禁止任何表情词）。
9. `negative_prompt` 可留空或只写 1~2 个场景额外禁词（后端会自动补全精简版 Anima 负面词底座）。

只输出合法 JSON：
{{
  "lighting": {{
    "has_directional_light": false,
    "direction": "中文简述是否有明显光源及方位",
    "color_temp": "中文简述色温",
    "shadow_side": "中文简述暗部情况",
    "summary": "一句话总结"
  }},
  "camera": {{
    "pitch_level": "high / slight_high / eye_level / low 四选一",
    "angle": "中文镜头角度（如俯拍/微俯/平视/仰拍）",
    "height": "中文机位与地平线高度",
    "perspective_tags": "英文机位标签",
    "summary": "一句话总结"
  }},
  "positive_prompt": "英文主图正面词...",
  "face_positive_prompt": "英文人脸精修词...",
  "hand_positive_prompt": "英文手部精修词...",
  "negative_prompt": ""
}}"""


async def analyze_scene_with_vlm(
    bg_path: Path,
    bbox: Optional[BBox],
    intent_text: str,
    ambient: AmbientSample,
    cfg: AppConfig,
    prompt_style: Literal["clean_backdrop", "dramatic_light"] = "clean_backdrop",
    pose_prompt_hint: str = "",
    use_local_fallback: bool = False,
    workflow_context: Optional[dict[str, Any]] = None,
    camera_pitch: Literal["auto", "high", "slight_high", "eye_level", "low"] = "auto",
    project_dir: Optional[Path] = None,
) -> VLMAnalysisResult:
    dark_bg = is_night_or_dark_scene(ambient)
    wf_ctx = workflow_context or {}
    style_triggers: list[str] = list(wf_ctx.get("style_triggers") or [])
    lora_meta_hints: list[str] = list(wf_ctx.get("lora_meta_hints") or [])
    template_prefix: str = str(wf_ctx.get("template_positive_prefix") or "").strip()

    if use_local_fallback or not cfg.vlm_api_base.strip() or not cfg.vlm_api_key.strip():
        return build_local_heuristic_analysis(
            intent_text=intent_text,
            ambient=ambient,
            bbox=bbox,
            prompt_style=prompt_style,
            pose_prompt_hint=pose_prompt_hint,
            required_triggers=style_triggers + lora_meta_hints,
            bg_path=bg_path,
            camera_pitch=camera_pitch,
            project_dir=project_dir,
            auto_unload_vram=cfg.auto_unload_vram,
        )

    dir_info = _estimate_lighting_directionality(bg_path, bbox)
    global_url, crop_url = _prepare_vlm_images(bg_path, bbox)
    endpoint = cfg.vlm_api_base.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint = f"{endpoint}/chat/completions"

    pose_line = f"\n参考动作英文词（请自然融合进动作描述）：{pose_prompt_hint.strip()}" if pose_prompt_hint.strip() else ""
    style_line = (
        f"\n当前工作流风格触发词（必须原样保留在正面词、脸修词、手修词开头）：{', '.join(style_triggers)}"
        if style_triggers
        else ""
    )
    meta_line = (
        f"\n当前工作流已挂载的角色 LoRA 触发词（若用户未指定其他角色，必须原样放在正面词与脸修词开头，不可替换成别的角色）：{', '.join(lora_meta_hints)}"
        if lora_meta_hints
        else ""
    )
    pitch_override_hint = (
        f"用户已手动指定机位为：{camera_pitch}（必须严格遵守该机位，不可改成其他角度）。"
        if camera_pitch != "auto"
        else "请直接根据图1（带红框实景）中的地面/桌椅透视与地平线位置，独立判断最准确的 camera.pitch_level（high / slight_high / eye_level / low）。"
    )
    user_text = (
        f"用户角色与动作意图：{intent_text.strip() or '二次元少女立绘，自然站姿'}"
        f"{pose_line}{style_line}{meta_line}\n"
        f"站位归一化坐标：{bbox.model_dump() if bbox else '未指定（默认画面中右）'}\n"
        f"站位周边像素采样：暗部色={ambient.shadow_color}，亮部色={ambient.rim_color}，夜景暗场={dark_bg}。\n"
        f"像素光影分布参考：{dir_info['hint_zh']}（请结合图片肉眼实际观察，如确实无明显单侧光源请设 has_directional_light=false，切勿强行编造强光或轮廓光）。\n"
        f"拍摄机位要求：{pitch_override_hint}\n"
        "请分析图1（带站位框全局图）与图2（局部裁切图），严格按 JSON 格式返回纯英文四路提示词。"
    )

    payload = {
        "model": cfg.vlm_model or "qwen-vl-max",
        "temperature": 0.3,
        "messages": [
            {"role": "system", "content": _build_vlm_system_prompt(prompt_style, dark_bg)},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {"type": "image_url", "image_url": {"url": global_url}},
                    {"type": "image_url", "image_url": {"url": crop_url}},
                ],
            },
        ],
    }

    headers = {
        "Authorization": f"Bearer {cfg.vlm_api_key.strip()}",
        "Content-Type": "application/json",
    }

    last_err: Optional[Exception] = None
    for _attempt in range(2):
        try:
            async with httpx.AsyncClient(timeout=90.0) as client:
                resp = await client.post(endpoint, headers=headers, json=payload)
                resp.raise_for_status()
                body = resp.json()
            content = body["choices"][0]["message"]["content"]
            if isinstance(content, list):
                content = "".join(
                    part.get("text", "") for part in content if isinstance(part, dict)
                )
            data = _extract_json_block(str(content))
            raw_lighting = data.get("lighting") or {}
            lighting_text_zh = f"{raw_lighting.get('direction', '')} {raw_lighting.get('summary', '')}"
            explicit_dir = raw_lighting.get("has_directional_light")
            if isinstance(explicit_dir, bool):
                is_diffuse = not explicit_dir
            else:
                is_diffuse = bool(DIFFUSE_CHINESE_HINT_RE.search(lighting_text_zh))
            if DIFFUSE_CHINESE_HINT_RE.search(lighting_text_zh):
                is_diffuse = True
            raw_lighting["has_directional_light"] = not is_diffuse

            raw_camera = data.get("camera") or {}
            vlm_pitch = str(raw_camera.get("pitch_level", "")).strip().lower()
            valid_pitches = ("high", "slight_high", "eye_level", "low")
            if camera_pitch != "auto":
                eff_pitch: Literal["high", "slight_high", "eye_level", "low"] = camera_pitch
            elif vlm_pitch in valid_pitches:
                eff_pitch = vlm_pitch  # type: ignore[assignment]
            else:
                eff_pitch = "eye_level"

            raw_camera["pitch_level"] = eff_pitch
            raw_camera["calib_source"] = "manual" if camera_pitch != "auto" else "vlm"

            pos, neg, face_pos, hand_pos = _ensure_tri_prompts(
                str(data.get("positive_prompt", "")),
                str(data.get("negative_prompt", "")),
                str(data.get("face_positive_prompt", "")),
                str(data.get("hand_positive_prompt", "")),
                prompt_style=prompt_style,
                dark_backdrop=dark_bg,
                required_triggers=style_triggers + lora_meta_hints,
                diffuse_lighting=is_diffuse,
                pitch_level=eff_pitch,
            )
            return VLMAnalysisResult(
                lighting=VLMLightingInfo(**raw_lighting),
                camera=VLMCameraInfo(**raw_camera),
                positive_prompt=pos,
                negative_prompt=neg,
                face_positive_prompt=face_pos,
                hand_positive_prompt=hand_pos,
                prompt_style=prompt_style,
                dark_backdrop=dark_bg,
                source="vlm",
            )
        except Exception as e:
            last_err = e

    raise RuntimeError(f"VLM 分析调用失败: {last_err}")
