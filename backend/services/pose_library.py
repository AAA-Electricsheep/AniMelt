from __future__ import annotations

import io
import json
import math
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from backend.config import POSES_DIR

BUILTIN_DIR = POSES_DIR / "builtin"
CUSTOM_DIR = POSES_DIR / "custom"

# OpenPose 18-keypoint standard colors (RGB)
LIMB_SEQ: list[tuple[int, int, tuple[int, int, int]]] = [
    (1, 2, (255, 85, 0)),     # neck -> r_shoulder
    (1, 5, (0, 255, 85)),     # neck -> l_shoulder
    (2, 3, (255, 170, 0)),    # r_shoulder -> r_elbow
    (3, 4, (255, 255, 0)),    # r_elbow -> r_wrist
    (5, 6, (0, 255, 170)),    # l_shoulder -> l_elbow
    (6, 7, (0, 255, 255)),    # l_elbow -> l_wrist
    (1, 8, (0, 170, 255)),    # neck -> r_hip
    (8, 9, (0, 85, 255)),     # r_hip -> r_knee
    (9, 10, (0, 0, 255)),     # r_knee -> r_ankle
    (1, 11, (85, 0, 255)),    # neck -> l_hip
    (11, 12, (170, 0, 255)),  # l_hip -> l_knee
    (12, 13, (255, 0, 255)),  # l_knee -> l_ankle
    (1, 0, (255, 0, 85)),     # neck -> nose
    (0, 14, (255, 0, 170)),   # nose -> r_eye
    (0, 15, (170, 0, 255)),   # nose -> l_eye
]


@dataclass(frozen=True)
class BuiltinPoseSpec:
    id: str
    name: str
    category: str
    width: int
    height: int
    prompt_tags: str
    # Normalized (x, y) keypoints: 0:nose, 1:neck, 2:r_sh, 3:r_el, 4:r_wr,
    # 5:l_sh, 6:l_el, 7:l_wr, 8:r_hip, 9:r_kn, 10:r_an, 11:l_hip, 12:l_kn, 13:l_an,
    # 14:r_eye, 15:l_eye
    keypoints: dict[int, tuple[float, float]]
    head_center: tuple[float, float]
    head_rx: float
    head_ry: float
    head_tilt: float = 0.0
    upper_body_only: bool = False


BUILTIN_POSES: list[BuiltinPoseSpec] = [
    BuiltinPoseSpec(
        id="stand_relaxed",
        name="自然站姿",
        category="全身 2:3",
        width=832,
        height=1216,
        prompt_tags="standing relaxed, full body, head to toe, weight shifted slightly to one leg, hands relaxed at sides, natural posture",
        head_center=(0.50, 0.145),
        head_rx=0.072,
        head_ry=0.062,
        keypoints={
            0: (0.50, 0.155),
            14: (0.472, 0.138),
            15: (0.528, 0.138),
            1: (0.50, 0.225),
            2: (0.39, 0.25),
            3: (0.35, 0.39),
            4: (0.365, 0.52),
            5: (0.61, 0.25),
            6: (0.65, 0.39),
            7: (0.635, 0.52),
            8: (0.435, 0.49),
            9: (0.425, 0.70),
            10: (0.43, 0.905),
            11: (0.565, 0.49),
            12: (0.58, 0.70),
            13: (0.575, 0.905),
        },
    ),
    BuiltinPoseSpec(
        id="peek_left",
        name="向左探头",
        category="全身 2:3",
        width=832,
        height=1216,
        prompt_tags="peeking out playfully, leaning upper body slightly to the left, head tilted gently, left arm bent with hand raised lightly at chest height, full body",
        head_center=(0.435, 0.155),
        head_rx=0.072,
        head_ry=0.062,
        head_tilt=-10.0,
        keypoints={
            0: (0.425, 0.165),
            14: (0.402, 0.145),
            15: (0.458, 0.152),
            1: (0.48, 0.235),
            2: (0.375, 0.265),
            3: (0.32, 0.385),
            4: (0.355, 0.325),
            5: (0.59, 0.255),
            6: (0.635, 0.40),
            7: (0.61, 0.52),
            8: (0.46, 0.50),
            9: (0.465, 0.705),
            10: (0.475, 0.905),
            11: (0.585, 0.50),
            12: (0.60, 0.705),
            13: (0.595, 0.905),
        },
    ),
    BuiltinPoseSpec(
        id="peek_right",
        name="向右探头",
        category="全身 2:3",
        width=832,
        height=1216,
        prompt_tags="peeking out playfully, leaning upper body slightly to the right, head tilted gently, right arm bent with hand raised lightly at chest height, full body",
        head_center=(0.565, 0.155),
        head_rx=0.072,
        head_ry=0.062,
        head_tilt=10.0,
        keypoints={
            0: (0.575, 0.165),
            14: (0.542, 0.152),
            15: (0.598, 0.145),
            1: (0.52, 0.235),
            2: (0.41, 0.255),
            3: (0.365, 0.40),
            4: (0.39, 0.52),
            5: (0.625, 0.265),
            6: (0.68, 0.385),
            7: (0.645, 0.325),
            8: (0.415, 0.50),
            9: (0.40, 0.705),
            10: (0.405, 0.905),
            11: (0.54, 0.50),
            12: (0.535, 0.705),
            13: (0.525, 0.905),
        },
    ),
    BuiltinPoseSpec(
        id="walk_turn",
        name="回眸行走",
        category="全身 2:3",
        width=832,
        height=1216,
        prompt_tags="walking forward, looking back over shoulder, gentle stride, natural flowing motion, full body, head to toe",
        head_center=(0.48, 0.145),
        head_rx=0.072,
        head_ry=0.062,
        head_tilt=-5.0,
        keypoints={
            0: (0.465, 0.155),
            14: (0.445, 0.138),
            15: (0.498, 0.140),
            1: (0.51, 0.228),
            2: (0.415, 0.252),
            3: (0.365, 0.385),
            4: (0.325, 0.495),
            5: (0.61, 0.262),
            6: (0.665, 0.395),
            7: (0.695, 0.50),
            8: (0.465, 0.49),
            9: (0.40, 0.695),
            10: (0.365, 0.895),
            11: (0.57, 0.495),
            12: (0.615, 0.705),
            13: (0.65, 0.91),
        },
    ),
    BuiltinPoseSpec(
        id="sit_ledge",
        name="坐姿倚靠",
        category="半身 3:4",
        width=896,
        height=1152,
        prompt_tags="sitting gracefully on ledge, legs together angled slightly, hands resting beside hips, relaxed posture",
        head_center=(0.50, 0.175),
        head_rx=0.076,
        head_ry=0.066,
        keypoints={
            0: (0.50, 0.185),
            14: (0.47, 0.168),
            15: (0.53, 0.168),
            1: (0.50, 0.26),
            2: (0.385, 0.29),
            3: (0.34, 0.435),
            4: (0.365, 0.56),
            5: (0.615, 0.29),
            6: (0.66, 0.435),
            7: (0.635, 0.56),
            8: (0.43, 0.555),
            9: (0.37, 0.66),
            10: (0.435, 0.88),
            11: (0.565, 0.555),
            12: (0.515, 0.67),
            13: (0.555, 0.89),
        },
    ),
    BuiltinPoseSpec(
        id="upper_portrait",
        name="半身特写",
        category="半身 3:4",
        width=896,
        height=1152,
        prompt_tags="upper body, cowboy shot, gentle natural posture, slight head tilt, relaxed shoulders",
        head_center=(0.50, 0.23),
        head_rx=0.108,
        head_ry=0.095,
        head_tilt=4.0,
        upper_body_only=True,
        keypoints={
            0: (0.50, 0.245),
            14: (0.455, 0.22),
            15: (0.545, 0.22),
            1: (0.50, 0.36),
            2: (0.33, 0.405),
            3: (0.27, 0.63),
            4: (0.31, 0.84),
            5: (0.67, 0.405),
            6: (0.73, 0.63),
            7: (0.69, 0.84),
            8: (0.39, 0.80),
            11: (0.61, 0.80),
        },
    ),
]


def _draw_capsule(
    draw: ImageDraw.ImageDraw,
    p0: tuple[float, float],
    p1: tuple[float, float],
    r0: float,
    r1: float,
    fill: tuple[int, int, int, int],
) -> None:
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    dist = math.hypot(dx, dy)
    if dist < 1e-3:
        draw.ellipse([p0[0] - r0, p0[1] - r0, p0[0] + r0, p0[1] + r0], fill=fill)
        return
    nx = -dy / dist
    ny = dx / dist
    poly = [
        (p0[0] + nx * r0, p0[1] + ny * r0),
        (p1[0] + nx * r1, p1[1] + ny * r1),
        (p1[0] - nx * r1, p1[1] - ny * r1),
        (p0[0] - nx * r0, p0[1] - ny * r0),
    ]
    draw.polygon(poly, fill=fill)
    draw.ellipse([p0[0] - r0, p0[1] - r0, p0[0] + r0, p0[1] + r0], fill=fill)
    draw.ellipse([p1[0] - r1, p1[1] - r1, p1[0] + r1, p1[1] + r1], fill=fill)


def _render_mannequin_and_maps(spec: BuiltinPoseSpec, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = 512, int(round(512 * spec.height / spec.width))
    kp = {k: (v[0] * w, v[1] * h) for k, v in spec.keypoints.items()}
    unit = w * (0.044 if spec.upper_body_only else 0.032)

    # 1. Mannequin RGBA silhouette (clean translucent wooden-doll style)
    man = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(man)
    body_col = (228, 228, 234, 185)
    joint_col = (255, 255, 255, 225)
    accent_col = (251, 191, 36, 215)

    # Torso polygon (shoulders -> waist -> hips)
    if all(k in kp for k in (2, 5, 8, 11)):
        sh_r, sh_l = kp[2], kp[5]
        hp_r, hp_l = kp[8], kp[11]
        waist_r = (sh_r[0] * 0.45 + hp_r[0] * 0.55 + unit * 0.35, sh_r[1] * 0.45 + hp_r[1] * 0.55)
        waist_l = (sh_l[0] * 0.45 + hp_l[0] * 0.55 - unit * 0.35, sh_l[1] * 0.45 + hp_l[1] * 0.55)
        draw.polygon([sh_r, sh_l, waist_l, hp_l, hp_r, waist_r], fill=body_col)

    # Neck
    hc = (spec.head_center[0] * w, spec.head_center[1] * h)
    if 1 in kp:
        _draw_capsule(draw, hc, kp[1], unit * 0.48, unit * 0.52, body_col)

    # Arms
    for a, b, r0, r1 in (
        (2, 3, unit * 0.72, unit * 0.56),
        (3, 4, unit * 0.56, unit * 0.44),
        (5, 6, unit * 0.72, unit * 0.56),
        (6, 7, unit * 0.56, unit * 0.44),
    ):
        if a in kp and b in kp:
            _draw_capsule(draw, kp[a], kp[b], r0, r1, body_col)

    # Legs
    for a, b, r0, r1 in (
        (8, 9, unit * 0.92, unit * 0.66),
        (9, 10, unit * 0.66, unit * 0.48),
        (11, 12, unit * 0.92, unit * 0.66),
        (12, 13, unit * 0.66, unit * 0.48),
    ):
        if a in kp and b in kp:
            _draw_capsule(draw, kp[a], kp[b], r0, r1, body_col)

    # Head oval + subtle face cross line to show gaze/tilt
    hrx = spec.head_rx * w
    hry = spec.head_ry * h
    draw.ellipse([hc[0] - hrx, hc[1] - hry, hc[0] + hrx, hc[1] + hry], fill=body_col)
    if 14 in kp and 15 in kp:
        draw.line([kp[14], kp[15]], fill=accent_col, width=max(2, int(unit * 0.14)))
    if 0 in kp:
        nx, ny = kp[0]
        draw.ellipse([nx - 3, ny - 3, nx + 3, ny + 3], fill=accent_col)

    # Joint dots for clear mannequin readability
    for j in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13):
        if j in kp:
            jx, jy = kp[j]
            jr = unit * 0.24
            draw.ellipse([jx - jr, jy - jr, jx + jr, jy + jr], fill=joint_col)

    # Subtle outer outline glow
    alpha = man.getchannel("A")
    edge = alpha.filter(ImageFilter.MaxFilter(5))
    outline = Image.new("RGBA", (w, h), (255, 255, 255, 0))
    outline.putalpha(edge.point(lambda v: int(v * 0.35)))
    final_man = Image.alpha_composite(outline, man)
    final_man.save(out_dir / "mannequin.png", format="PNG")

    # 2. OpenPose skeleton map (black background, colored limbs)
    pose_im = Image.new("RGB", (w, h), (0, 0, 0))
    pdraw = ImageDraw.Draw(pose_im)
    lw = max(4, int(unit * 0.42))
    for a, b, col in LIMB_SEQ:
        if a in kp and b in kp:
            pdraw.line([kp[a], kp[b]], fill=col, width=lw)
    for j, pt in kp.items():
        r = max(3, int(lw * 0.55))
        pdraw.ellipse([pt[0] - r, pt[1] - r, pt[0] + r, pt[1] + r], fill=(255, 255, 255))
    pose_im.save(out_dir / "pose.png", format="PNG")

    # 3. Soft depth silhouette map
    depth_base = alpha.point(lambda v: 210 if v > 40 else 0).filter(ImageFilter.GaussianBlur(radius=8))
    depth_rgb = Image.merge("RGB", (depth_base, depth_base, depth_base))
    depth_rgb.save(out_dir / "depth.png", format="PNG")


def ensure_builtin_poses() -> None:
    BUILTIN_DIR.mkdir(parents=True, exist_ok=True)
    CUSTOM_DIR.mkdir(parents=True, exist_ok=True)
    for spec in BUILTIN_POSES:
        pdir = BUILTIN_DIR / spec.id
        if not (pdir / "mannequin.png").exists() or not (pdir / "pose.png").exists():
            _render_mannequin_and_maps(spec, pdir)


def list_poses() -> list[dict[str, Any]]:
    ensure_builtin_poses()
    items: list[dict[str, Any]] = []
    for spec in BUILTIN_POSES:
        items.append(
            {
                "id": spec.id,
                "name": spec.name,
                "category": spec.category,
                "width": spec.width,
                "height": spec.height,
                "prompt_tags": spec.prompt_tags,
                "builtin": True,
                "has_pose_map": True,
                "has_depth_map": True,
                "mannequin_url": f"/api/poses/{spec.id}/mannequin.png",
            }
        )

    if CUSTOM_DIR.exists():
        for meta_file in sorted(CUSTOM_DIR.glob("*/meta.json")):
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                pid = meta["id"]
                pdir = meta_file.parent
                items.append(
                    {
                        "id": pid,
                        "name": meta.get("name", pid),
                        "category": meta.get("category", "自定义参考"),
                        "width": int(meta.get("width", 832)),
                        "height": int(meta.get("height", 1216)),
                        "prompt_tags": meta.get("prompt_tags", ""),
                        "builtin": False,
                        "has_pose_map": (pdir / "pose.png").exists(),
                        "has_depth_map": (pdir / "depth.png").exists(),
                        "mannequin_url": f"/api/poses/{pid}/mannequin.png",
                    }
                )
            except Exception:
                continue
    return items


def resolve_pose_dir(pose_id: str) -> Optional[Path]:
    ensure_builtin_poses()
    safe_id = Path(pose_id).name
    if (BUILTIN_DIR / safe_id).is_dir():
        return BUILTIN_DIR / safe_id
    if (CUSTOM_DIR / safe_id).is_dir():
        return CUSTOM_DIR / safe_id
    return None


def get_pose_meta(pose_id: str) -> Optional[dict[str, Any]]:
    for item in list_poses():
        if item["id"] == pose_id:
            return item
    return None


def save_custom_pose(
    raw_bytes: bytes,
    name: str,
    prompt_tags: str = "",
) -> dict[str, Any]:
    ensure_builtin_poses()
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw_bytes)))
    pid = f"custom_{uuid.uuid4().hex[:8]}"
    pdir = CUSTOM_DIR / pid
    pdir.mkdir(parents=True, exist_ok=True)

    # Preserve aspect ratio, cap max side at 768 for smooth canvas preview
    rgba = im.convert("RGBA")
    ow, oh = rgba.size
    max_side = 768
    if max(ow, oh) > max_side:
        ratio = max_side / float(max(ow, oh))
        rgba = rgba.resize((max(1, int(ow * ratio)), max(1, int(oh * ratio))), Image.Resampling.LANCZOS)

    # Recommend closest Anima size based on aspect ratio
    aspect = ow / max(1.0, float(oh))
    if aspect < 0.62:
        rec_w, rec_h = 768, 1344
    elif aspect < 0.74:
        rec_w, rec_h = 832, 1216
    elif aspect < 0.90:
        rec_w, rec_h = 896, 1152
    elif aspect < 1.12:
        rec_w, rec_h = 1024, 1024
    elif aspect < 1.45:
        rec_w, rec_h = 1152, 896
    else:
        rec_w, rec_h = 1344, 768

    rgba.save(pdir / "mannequin.png", format="PNG")
    # Save a grayscale soft depth/guide fallback from alpha or luminance
    arr = np.array(rgba, dtype=np.uint8)
    if arr[..., 3].min() < 240:
        depth_arr = arr[..., 3]
    else:
        depth_arr = np.array(rgba.convert("L"), dtype=np.uint8)
    Image.fromarray(depth_arr, mode="L").convert("RGB").save(pdir / "depth.png", format="PNG")

    meta = {
        "id": pid,
        "name": (name or "自定义动作").strip()[:32],
        "category": "自定义参考",
        "width": rec_w,
        "height": rec_h,
        "prompt_tags": prompt_tags.strip(),
        "builtin": False,
    }
    (pdir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return get_pose_meta(pid) or meta


def delete_custom_pose(pose_id: str) -> bool:
    safe_id = Path(pose_id).name
    pdir = CUSTOM_DIR / safe_id
    if not pdir.is_dir():
        return False
    for f in pdir.rglob("*"):
        if f.is_file():
            f.unlink()
    pdir.rmdir()
    return True
