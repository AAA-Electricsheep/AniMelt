from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import packbits as _packbits
from PIL import Image
from psd_tools import PSDImage
import pytoshop
import pytoshop.codecs as _pytoshop_codecs
from pytoshop.enums import BlendMode, ChannelId, ColorMode, Compression
from pytoshop.user import nested_layers

# pytoshop.codecs attempts a relative import of an optional compiled packbits module.
# Inject the standalone packbits package so Compression.rle works on all Python builds.
if not hasattr(_pytoshop_codecs, "packbits"):
    _pytoshop_codecs.packbits = _packbits

THUMB_MAX_SIDE = 160


@dataclass
class PsdLayerSpec:
    name: str
    image: np.ndarray  # HxWx4 uint8 RGBA (or HxWx3 uint8 RGB, treated as opaque)
    blend_mode: Literal["normal", "multiply"] = "normal"
    opacity: int = 255
    visible: bool = True
    trim_transparent: bool = True


def _encode_thumb_b64(im: Image.Image, max_side: int = THUMB_MAX_SIDE) -> str:
    w, h = im.size
    if w <= 0 or h <= 0:
        return ""
    thumb = im.copy()
    if max(w, h) > max_side:
        thumb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    thumb.convert("RGBA").save(buf, format="PNG", compress_level=6)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _iter_selectable_layers(psd: PSDImage):
    """Yield selectable layers in bottom-to-top order (including top-level groups)."""
    out = []
    for layer in psd:
        out.append(layer)
        if layer.is_group():
            for child in layer:
                if not child.is_group():
                    out.append(child)
    return out


def _paste_rgba_clipped(
    canvas: Image.Image, src: Image.Image, left: int, top: int
) -> bool:
    """Alpha-composite `src` onto `canvas` safely even when left/top are negative or out of bounds."""
    cw, ch = canvas.size
    sw, sh = src.size
    if sw <= 0 or sh <= 0:
        return False
    # Intersect [left, top, left+sw, top+sh] with [0, 0, cw, ch]
    x0 = max(0, left)
    y0 = max(0, top)
    x1 = min(cw, left + sw)
    y1 = min(ch, top + sh)
    if x1 <= x0 or y1 <= y0:
        return False
    sx0 = x0 - left
    sy0 = y0 - top
    sx1 = sx0 + (x1 - x0)
    sy1 = sy0 + (y1 - y0)
    crop = src.crop((sx0, sy0, sx1, sy1))
    canvas.alpha_composite(crop, dest=(x0, y0))
    return True


def inspect_psd(psd_path: Path) -> dict:
    """Inspect a .psd file and return canvas size + layer metadata & thumbnails."""
    psd = PSDImage.open(str(psd_path))
    cw, ch = int(psd.width), int(psd.height)
    items = _iter_selectable_layers(psd)

    layers_info = []
    for idx, layer in enumerate(items):
        left, top, right, bottom = layer.bbox
        lw = max(0, int(right - left))
        lh = max(0, int(bottom - top))
        is_group = bool(layer.is_group())
        is_clip = bool(getattr(layer, "clipping", False))
        thumb_b64 = ""
        if lw > 0 and lh > 0:
            try:
                pil_layer = layer.composite()
                if pil_layer is not None:
                    thumb_b64 = _encode_thumb_b64(pil_layer)
            except Exception:
                thumb_b64 = ""

        layers_info.append(
            {
                "index": idx,
                "name": str(layer.name or f"Layer {idx + 1}").rstrip("\x00"),
                "visible": bool(layer.visible),
                "left": int(left),
                "top": int(top),
                "width": lw,
                "height": lh,
                "opacity": int(getattr(layer, "opacity", 255)),
                "kind": str(getattr(layer, "kind", "pixel")),
                "is_group": is_group,
                "clipping": is_clip,
                "thumbnail": thumb_b64,
            }
        )

    # Return top-to-bottom order for UI (matches Photoshop Layers panel)
    layers_info.reverse()
    return {
        "width": cw,
        "height": ch,
        "layer_count": len(layers_info),
        "layers": layers_info,
    }


def extract_psd_import(
    psd_path: Path,
    char_layer_index: Optional[int],
    bg_mode: Literal["none", "layer", "merged_others"] = "merged_others",
    bg_layer_index: Optional[int] = None,
) -> dict:
    """Extract selected character layer and/or background from a .psd file.

    Returns dict containing:
      - canvas_width, canvas_height
      - char_img: PIL RGBA or None
      - transform: {cx, cy, scale} normalized to canvas (if char_img present)
      - bg_img: PIL RGB or None
    """
    psd = PSDImage.open(str(psd_path))
    cw, ch = max(1, int(psd.width)), max(1, int(psd.height))
    items = _iter_selectable_layers(psd)

    char_img: Optional[Image.Image] = None
    transform: Optional[dict] = None
    char_layer = None

    if char_layer_index is not None:
        if char_layer_index < 0 or char_layer_index >= len(items):
            raise ValueError(f"无效的角色图层索引: {char_layer_index}")
        char_layer = items[char_layer_index]
        left, top, right, bottom = char_layer.bbox
        lw = max(0, int(right - left))
        lh = max(0, int(bottom - top))
        if lw <= 0 or lh <= 0:
            raise ValueError("所选角色图层为空（尺寸为 0，可能是调整图层）")

        comp = char_layer.composite()
        if comp is None:
            raise ValueError("无法读取所选角色图层像素")
        char_img = comp.convert("RGBA")

        # Preserve original PSD placement relative to canvas
        cx = (left + right) * 0.5 / float(cw)
        cy = (top + bottom) * 0.5 / float(ch)
        scale = lh / float(ch)
        transform = {
            "cx": round(float(np.clip(cx, -0.5, 1.5)), 5),
            "cy": round(float(np.clip(cy, -0.5, 1.5)), 5),
            "scale": round(float(np.clip(scale, 0.05, 3.0)), 5),
            "rotation": 0.0,
            "flip_x": False,
        }

    # Build exclusion set: selected layer + its descendants (if group) + clipping layers attached above it
    excluded_ids: set[int] = set()
    if char_layer is not None:
        excluded_ids.add(id(char_layer))
        if char_layer.is_group():
            for child in char_layer:
                excluded_ids.add(id(child))
        else:
            # Exclude contiguous clipping layers directly above the selected base layer in its container
            parent = getattr(char_layer, "parent", psd)
            if parent is not None:
                siblings = list(parent)
                if char_layer in siblings:
                    pos = siblings.index(char_layer)
                    for sib in siblings[pos + 1 :]:
                        if getattr(sib, "clipping", False):
                            excluded_ids.add(id(sib))
                        else:
                            break

    bg_img: Optional[Image.Image] = None
    if bg_mode == "layer":
        if bg_layer_index is None or bg_layer_index < 0 or bg_layer_index >= len(items):
            raise ValueError("请选择有效的背景图层")
        bg_layer = items[bg_layer_index]
        canvas = Image.new("RGBA", (cw, ch), (255, 255, 255, 255))
        comp = bg_layer.composite()
        if comp is not None:
            left, top, _, _ = bg_layer.bbox
            _paste_rgba_clipped(canvas, comp.convert("RGBA"), int(left), int(top))
        bg_img = canvas.convert("RGB")
    elif bg_mode == "merged_others":
        # Composite top-level layers (skipping selected group/layer & its clipping masks)
        canvas = Image.new("RGBA", (cw, ch), (255, 255, 255, 255))
        any_drawn = False

        def _draw_layer(layer) -> None:
            nonlocal any_drawn
            if id(layer) in excluded_ids or not layer.visible:
                return
            if layer.is_group():
                # If nothing inside this group is excluded, composite the group as a unit
                has_excluded = any(id(ch_l) in excluded_ids for ch_l in layer)
                if not has_excluded:
                    left, top, right, bottom = layer.bbox
                    if right <= left or bottom <= top:
                        return
                    try:
                        comp = layer.composite()
                        if comp is not None:
                            if _paste_rgba_clipped(canvas, comp.convert("RGBA"), int(left), int(top)):
                                any_drawn = True
                    except Exception:
                        pass
                else:
                    for ch_l in layer:
                        _draw_layer(ch_l)
                return
            left, top, right, bottom = layer.bbox
            if right <= left or bottom <= top:
                return
            try:
                comp = layer.composite()
                if comp is None:
                    return
                comp_rgba = comp.convert("RGBA")
                op = int(getattr(layer, "opacity", 255))
                if op < 255:
                    a = comp_rgba.getchannel("A")
                    a = a.point(lambda v: int(v * (op / 255.0)))
                    comp_rgba.putalpha(a)
                if _paste_rgba_clipped(canvas, comp_rgba, int(left), int(top)):
                    any_drawn = True
            except Exception:
                return

        for top_layer in psd:
            _draw_layer(top_layer)

        if any_drawn:
            bg_img = canvas.convert("RGB")
        else:
            try:
                comp_all = psd.composite()
                if comp_all is not None:
                    bg_img = comp_all.convert("RGB")
            except Exception:
                bg_img = None

    return {
        "canvas_width": cw,
        "canvas_height": ch,
        "char_img": char_img,
        "transform": transform,
        "bg_img": bg_img,
    }


def _to_rgba_u8(arr: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        rgb = np.stack([arr, arr, arr], axis=-1)
        a = np.full((arr.shape[0], arr.shape[1], 1), 255, dtype=np.uint8)
        arr = np.concatenate([rgb, a], axis=-1)
    elif arr.shape[2] == 3:
        a = np.full((arr.shape[0], arr.shape[1], 1), 255, dtype=np.uint8)
        arr = np.concatenate([arr, a], axis=-1)
    if arr.shape[0] != target_h or arr.shape[1] != target_w:
        im = Image.fromarray(arr, mode="RGBA").resize(
            (target_w, target_h), Image.Resampling.BILINEAR
        )
        arr = np.array(im, dtype=np.uint8)
    return arr


def _trim_rgba(arr: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Crop RGBA array to tight non-transparent bounding box to keep PSD files small."""
    a = arr[..., 3]
    ys, xs = np.where(a > 0)
    if ys.size == 0:
        return arr[:1, :1], 0, 0
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    return arr[y0:y1, x0:x1], x0, y0


def export_layered_psd(
    out_path: Path,
    width: int,
    height: int,
    layers: list[PsdLayerSpec],
) -> Path:
    """Write a standard 8-bit RGBA layered .psd file via pytoshop.

    `layers` is ordered bottom-to-top (index 0 = bottommost layer in Photoshop).
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    psd_layers = []

    for spec in layers:
        rgba = _to_rgba_u8(spec.image, width, height)
        if spec.trim_transparent:
            rgba, left, top = _trim_rgba(rgba)
        else:
            left, top = 0, 0

        lh, lw = int(rgba.shape[0]), int(rgba.shape[1])
        if lh <= 0 or lw <= 0:
            continue

        # pytoshop expects bottom-to-top layer list? Actually nested_layers uses top-to-bottom!
        channels = {
            ChannelId.red: np.ascontiguousarray(rgba[..., 0]),
            ChannelId.green: np.ascontiguousarray(rgba[..., 1]),
            ChannelId.blue: np.ascontiguousarray(rgba[..., 2]),
            ChannelId.transparency: np.ascontiguousarray(rgba[..., 3]),
        }
        blend = (
            BlendMode.multiply
            if spec.blend_mode == "multiply"
            else BlendMode.normal
        )
        psd_layer = nested_layers.Image(
            name=spec.name,
            visible=bool(spec.visible),
            opacity=int(np.clip(spec.opacity, 0, 255)),
            group_id=0,
            blend_mode=blend,
            top=top,
            left=left,
            bottom=top + lh,
            right=left + lw,
            channels=channels,
            color_mode=ColorMode.rgb,
        )
        psd_layers.append(psd_layer)

    # nested_layers_to_psd expects top-to-bottom order
    psd_layers.reverse()

    psd = nested_layers.nested_layers_to_psd(
        psd_layers,
        color_mode=ColorMode.rgb,
        depth=8,
        size=(width, height),
        compression=Compression.rle,
    )
    with open(out_path, "wb") as f:
        psd.write(f)
    return out_path
