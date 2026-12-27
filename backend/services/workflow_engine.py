from __future__ import annotations

import copy
import json
import re
import struct
import uuid
from pathlib import Path
from typing import Any, Optional

from backend.config import AppConfig, WORKFLOWS_DIR
from backend.models import GenerationParams

BUILTIN_WORKFLOW_ID = "builtin_anima_kurisu"
TURBO_LORA_NAME = "anima-turbo-lora-v0.2.safetensors"

SLOT_PATTERN = re.compile(r"\[(?:animelt|2d3d):([a-z0-9_]+)\]", flags=re.IGNORECASE)

SUPPORTED_SLOTS = (
    "positive",
    "negative",
    "face_positive",
    "hand_positive",
    "size",
    "seed",
    "unet",
    "lora_1",
    "lora_2",
    "lora_3",
    "pose_image",
    "depth_image",
    "save",
)


def _node_title(node: dict[str, Any]) -> str:
    meta = node.get("_meta")
    if isinstance(meta, dict):
        t = meta.get("title")
        if isinstance(t, str):
            return t
    return ""


def _follow_link_node_id(value: Any) -> Optional[str]:
    if isinstance(value, list) and len(value) >= 1 and isinstance(value[0], (str, int)):
        return str(value[0])
    return None


def resolve_workflow_slot_map(api_graph: dict[str, Any]) -> dict[str, list[str]]:
    """
    Resolve slot_name -> [node_ids].
    Priority 1: Explicit [animelt:*] tags in _meta.title.
    Priority 2: Automatic graph topology inference for vanilla ComfyUI Export (API) JSONs.
    """
    slot_map: dict[str, list[str]] = {}

    def _add(slot: str, nid: str) -> None:
        arr = slot_map.setdefault(slot, [])
        if nid not in arr:
            arr.append(nid)

    # 1. Explicit [animelt:*] tags
    for nid, node in api_graph.items():
        if not isinstance(node, dict):
            continue
        title = _node_title(node)
        for m in SLOT_PATTERN.finditer(title):
            _add(m.group(1).lower(), str(nid))

    # 2. Automatic topology fallback for unmarked slots
    main_pos_ids: set[str] = set(slot_map.get("positive", []))

    # UNET / Checkpoint
    if "unet" not in slot_map:
        for nid, node in api_graph.items():
            if not isinstance(node, dict):
                continue
            if node.get("class_type") in ("UNETLoader", "CheckpointLoaderSimple"):
                _add("unet", str(nid))
                break

    # KSampler -> seed, positive, negative, size
    for nid, node in api_graph.items():
        if not isinstance(node, dict):
            continue
        ctype = node.get("class_type", "")
        inputs = node.get("inputs") or {}
        if ctype in ("KSampler", "KSamplerAdvanced"):
            if "seed" not in slot_map:
                _add("seed", str(nid))
            if "positive" not in slot_map:
                pos_id = _follow_link_node_id(inputs.get("positive"))
                if pos_id and pos_id in api_graph:
                    _add("positive", pos_id)
                    main_pos_ids.add(pos_id)
            if "negative" not in slot_map:
                neg_id = _follow_link_node_id(inputs.get("negative"))
                if neg_id and neg_id in api_graph:
                    _add("negative", neg_id)
            if "size" not in slot_map:
                lat_id = _follow_link_node_id(inputs.get("latent_image"))
                if lat_id and lat_id in api_graph:
                    lat_node = api_graph[lat_id]
                    if isinstance(lat_node, dict) and "width" in (lat_node.get("inputs") or {}):
                        _add("size", lat_id)

    # FaceDetailer -> face_positive / hand_positive & secondary seed
    for nid, node in api_graph.items():
        if not isinstance(node, dict) or node.get("class_type") != "FaceDetailer":
            continue
        inputs = node.get("inputs") or {}
        title_l = _node_title(node).lower()
        det_id = _follow_link_node_id(inputs.get("bbox_detector"))
        det_model = ""
        if det_id and isinstance(api_graph.get(det_id), dict):
            det_model = str((api_graph[det_id].get("inputs") or {}).get("model_name", "")).lower()

        is_hand = "hand" in det_model or "手" in title_l or "hand" in title_l
        is_face = (not is_hand) and ("face" in det_model or "脸" in title_l or "面" in title_l or "face" in title_l)

        pos_id = _follow_link_node_id(inputs.get("positive"))
        if is_hand and "hand_positive" not in slot_map and pos_id and pos_id in api_graph and pos_id not in main_pos_ids:
            _add("hand_positive", pos_id)
        elif is_face and "face_positive" not in slot_map and pos_id and pos_id in api_graph and pos_id not in main_pos_ids:
            _add("face_positive", pos_id)

        # Also sync detailer seeds if no explicit [animelt:seed] was set on them
        if "seed" in slot_map and str(nid) not in slot_map["seed"]:
            _add("seed", str(nid))

    # LoRA chain (exclude Turbo LoRA)
    has_explicit_lora = any(k.startswith("lora_") for k in slot_map)
    if not has_explicit_lora:
        lora_nodes: list[str] = []
        for nid, node in sorted(api_graph.items(), key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else 999999):
            if not isinstance(node, dict):
                continue
            if node.get("class_type") in ("LoraLoaderModelOnly", "LoraLoader"):
                lname = str((node.get("inputs") or {}).get("lora_name", ""))
                if lname == TURBO_LORA_NAME:
                    continue
                lora_nodes.append(str(nid))
        for idx, nid in enumerate(lora_nodes):
            _add(f"lora_{idx + 1}", nid)

    # SaveImage -> save
    if "save" not in slot_map:
        for nid, node in api_graph.items():
            if isinstance(node, dict) and node.get("class_type") == "SaveImage":
                _add("save", str(nid))

    return slot_map


def detect_workflow_slots(api_graph: dict[str, Any]) -> list[str]:
    """Return ordered list of controllable slots (explicit [animelt:*] + auto-inferred)."""
    slot_map = resolve_workflow_slot_map(api_graph)
    order = [
        "unet",
        "lora_1",
        "lora_2",
        "lora_3",
        "lora_4",
        "positive",
        "negative",
        "face_positive",
        "hand_positive",
        "size",
        "seed",
        "pose_image",
        "depth_image",
        "save",
    ]
    result = [s for s in order if s in slot_map]
    for s in slot_map:
        if s not in result:
            result.append(s)
    return result


def validate_api_workflow(data: Any) -> tuple[bool, str]:
    """Verify the uploaded JSON is a ComfyUI API-format graph (not UI-export nodes[])."""
    if not isinstance(data, dict) or not data:
        return False, "JSON 必须是非空对象"
    if "nodes" in data and isinstance(data["nodes"], list):
        return (
            False,
            "检测到这是 ComfyUI 普通画布工作流格式，请在 ComfyUI 菜单选择「工作流 → 导出 (API)」后再导入",
        )
    valid_nodes = 0
    for v in data.values():
        if isinstance(v, dict) and isinstance(v.get("class_type"), str) and isinstance(v.get("inputs"), dict):
            valid_nodes += 1
    if valid_nodes == 0:
        return False, "未在 JSON 中找到有效的 ComfyUI API 节点（需要 class_type 与 inputs 字段）"
    return True, ""


def build_builtin_anima_kurisu_api_workflow(
    params: GenerationParams,
    seed: int,
    filename_prefix: str = "animelt_gen",
) -> dict[str, Any]:
    """
    Faithful API-format translation of D:\\2D-generate\\workflows\\anima_kurisu.json.
    Preserves:
      - UNETLoader (1), CLIPLoader qwen_3_06b_base (2), VAELoader qwen_image_vae (3)
      - Dynamic LoRA chain (4, 5, 6...) + optional Turbo LoRA (7)
      - Independent CLIPTextEncode nodes: Main Positive (8), Negative (9), Face Positive (20), Hand Positive (21)
      - EmptyLatentImage (10), KSampler (11), VAEDecode (12)
      - FaceDetailer for Face (15+16: guide_size=512, denoise=0.25) and Hand (17+18: guide_size=768, denoise=0.45)
      - Verified Turbo sync params from anima_kurisu.json:
          * High Quality: main 30 steps / CFG 3.5 / dpmpp_2m / beta; detailers 20 steps / CFG 3.5 / dpmpp_2m / beta
          * Turbo:        main 10 steps / CFG 2.0 / dpmpp_2m / beta; detailers 8 steps / CFG 2.0 / dpmpp_2m / beta
      - SaveImage (13)
    """
    unet_name = params.unet_name.strip() or "anima-aesthetic-v1.1.safetensors"

    graph: dict[str, Any] = {
        "1": {
            "class_type": "UNETLoader",
            "_meta": {"title": "[animelt:unet] 底模 Anima"},
            "inputs": {
                "unet_name": unet_name,
                "weight_dtype": "default",
            },
        },
        "2": {
            "class_type": "CLIPLoader",
            "_meta": {"title": "文本编码器：Qwen3 0.6B"},
            "inputs": {
                "clip_name": "qwen_3_06b_base.safetensors",
                "type": "stable_diffusion",
                "device": "default",
            },
        },
        "3": {
            "class_type": "VAELoader",
            "_meta": {"title": "VAE：Qwen Image"},
            "inputs": {
                "vae_name": "qwen_image_vae.safetensors",
            },
        },
    }

    # Dynamic LoRA chain starting from node "1"
    current_model: list[Any] = ["1", 0]
    lora_nid = 40
    for idx, lora in enumerate(params.loras):
        if not lora.enabled or lora.strength <= 0.0:
            continue
        if lora.name == TURBO_LORA_NAME:
            continue
        nid = str(lora_nid)
        lora_nid += 1
        graph[nid] = {
            "class_type": "LoraLoaderModelOnly",
            "_meta": {"title": f"[animelt:lora_{idx + 1}] LoRA: {lora.name}"},
            "inputs": {
                "model": current_model,
                "lora_name": lora.name,
                "strength_model": float(lora.strength),
            },
        }
        current_model = [nid, 0]

    # Strict Turbo synchronization matching anima_kurisu.json MarkdownNote
    if params.turbo_enabled:
        graph["7"] = {
            "class_type": "LoraLoaderModelOnly",
            "_meta": {"title": "加速 LoRA：Turbo"},
            "inputs": {
                "model": current_model,
                "lora_name": TURBO_LORA_NAME,
                "strength_model": 1.0,
            },
        }
        current_model = ["7", 0]
        main_steps, main_cfg, main_sampler, main_sched = 10, 2.0, "dpmpp_2m", "beta"
        det_steps, det_cfg, det_sampler, det_sched = 8, 2.0, "dpmpp_2m", "beta"
    else:
        main_steps, main_cfg, main_sampler, main_sched = 30, 3.5, "dpmpp_2m", "beta"
        det_steps, det_cfg, det_sampler, det_sched = 20, 3.5, "dpmpp_2m", "beta"

    pos_text = params.positive_prompt.strip()
    neg_text = params.negative_prompt.strip()
    face_pos_text = (params.face_positive_prompt or "").strip() or pos_text
    hand_pos_text = (params.hand_positive_prompt or "").strip() or pos_text

    graph["8"] = {
        "class_type": "CLIPTextEncode",
        "_meta": {"title": "[animelt:positive] 主正面提示词"},
        "inputs": {"text": pos_text, "clip": ["2", 0]},
    }
    graph["9"] = {
        "class_type": "CLIPTextEncode",
        "_meta": {"title": "[animelt:negative] 负面提示词"},
        "inputs": {"text": neg_text, "clip": ["2", 0]},
    }
    graph["20"] = {
        "class_type": "CLIPTextEncode",
        "_meta": {"title": "[animelt:face_positive] 人脸精修专用正面词"},
        "inputs": {"text": face_pos_text, "clip": ["2", 0]},
    }
    graph["21"] = {
        "class_type": "CLIPTextEncode",
        "_meta": {"title": "[animelt:hand_positive] 手部精修专用正面词"},
        "inputs": {"text": hand_pos_text, "clip": ["2", 0]},
    }

    w = max(512, (int(params.width) // 64) * 64)
    h = max(512, (int(params.height) // 64) * 64)
    graph["10"] = {
        "class_type": "EmptyLatentImage",
        "_meta": {"title": "[animelt:size] 画布尺寸"},
        "inputs": {"width": w, "height": h, "batch_size": 1},
    }
    graph["11"] = {
        "class_type": "KSampler",
        "_meta": {"title": "[animelt:seed] 主采样器 KSampler"},
        "inputs": {
            "model": current_model,
            "seed": int(seed),
            "steps": main_steps,
            "cfg": main_cfg,
            "sampler_name": main_sampler,
            "scheduler": main_sched,
            "positive": ["8", 0],
            "negative": ["9", 0],
            "latent_image": ["10", 0],
            "denoise": 1.0,
        },
    }
    graph["12"] = {
        "class_type": "VAEDecode",
        "_meta": {"title": "VAE 解码"},
        "inputs": {"samples": ["11", 0], "vae": ["3", 0]},
    }

    current_image: list[Any] = ["12", 0]

    if params.enable_face_detailer:
        graph["15"] = {
            "class_type": "UltralyticsDetectorProvider",
            "_meta": {"title": "人脸检测 face_yolov8m"},
            "inputs": {"model_name": "bbox/face_yolov8m.pt"},
        }
        graph["16"] = {
            "class_type": "FaceDetailer",
            "_meta": {"title": "人脸细节精修 FaceDetailer"},
            "inputs": {
                "image": current_image,
                "model": current_model,
                "clip": ["2", 0],
                "vae": ["3", 0],
                "guide_size": 512,
                "guide_size_for": True,
                "max_size": 1024,
                "seed": int(seed) + 101,
                "steps": det_steps,
                "cfg": det_cfg,
                "sampler_name": det_sampler,
                "scheduler": det_sched,
                "positive": ["20", 0],
                "negative": ["9", 0],
                "denoise": float(params.face_denoise),
                "feather": 5,
                "noise_mask": True,
                "force_inpaint": False,
                "bbox_threshold": 0.5,
                "bbox_dilation": 10,
                "bbox_crop_factor": 3.0,
                "sam_detection_hint": "center-1",
                "sam_dilation": 0,
                "sam_threshold": 0.93,
                "sam_bbox_expansion": 0,
                "sam_mask_hint_threshold": 0.7,
                "sam_mask_hint_use_negative": "False",
                "drop_size": 10,
                "bbox_detector": ["15", 0],
                "wildcard": "clean crisp lineart",
                "cycle": 1,
                "inpaint_model": False,
                "noise_mask_feather": 20,
                "tiled_encode": False,
                "tiled_decode": False,
            },
        }
        current_image = ["16", 0]

    if params.enable_hand_detailer:
        graph["17"] = {
            "class_type": "UltralyticsDetectorProvider",
            "_meta": {"title": "手部检测 hand_yolov8s"},
            "inputs": {"model_name": "bbox/hand_yolov8s.pt"},
        }
        graph["18"] = {
            "class_type": "FaceDetailer",
            "_meta": {"title": "手部细节精修 FaceDetailer"},
            "inputs": {
                "image": current_image,
                "model": current_model,
                "clip": ["2", 0],
                "vae": ["3", 0],
                "guide_size": 768,
                "guide_size_for": True,
                "max_size": 1024,
                "seed": int(seed) + 202,
                "steps": det_steps,
                "cfg": det_cfg,
                "sampler_name": det_sampler,
                "scheduler": det_sched,
                "positive": ["21", 0],
                "negative": ["9", 0],
                "denoise": float(params.hand_denoise),
                "feather": 5,
                "noise_mask": True,
                "force_inpaint": False,
                "bbox_threshold": 0.4,
                "bbox_dilation": 10,
                "bbox_crop_factor": 3.0,
                "sam_detection_hint": "center-1",
                "sam_dilation": 0,
                "sam_threshold": 0.93,
                "sam_bbox_expansion": 0,
                "sam_mask_hint_threshold": 0.7,
                "sam_mask_hint_use_negative": "False",
                "drop_size": 10,
                "bbox_detector": ["17", 0],
                "wildcard": "detailed hands, five fingers, natural hand anatomy, clean crisp lineart",
                "cycle": 1,
                "inpaint_model": False,
                "noise_mask_feather": 20,
                "tiled_encode": False,
                "tiled_decode": False,
            },
        }
        current_image = ["18", 0]

    graph["13"] = {
        "class_type": "SaveImage",
        "_meta": {"title": "[animelt:save] 保存精修成图"},
        "inputs": {
            "images": current_image,
            "filename_prefix": filename_prefix,
        },
    }
    return graph


def inject_custom_workflow(
    template_graph: dict[str, Any],
    params: GenerationParams,
    seed: int,
    filename_prefix: str = "animelt_gen",
    pose_image_name: Optional[str] = None,
    depth_image_name: Optional[str] = None,
) -> dict[str, Any]:
    """
    Dynamically fill semantic slots in an arbitrary ComfyUI API JSON workflow.
    Supports both explicit [animelt:*] title tags and automatic topology inference.
    All unmarked nodes and parameters pass through untouched.
    """
    graph = copy.deepcopy(template_graph)
    slot_map = resolve_workflow_slot_map(graph)
    w = max(512, (int(params.width) // 64) * 64)
    h = max(512, (int(params.height) // 64) * 64)

    active_loras = [
        l for l in params.loras if l.enabled and l.strength > 0.0 and l.name != TURBO_LORA_NAME
    ]
    seed_offset = 0

    for slot, node_ids in slot_map.items():
        for nid in node_ids:
            node = graph.get(nid)
            if not isinstance(node, dict):
                continue
            inputs = node.get("inputs")
            if not isinstance(inputs, dict):
                continue

            if slot == "positive":
                if "text" in inputs:
                    inputs["text"] = params.positive_prompt.strip()
                elif "prompt" in inputs:
                    inputs["prompt"] = params.positive_prompt.strip()
            elif slot == "negative":
                if "text" in inputs:
                    inputs["text"] = params.negative_prompt.strip()
                elif "prompt" in inputs:
                    inputs["prompt"] = params.negative_prompt.strip()
            elif slot == "face_positive":
                val = (params.face_positive_prompt or "").strip() or params.positive_prompt.strip()
                if "text" in inputs:
                    inputs["text"] = val
            elif slot == "hand_positive":
                val = (params.hand_positive_prompt or "").strip() or params.positive_prompt.strip()
                if "text" in inputs:
                    inputs["text"] = val
            elif slot == "size":
                if "width" in inputs:
                    inputs["width"] = w
                if "height" in inputs:
                    inputs["height"] = h
            elif slot == "seed":
                s_val = int(seed) + seed_offset
                seed_offset += 101
                if "seed" in inputs:
                    inputs["seed"] = s_val
                elif "noise_seed" in inputs:
                    inputs["noise_seed"] = s_val
            elif slot == "pose_image" and pose_image_name:
                if "image" in inputs:
                    inputs["image"] = pose_image_name
            elif slot == "depth_image" and depth_image_name:
                if "image" in inputs:
                    inputs["image"] = depth_image_name
            elif slot == "save":
                if "filename_prefix" in inputs:
                    inputs["filename_prefix"] = filename_prefix

    return graph


GENERIC_LORA_STOP_TAGS = {
    "1girl", "1boy", "solo", "female", "male", "looking at viewer",
    "simple background", "white background", "grey background", "upper body",
    "full body", "standing", "smile", "open mouth", "blush", "long hair",
    "short hair", "highres", "absurdres", "masterpiece", "best quality",
}
AT_TRIGGER_RE = re.compile(r"@[a-zA-Z0-9_\-]{2,32}")


def _read_safetensors_trigger_words(file_path: Path) -> list[str]:
    """Read only explicit trigger_word / @style tags from .safetensors JSON header (zero noisy dataset tags)."""
    try:
        if not file_path.is_file():
            return []
        with file_path.open("rb") as f:
            raw_len = f.read(8)
            if len(raw_len) < 8:
                return []
            header_len = struct.unpack("<Q", raw_len)[0]
            if header_len <= 0 or header_len > 8 * 1024 * 1024:
                return []
            header_bytes = f.read(header_len)
        header = json.loads(header_bytes.decode("utf-8", errors="ignore"))
        meta = header.get("__metadata__")
        if not isinstance(meta, dict):
            return []

        found: list[str] = []
        seen: set[str] = set()

        def _collect_trigger(raw: Any) -> None:
            if raw is None:
                return
            if isinstance(raw, list):
                for item in raw:
                    _collect_trigger(item)
                return
            if isinstance(raw, str):
                s = raw.strip()
                if not s:
                    return
                if (s.startswith("[") and s.endswith("]")) or (s.startswith('"') and s.endswith('"')):
                    try:
                        parsed = json.loads(s)
                        if isinstance(parsed, (list, str)):
                            _collect_trigger(parsed)
                            return
                    except Exception:
                        pass
                for part in s.split(","):
                    t = part.strip().strip("[]\"' ")
                    if t and t.lower() not in seen:
                        seen.add(t.lower())
                        found.append(t)

        for key in ("modelspec.trigger_word", "trigger_word", "trigger_words", "activation text"):
            _collect_trigger(meta.get(key))

        # Also check ss_tag_frequency ONLY for explicit @style triggers
        freq_raw = meta.get("ss_tag_frequency")
        if isinstance(freq_raw, str):
            for m in AT_TRIGGER_RE.findall(freq_raw):
                if m.lower() not in seen:
                    seen.add(m.lower())
                    found.append(m)
        return found
    except Exception:
        return []


def _find_lora_file(cfg: Optional[AppConfig], lora_name: str) -> Optional[Path]:
    if not cfg or not lora_name:
        return None
    for base in (
        Path(cfg.comfyui_dir) / "ComfyUI" / "models" / "loras",
        Path(cfg.comfyui_dir) / "models" / "loras",
    ):
        cand = base / lora_name
        if cand.is_file():
            return cand
    return None


def extract_workflow_prompt_context(
    workflow_id: str,
    cfg: Optional[AppConfig] = None,
) -> dict[str, Any]:
    """
    Generic, zero-hardcoding trigger & style extraction from any ComfyUI API workflow:
      1. Extracts @style triggers from the workflow's original positive prompt & node titles.
      2. Reads active LoRA .safetensors headers (ss_tag_frequency) for top training trigger hints.
      3. Returns the original positive prompt prefix as a style reference for VLM.
    """
    empty: dict[str, Any] = {
        "style_triggers": [],
        "lora_meta_hints": [],
        "template_positive_prefix": "",
    }
    wf_id = (workflow_id or "").strip()
    if not wf_id:
        templates = list_workflow_templates()
        if templates:
            wf_id = templates[0]["id"]
        else:
            return empty
    safe_id = Path(wf_id).name
    wf_path = WORKFLOWS_DIR / f"{safe_id}.json"
    if not wf_path.exists():
        return empty
    try:
        graph = json.loads(wf_path.read_text(encoding="utf-8"))
    except Exception:
        return empty

    slot_map = resolve_workflow_slot_map(graph)
    style_triggers: list[str] = []
    seen_style: set[str] = set()

    def _add_style(tag: str) -> None:
        tl = tag.lower()
        if tl not in seen_style:
            seen_style.add(tl)
            style_triggers.append(tag)

    # 1. Read original positive prompt prefix & @triggers
    template_pos_prefix = ""
    for nid in slot_map.get("positive", []):
        node = graph.get(nid)
        if isinstance(node, dict):
            txt = str((node.get("inputs") or {}).get("text", "")).strip()
            if txt:
                if not template_pos_prefix:
                    template_pos_prefix = " ".join(txt.split())[:140]
                for m in AT_TRIGGER_RE.findall(txt):
                    _add_style(m)

    # 2. Scan active LoRA nodes: titles for @triggers + .safetensors header metadata
    lora_meta_hints: list[str] = []
    seen_hint: set[str] = set()
    for node in graph.values():
        if not isinstance(node, dict):
            continue
        if node.get("class_type") not in ("LoraLoaderModelOnly", "LoraLoader"):
            continue
        inputs = node.get("inputs") or {}
        if float(inputs.get("strength_model", 1.0)) <= 0.0:
            continue
        for m in AT_TRIGGER_RE.findall(_node_title(node)):
            _add_style(m)
        lname = str(inputs.get("lora_name", ""))
        lpath = _find_lora_file(cfg, lname)
        if lpath:
            for tag in _read_safetensors_trigger_words(lpath):
                if tag.startswith("@"):
                    _add_style(tag)
                elif tag.lower() not in seen_hint:
                    seen_hint.add(tag.lower())
                    lora_meta_hints.append(tag)

    return {
        "style_triggers": style_triggers,
        "lora_meta_hints": lora_meta_hints,
        "template_positive_prefix": template_pos_prefix,
    }


def list_workflow_templates(cfg: Optional[AppConfig] = None) -> list[dict[str, Any]]:
    WORKFLOWS_DIR.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []

    for meta_path in sorted(WORKFLOWS_DIR.glob("*.meta.json")):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            wf_id = meta["id"]
            if (WORKFLOWS_DIR / f"{wf_id}.json").exists():
                ctx = extract_workflow_prompt_context(wf_id, cfg)
                triggers: list[str] = []
                seen_t: set[str] = set()
                for t in list(ctx.get("style_triggers") or []) + list(ctx.get("lora_meta_hints") or []):
                    tl = t.lower()
                    if tl not in seen_t:
                        seen_t.add(tl)
                        triggers.append(t)
                prefix = str(ctx.get("template_positive_prefix") or "").strip()
                items.append(
                    {
                        "id": wf_id,
                        "name": meta.get("name", wf_id),
                        "description": meta.get("description", "自定义 ComfyUI API 工作流"),
                        "builtin": False,
                        "slots": meta.get("slots", []),
                        "triggers": triggers,
                        "prompt_prefix": prefix[:80],
                    }
                )
        except Exception:
            continue
    return items


def save_custom_workflow(name: str, raw_json_text: str) -> dict[str, Any]:
    WORKFLOWS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        parsed = json.loads(raw_json_text)
    except json.JSONDecodeError as e:
        raise ValueError(f"JSON 解析失败: {e}") from e

    ok, err = validate_api_workflow(parsed)
    if not ok:
        raise ValueError(err)

    slots = detect_workflow_slots(parsed)
    wf_id = f"wf_{uuid.uuid4().hex[:8]}"
    (WORKFLOWS_DIR / f"{wf_id}.json").write_text(
        json.dumps(parsed, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    meta = {
        "id": wf_id,
        "name": (name or "自定义 API 工作流").strip()[:48],
        "description": f"识别到 {len(slots)} 个槽位" if slots else "纯透传 API 工作流（未标注 [animelt:*] 槽位）",
        "builtin": False,
        "slots": slots,
    }
    (WORKFLOWS_DIR / f"{wf_id}.meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return meta


def delete_custom_workflow(wf_id: str) -> bool:
    safe_id = Path(wf_id).name
    if safe_id == BUILTIN_WORKFLOW_ID:
        return False
    removed = False
    for suffix in (".json", ".meta.json"):
        p = WORKFLOWS_DIR / f"{safe_id}{suffix}"
        if p.exists():
            p.unlink()
            removed = True
    return removed


def build_execution_graph(
    params: GenerationParams,
    seed: int,
    filename_prefix: str = "animelt_gen",
    pose_image_name: Optional[str] = None,
    depth_image_name: Optional[str] = None,
) -> dict[str, Any]:
    wf_id = (params.workflow_id or "").strip()
    if not wf_id:
        templates = list_workflow_templates()
        if templates:
            wf_id = templates[0]["id"]
        else:
            raise ValueError("请先导入 ComfyUI「导出 (API)」JSON 工作流")

    safe_id = Path(wf_id).name
    wf_path = WORKFLOWS_DIR / f"{safe_id}.json"
    if not wf_path.exists():
        raise ValueError("所选工作流不存在，请重新导入 ComfyUI API JSON")

    template = json.loads(wf_path.read_text(encoding="utf-8"))
    return inject_custom_workflow(
        template_graph=template,
        params=params,
        seed=seed,
        filename_prefix=filename_prefix,
        pose_image_name=pose_image_name,
        depth_image_name=depth_image_name,
    )
