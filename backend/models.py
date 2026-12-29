from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


class BBox(BaseModel):
    x: float = Field(0.3, ge=0.0, le=1.0)
    y: float = Field(0.15, ge=0.0, le=1.0)
    w: float = Field(0.35, gt=0.0, le=1.0)
    h: float = Field(0.75, gt=0.0, le=1.0)


class CharacterTransform(BaseModel):
    cx: float = 0.5
    cy: float = 0.55
    scale: float = 0.65  # Character height as fraction of background height
    rotation: float = 0.0  # Degrees
    flip_x: bool = False
    yaw: float = Field(0.0, ge=-15.0, le=15.0)  # 2.5D horizontal micro-rotation (deg)
    pitch: float = Field(0.0, ge=-12.0, le=12.0)  # 2.5D vertical micro-rotation (deg)


class MattingSettings(BaseModel):
    mode: Literal["auto", "anime", "manga_solid"] = "auto"
    erode_px: float = Field(0.0, ge=0.0, le=3.0)
    decontaminate: bool = True
    remove_islands: bool = True
    model_id: str = "ZhengPeng7/BiRefNet_HR-matting"
    resolution: int = 1536


class FusionSettings(BaseModel):
    enabled: bool = True
    strength: float = Field(0.80, ge=0.0, le=1.0)
    light_mode: Literal["original", "directional", "ai"] = "directional"
    preserve_original_lighting: bool = False
    light_x: float = Field(0.25, ge=0.0, le=1.0)
    light_y: float = Field(0.20, ge=0.0, le=1.0)
    light_z: float = Field(0.25, ge=-0.85, le=1.0)
    light_strength: float = Field(0.75, ge=0.0, le=1.0)
    light_hardness: float = Field(0.35, ge=0.0, le=1.0)
    light_warmth: float = Field(0.0, ge=-1.0, le=1.0)
    self_shadow: float = Field(0.42, ge=0.0, le=1.0)  # 2D screen-space depth self-shadow
    use_dsine_normal: bool = True  # Prefer DSINE high-res surface normals when available
    chroma_protect: float = Field(0.82, ge=0.0, le=1.0)
    light_wrap: float = Field(0.60, ge=0.0, le=1.0)
    shadow_mode: Literal["none", "ground", "wall"] = "none"
    shadow_opacity: float = Field(0.55, ge=0.0, le=1.0)
    depth_occlude_enabled: bool = False
    char_depth_z: float = Field(0.50, ge=0.0, le=1.0)
    ai_relight_enabled: bool = False
    ai_relight_strength: float = Field(0.75, ge=0.0, le=1.0)
    has_ai_relight_cache: bool = False
    noise_match: float = Field(0.35, ge=0.0, le=1.0)
    glass_reflection: float = Field(0.0, ge=0.0, le=1.0)
    dof_blur: float = Field(0.0, ge=0.0, le=1.0)
    bloom_strength: float = Field(0.0, ge=0.0, le=1.0)
    film_preset: Literal[
        "none",
        "jp_airy",
        "shinkai",
        "classic_neg",
        "film_warm",
        "cinestill",
        "wkw_green",
        "retro_ccd",
        "bw_film",
        "overcast_cool",
        "night_neon",
    ] = "none"
    film_strength: float = Field(0.80, ge=0.0, le=1.0)


class ColorGrading(BaseModel):
    exposure: float = Field(0.0, ge=-1.5, le=1.5)
    black_lift: float = Field(0.0, ge=0.0, le=0.25)
    saturation: float = Field(0.0, ge=-1.0, le=1.0)
    temperature: float = Field(0.0, ge=-1.0, le=1.0)
    tint: float = Field(0.0, ge=-1.0, le=1.0)
    blur_px: float = Field(0.0, ge=0.0, le=2.0)


class GlobalEffects(BaseModel):
    grain_strength: float = Field(0.0, ge=0.0, le=1.0)
    vignette_strength: float = Field(0.0, ge=0.0, le=1.0)


class AtmosphereEffects(BaseModel):
    dissolve_enabled: bool = False
    dissolve_direction: Literal["bottom", "left", "right", "top"] = "bottom"
    dissolve_start: float = Field(0.55, ge=0.0, le=0.95)
    dissolve_blur_px: float = Field(18.0, ge=0.0, le=60.0)
    dissolve_ghost_opacity: float = Field(0.45, ge=0.0, le=1.0)
    relight_enabled: bool = False
    relight_direction: Literal["left", "right", "top", "ambient"] = "right"
    relight_strength: float = Field(0.35, ge=0.0, le=1.0)
    relight_color: str = "#ffe0b2"


class SamPoint(BaseModel):
    x: float = Field(..., ge=0.0, le=1.0)
    y: float = Field(..., ge=0.0, le=1.0)
    label: int = Field(1, ge=0, le=1)


class SamPredictRequest(BaseModel):
    points: list[SamPoint]
    mode: Literal["sam", "quick"] = "sam"
    feather_px: float = Field(1.0, ge=0.0, le=3.0)
    commit: bool = True


class UpscaleRequest(BaseModel):
    scale: Literal[2, 4] = 2


class AmbientSample(BaseModel):
    shadow_color: str = "#2b2024"
    rim_color: str = "#ffe7c2"
    suggested_exposure: float = 0.0
    suggested_black_lift: float = 0.03
    suggested_temperature: float = 0.0


class VLMLightingInfo(BaseModel):
    has_directional_light: bool = True
    direction: str = ""
    color_temp: str = ""
    shadow_side: str = ""
    summary: str = ""


class VLMCameraInfo(BaseModel):
    pitch_level: Literal["high", "slight_high", "eye_level", "low"] = "eye_level"
    pitch_deg: float = 0.0
    horizon_y: float = 0.5
    calib_source: str = ""
    angle: str = ""
    height: str = ""
    perspective_tags: str = ""
    summary: str = ""


class VLMAnalysisResult(BaseModel):
    lighting: VLMLightingInfo = Field(default_factory=VLMLightingInfo)
    camera: VLMCameraInfo = Field(default_factory=VLMCameraInfo)
    positive_prompt: str = ""
    negative_prompt: str = ""
    face_positive_prompt: str = ""
    hand_positive_prompt: str = ""
    prompt_style: Literal["clean_backdrop", "dramatic_light"] = "clean_backdrop"
    dark_backdrop: bool = False
    source: Literal["vlm", "local_heuristic"] = "vlm"


class PoseGuideState(BaseModel):
    enabled: bool = False
    pose_id: str = "stand_relaxed"
    cx: float = 0.5
    cy: float = 0.55
    scale: float = 0.65
    rotation: float = 0.0
    flip_x: bool = False
    opacity: float = Field(0.68, ge=0.1, le=1.0)


class LoraItem(BaseModel):
    name: str
    strength: float = Field(0.8, ge=0.0, le=1.5)
    enabled: bool = True


def default_anima_loras() -> list[LoraItem]:
    return [
        LoraItem(name="Kurisu_anima_lora_comfy.safetensors", strength=0.8, enabled=True),
        LoraItem(name="anifr_v2.safetensors", strength=0.55, enabled=True),
        LoraItem(name="anima-pulse-v1.safetensors", strength=0.2, enabled=False),
    ]


class GenerationParams(BaseModel):
    provider: Literal["comfyui", "cloud"] = "comfyui"
    workflow_id: str = ""
    unet_name: str = "anima-aesthetic-v1.1.safetensors"
    prompt_style: Literal["clean_backdrop", "dramatic_light"] = "clean_backdrop"
    positive_prompt: str = ""
    negative_prompt: str = ""
    face_positive_prompt: str = ""
    hand_positive_prompt: str = ""
    width: int = Field(832, ge=512, le=2048)
    height: int = Field(1216, ge=512, le=2048)
    batch_count: int = Field(2, ge=1, le=4)
    seed: int = -1
    turbo_enabled: bool = False
    enable_face_detailer: bool = True
    enable_hand_detailer: bool = True
    face_denoise: float = Field(0.25, ge=0.05, le=0.8)
    hand_denoise: float = Field(0.45, ge=0.05, le=0.8)
    loras: list[LoraItem] = Field(default_factory=default_anima_loras)
    use_pose_control: bool = False
    use_depth_control: bool = False
    camera_pitch: Literal["auto", "high", "slight_high", "eye_level", "low"] = "auto"


class GeneratedCandidate(BaseModel):
    id: str
    filename: str
    rel_path: str
    seed: int
    width: int
    height: int
    created_at: str


class ProjectState(BaseModel):
    id: str
    name: str
    created_at: str
    updated_at: str
    bg_filename: Optional[str] = None
    bg_width: int = 0
    bg_height: int = 0
    preview_width: int = 0
    preview_height: int = 0
    char_filename: Optional[str] = None
    char_width: int = 0
    char_height: int = 0
    has_cutout: bool = False
    has_occlusion_mask: bool = False
    has_paint_shadow: bool = False
    has_paint_rim: bool = False
    has_contact_shadow: bool = False
    intent_text: str = ""
    bbox: Optional[BBox] = None
    pose_guide: PoseGuideState = Field(default_factory=PoseGuideState)
    recommended_gen_size: Optional[str] = None
    transform: CharacterTransform = Field(default_factory=CharacterTransform)
    matting: MattingSettings = Field(default_factory=MattingSettings)
    fusion: FusionSettings = Field(default_factory=FusionSettings)
    color_grading: ColorGrading = Field(default_factory=ColorGrading)
    global_effects: GlobalEffects = Field(default_factory=GlobalEffects)
    atmosphere: AtmosphereEffects = Field(default_factory=AtmosphereEffects)
    ambient_sample: AmbientSample = Field(default_factory=AmbientSample)
    vlm_analysis: Optional[VLMAnalysisResult] = None
    gen_params: GenerationParams = Field(default_factory=GenerationParams)
    candidates: list[GeneratedCandidate] = Field(default_factory=list)
    upscale_factor: int = 1
    cutout_version: int = 0


class ProjectPatch(BaseModel):
    name: Optional[str] = None
    intent_text: Optional[str] = None
    bbox: Optional[BBox] = None
    pose_guide: Optional[PoseGuideState] = None
    transform: Optional[CharacterTransform] = None
    matting: Optional[MattingSettings] = None
    fusion: Optional[FusionSettings] = None
    color_grading: Optional[ColorGrading] = None
    global_effects: Optional[GlobalEffects] = None
    atmosphere: Optional[AtmosphereEffects] = None
    ambient_sample: Optional[AmbientSample] = None
    vlm_analysis: Optional[VLMAnalysisResult] = None
    gen_params: Optional[GenerationParams] = None


class FusionPreviewRequest(BaseModel):
    fusion: Optional[FusionSettings] = None
    transform: Optional[CharacterTransform] = None
    global_effects: Optional[GlobalEffects] = None


class VLMAnalyzeRequest(BaseModel):
    intent_text: str = ""
    prompt_style: Literal["clean_backdrop", "dramatic_light"] = "clean_backdrop"
    pose_prompt_hint: str = ""
    camera_pitch: Literal["auto", "high", "slight_high", "eye_level", "low"] = "auto"
    use_local_fallback: bool = False


class MagicWandRequest(BaseModel):
    x: float = Field(..., ge=0.0, le=1.0)
    y: float = Field(..., ge=0.0, le=1.0)
    tolerance: int = Field(24, ge=1, le=120)
    expand_px: int = Field(1, ge=0, le=4)


class ExportRequest(BaseModel):
    mode: Literal["aligned", "original"] = "aligned"
    max_side: int = Field(3500, ge=512, le=12000)
    format: Literal["png", "jpeg"] = "png"
    quality: int = Field(95, ge=50, le=100)


class PsdImportRequest(BaseModel):
    psd_token: str
    char_layer_index: Optional[int] = None
    bg_mode: Literal["none", "layer", "merged_others"] = "merged_others"
    bg_layer_index: Optional[int] = None
    auto_matting: bool = True


class PsdExportRequest(BaseModel):
    mode: Literal["aligned", "original", "cutout_only"] = "aligned"
    max_side: int = Field(4096, ge=512, le=12000)
    include_bg: bool = True
    include_shadow: bool = True
    include_fused_char: bool = True
    include_raw_char: bool = False
    include_depth: bool = False
