export interface BBox {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface CharacterTransform {
  cx: number;
  cy: number;
  scale: number;
  rotation: number;
  flip_x: boolean;
  yaw?: number;
  pitch?: number;
}

export interface MattingSettings {
  mode?: "auto" | "anime" | "manga_solid";
  erode_px: number;
  decontaminate: boolean;
  remove_islands: boolean;
  model_id: string;
  resolution: number;
}

export type LightMode = "original" | "directional" | "ai";

export type FilmPreset =
  | "none"
  | "jp_airy"
  | "shinkai"
  | "classic_neg"
  | "film_warm"
  | "cinestill"
  | "wkw_green"
  | "retro_ccd"
  | "bw_film"
  | "overcast_cool"
  | "night_neon";

export interface FusionSettings {
  enabled: boolean;
  strength: number;
  light_mode?: LightMode;
  preserve_original_lighting?: boolean;
  light_x: number;
  light_y: number;
  light_z?: number;
  light_strength: number;
  light_hardness?: number;
  light_warmth?: number;
  self_shadow?: number;
  use_dsine_normal?: boolean;
  chroma_protect: number;
  light_wrap: number;
  shadow_mode: "none" | "ground" | "wall";
  shadow_opacity: number;
  depth_occlude_enabled: boolean;
  char_depth_z: number;
  ai_relight_enabled: boolean;
  ai_relight_strength: number;
  has_ai_relight_cache: boolean;
  noise_match: number;
  glass_reflection?: number;
  dof_blur?: number;
  bloom_strength?: number;
  film_preset?: FilmPreset;
  film_strength?: number;
}

export interface ColorGrading {
  exposure: number;
  black_lift: number;
  saturation: number;
  temperature: number;
  tint: number;
  blur_px: number;
}

export interface GlobalEffects {
  grain_strength: number;
  vignette_strength: number;
}

export interface AtmosphereEffects {
  dissolve_enabled: boolean;
  dissolve_direction: "bottom" | "left" | "right" | "top";
  dissolve_start: number;
  dissolve_blur_px: number;
  dissolve_ghost_opacity: number;
  relight_enabled: boolean;
  relight_direction: "left" | "right" | "top" | "ambient";
  relight_strength: number;
  relight_color: string;
}

export interface SamPoint {
  x: number;
  y: number;
  label: 0 | 1;
}

export interface AmbientSample {
  shadow_color: string;
  rim_color: string;
  suggested_exposure: number;
  suggested_black_lift: number;
  suggested_temperature: number;
}

export interface VLMLightingInfo {
  direction: string;
  color_temp: string;
  shadow_side: string;
  summary: string;
}

export type CameraPitchOption = "auto" | "high" | "slight_high" | "eye_level" | "low";

export interface VLMCameraInfo {
  pitch_level?: "high" | "slight_high" | "eye_level" | "low";
  pitch_deg?: number;
  horizon_y?: number;
  calib_source?: string;
  angle: string;
  height: string;
  perspective_tags: string;
  summary: string;
}

export type PromptStyle = "clean_backdrop" | "dramatic_light";

export interface VLMAnalysisResult {
  lighting: VLMLightingInfo;
  camera: VLMCameraInfo;
  positive_prompt: string;
  negative_prompt: string;
  face_positive_prompt: string;
  hand_positive_prompt: string;
  prompt_style?: PromptStyle;
  dark_backdrop?: boolean;
  source: "vlm" | "local_heuristic";
}

export interface PoseGuideState {
  enabled: boolean;
  pose_id: string;
  cx: number;
  cy: number;
  scale: number;
  rotation: number;
  flip_x: boolean;
  opacity: number;
}

export interface PosePresetItem {
  id: string;
  name: string;
  category: string;
  width: number;
  height: number;
  prompt_tags: string;
  builtin: boolean;
  has_pose_map: boolean;
  has_depth_map: boolean;
  mannequin_url: string;
}

export interface WorkflowTemplateItem {
  id: string;
  name: string;
  description: string;
  builtin: boolean;
  slots: string[];
  triggers?: string[];
  prompt_prefix?: string;
}

export interface ComfyRecentItem {
  filename: string;
  rel_path: string;
  mtime: string;
  size_kb: number;
  preview_url: string;
}

export interface ComfyModelsResponse {
  source: "comfyui_api" | "local_fs";
  unets: string[];
  loras: LocalLoraOption[];
}

export interface LoraItem {
  name: string;
  strength: number;
  enabled: boolean;
}

export interface LocalLoraOption {
  name: string;
  label: string;
  role: string;
  trigger: string;
  default_strength: number;
}

export interface GenerationParams {
  provider: "comfyui" | "cloud";
  workflow_id: string;
  unet_name: string;
  prompt_style: PromptStyle;
  positive_prompt: string;
  negative_prompt: string;
  face_positive_prompt: string;
  hand_positive_prompt: string;
  width: number;
  height: number;
  batch_count: number;
  seed: number;
  turbo_enabled: boolean;
  enable_face_detailer: boolean;
  enable_hand_detailer: boolean;
  face_denoise: number;
  hand_denoise: number;
  loras: LoraItem[];
  use_pose_control?: boolean;
  use_depth_control?: boolean;
  camera_pitch?: CameraPitchOption;
}

export interface GeneratedCandidate {
  id: string;
  filename: string;
  rel_path: string;
  seed: number;
  width: number;
  height: number;
  created_at: string;
}

export interface GenerationJobStatus {
  job_id: string;
  project_id: string;
  status: "queued" | "running" | "completed" | "failed";
  current_index: number;
  total_count: number;
  step: number;
  max_steps: number;
  message: string;
  candidates: GeneratedCandidate[];
  error: string | null;
}

export interface VlmProfile {
  id: string;
  name: string;
  api_base: string;
  api_key: string;
  model: string;
  builtin?: boolean;
}

export interface VlmModelItem {
  id: string;
  is_vision: boolean;
  owned_by?: string;
}

export interface VlmModelsResponse {
  models: VlmModelItem[];
  total: number;
  vision_count: number;
  recommended: string;
}

export interface AppConfig {
  comfyui_url: string;
  comfyui_dir: string;
  inference_backend?: "auto" | "onnx" | "pytorch";
  matting_model: string;
  matting_resolution: number;
  auto_unload_vram: boolean;
  preview_max_side: number;
  vlm_api_base: string;
  vlm_api_key: string;
  vlm_model: string;
  vlm_active_profile_id?: string;
  vlm_profiles?: VlmProfile[];
}

export interface RuntimeCapabilities {
  preferred_backend: string;
  effective_backend: "onnx" | "pytorch" | "none";
  torch_available: boolean;
  cuda_available: boolean;
  diffusers_available: boolean;
  onnx_available: boolean;
  onnx_providers: string[];
}

export interface ModelStatusItem {
  id: string;
  name: string;
  category: "core" | "optional";
  backend: "onnx" | "pytorch";
  repo_id: string;
  est_size_mb: number;
  size_mb: number;
  downloaded: boolean;
  supported: boolean;
  unsupported_reason: string;
  description: string;
}

export interface ModelsStatusResponse {
  runtime: RuntimeCapabilities;
  total_cache_mb: number;
  cache_dir: string;
  models: ModelStatusItem[];
}

export interface ProjectState {
  id: string;
  name: string;
  created_at: string;
  updated_at: string;
  bg_filename: string | null;
  bg_width: number;
  bg_height: number;
  preview_width: number;
  preview_height: number;
  char_filename: string | null;
  char_width: number;
  char_height: number;
  has_cutout: boolean;
  has_occlusion_mask: boolean;
  has_paint_shadow: boolean;
  has_paint_rim: boolean;
  has_contact_shadow: boolean;
  intent_text: string;
  bbox: BBox | null;
  pose_guide: PoseGuideState;
  recommended_gen_size: string | null;
  transform: CharacterTransform;
  matting: MattingSettings;
  fusion: FusionSettings;
  color_grading: ColorGrading;
  global_effects: GlobalEffects;
  atmosphere: AtmosphereEffects;
  ambient_sample: AmbientSample;
  vlm_analysis: VLMAnalysisResult | null;
  gen_params: GenerationParams;
  candidates: GeneratedCandidate[];
  upscale_factor: number;
  cutout_version: number;
}

export interface HealthInfo {
  status: string;
  inference_backend?: "onnx" | "pytorch";
  cuda: {
    available: boolean;
    device: string | null;
    vram_gb: number | null;
  };
  matting_loaded: boolean;
  matting_model: string;
  comfyui_connected: boolean;
  comfyui_url: string;
}

export type ToolMode =
  | "move"
  | "bbox"
  | "magic_wand"
  | "matting_erase"
  | "matting_restore"
  | "sam_occlude"
  | "brush_erase"
  | "brush_restore"
  | "brush_shadow"
  | "brush_rim"
  | "brush_contact";

export type LayerName =
  | "occlusion"
  | "paint_shadow"
  | "paint_rim"
  | "contact_shadow";
