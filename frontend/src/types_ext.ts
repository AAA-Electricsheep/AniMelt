export * from "./types";

export interface ExportRequestLike {
  mode: "aligned" | "original";
  max_side: number;
  format: "png" | "jpeg";
  quality: number;
}

export interface PsdLayerInfo {
  index: number;
  name: string;
  visible: boolean;
  left: number;
  top: number;
  width: number;
  height: number;
  opacity: number;
  kind: string;
  is_group?: boolean;
  clipping?: boolean;
  thumbnail: string;
}

export interface PsdInspectResponse {
  psd_token: string;
  filename: string;
  width: number;
  height: number;
  layer_count: number;
  layers: PsdLayerInfo[];
}

export interface PsdImportPayload {
  psd_token: string;
  char_layer_index: number | null;
  bg_mode: "none" | "layer" | "merged_others";
  bg_layer_index: number | null;
  auto_matting?: boolean;
}

export interface PsdExportPayload {
  mode: "aligned" | "original" | "cutout_only";
  max_side?: number;
  include_bg?: boolean;
  include_shadow?: boolean;
  include_fused_char?: boolean;
  include_raw_char?: boolean;
  include_depth?: boolean;
}
