export * from "./types";

export interface ExportRequestLike {
  mode: "aligned" | "original";
  max_side: number;
  format: "png" | "jpeg";
  quality: number;
}
