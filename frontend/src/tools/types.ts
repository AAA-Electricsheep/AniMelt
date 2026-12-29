export type ViewMode = "hub" | "tool" | "workbench";

export type ToolCategoryId =
  | "all"
  | "recent"
  | "cutout"
  | "enhance"
  | "lighting"
  | "depth"
  | "color";

export type AtomicToolId =
  | "matting"
  | "upscale"
  | "normal_relight"
  | "contact_shadow"
  | "depth"
  | "sam"
  | "film_grade";

export type ToolId = AtomicToolId | "workbench";

export type ToolRuntimeKind = "core" | "zero_dep" | "sam_optional" | "pytorch_only";

export type ToolInputContract = "char" | "bg" | "both";

export interface ToolCategoryMeta {
  id: ToolCategoryId;
  label: string;
}

export interface ToolMeta {
  id: AtomicToolId;
  title: string;
  shortDesc: string;
  category: Exclude<ToolCategoryId, "all" | "recent">;
  runtime: ToolRuntimeKind;
  /** Required input slots for this tool to work meaningfully */
  inputContract: ToolInputContract;
  badges: string[];
  keywords: string[];
  /** Default step/mode to map onto reused CanvasWorkspace & panels */
  workbenchStep: "source" | "cutout" | "grade" | "export";
  /** Recommended next tools for one-click handoff in RelayFooter */
  nextTools: ToolId[];
  /** Friendly hint explaining PS roundtrip benefit */
  psHint: string;
}
