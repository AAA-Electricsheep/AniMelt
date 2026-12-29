import type { AtomicToolId, ToolCategoryMeta, ToolId, ToolMeta } from "./types";

export const TOOL_CATEGORIES: ToolCategoryMeta[] = [
  { id: "all", label: "全部工具" },
  { id: "recent", label: "最近使用" },
  { id: "cutout", label: "抠图与修边" },
  { id: "enhance", label: "画质增强" },
  { id: "lighting", label: "光影与阴影" },
  { id: "depth", label: "景深与遮挡" },
  { id: "color", label: "胶片与光学" },
];

export const TOOL_REGISTRY: ToolMeta[] = [
  {
    id: "matting",
    title: "AI 发丝抠图与修边",
    shortDesc: "一键去背发丝分割，内置魔棒清洞、擦除与还原画笔精修",
    category: "cutout",
    runtime: "core",
    inputContract: "char",
    badges: ["含魔棒", "保透明", "PS ⇌"],
    keywords: ["抠图", "去背", "发丝", "魔棒", "擦除", "修边", "alpha", "birefnet", "matting", "cutout", "wand"],
    workbenchStep: "cutout",
    nextTools: ["upscale", "normal_relight", "contact_shadow", "workbench"],
    psHint: "可复制透明 PNG 或导出分层 .psd 直回 Photoshop",
  },
  {
    id: "upscale",
    title: "二次元 2×/4× 超分",
    shortDesc: "针对线稿与立绘的无损放大，完整保留透明 Alpha 通道",
    category: "enhance",
    runtime: "core",
    inputContract: "char",
    badges: ["保 Alpha", "2× / 4×"],
    keywords: ["超分", "放大", "清晰", "画质", "2x", "4x", "upscale", "realesrgan", "waifu"],
    workbenchStep: "cutout",
    nextTools: ["matting", "normal_relight", "contact_shadow", "workbench"],
    psHint: "适合低分辨率立绘放大后送回 PS 继续合成",
  },
  {
    id: "normal_relight",
    title: "法线与 AI 打光",
    shortDesc: "3D 法线定向主光 + 可选 IC-Light 环境光场补光，消除贴图感",
    category: "lighting",
    runtime: "core",
    inputContract: "both",
    badges: ["ONNX / PT", "含 IC-Light"],
    keywords: [
      "打光",
      "法线",
      "光影",
      "主光",
      "补光",
      "轮廓光",
      "relight",
      "normal",
      "lighting",
      "iclight",
      "ic-light",
      "环境光",
      "重打光",
      "ai打光",
      "pytorch",
    ],
    workbenchStep: "grade",
    nextTools: ["contact_shadow", "film_grade", "workbench"],
    psHint: "可单独输出融合角色层与阴影层回 PS 精修",
  },
  {
    id: "contact_shadow",
    title: "接触阴影生成",
    shortDesc: "绘制与调节脚底接触影与投射影，独立 Multiply 层导出",
    category: "lighting",
    runtime: "zero_dep",
    inputContract: "both",
    badges: ["零依赖", "Multiply 层"],
    keywords: ["阴影", "投影", "脚底", "接触影", "shadow", "contact", "multiply"],
    workbenchStep: "cutout",
    nextTools: ["normal_relight", "film_grade", "workbench"],
    psHint: "导出 .psd 时阴影保留为独立正片叠底图层",
  },
  {
    id: "depth",
    title: "Depth 深度图提取",
    shortDesc: "提取实景或角色灰度深度图，回 PS 做镜头模糊与景深虚化",
    category: "depth",
    runtime: "core",
    inputContract: "bg",
    badges: ["ONNX / PT", "回 PS 景深"],
    keywords: ["深度", "景深", "虚化", "镜头模糊", "depth", "zdepth", "dof"],
    workbenchStep: "grade",
    nextTools: ["sam", "film_grade", "workbench"],
    psHint: "在 Photoshop 镜头模糊滤镜中可直接加载为深度源",
  },
  {
    id: "sam",
    title: "SAM 前景提取",
    shortDesc: "点选画面前景物体生成精准遮罩，用于人物穿插与前后遮挡",
    category: "depth",
    runtime: "sam_optional",
    inputContract: "both",
    badges: ["可选增强", "遮罩 PNG"],
    keywords: ["sam", "前景", "遮挡", "遮罩", "点选", "mask", "occlusion", "segment"],
    workbenchStep: "cutout",
    nextTools: ["depth", "film_grade", "workbench"],
    psHint: "未下载 SAM 模型时自动降级为轻量边缘分割",
  },
  {
    id: "film_grade",
    title: "胶片暗房调色",
    shortDesc: "9 款电影/日系胶片预设 + Halation 光晕，零依赖实时预览",
    category: "color",
    runtime: "zero_dep",
    inputContract: "bg",
    badges: ["零依赖", "实时预览"],
    keywords: ["调色", "胶片", "滤镜", "preset", "halation", "光晕", "电影", "日系", "color", "grade"],
    workbenchStep: "grade",
    nextTools: ["depth", "sam", "workbench"],
    psHint: "导出高画质成图或带层 .psd 回 Photoshop 收尾",
  },
];

export const TOOL_BY_ID: Record<AtomicToolId, ToolMeta> = TOOL_REGISTRY.reduce(
  (acc, item) => {
    acc[item.id] = item;
    return acc;
  },
  {} as Record<AtomicToolId, ToolMeta>
);

export interface HandoffReadiness {
  status: "ready" | "need_bg" | "need_char" | "need_both" | "workbench";
  label: string;
  priority: number;
}

export function getHandoffReadiness(
  targetId: ToolId,
  hasChar: boolean,
  hasBg: boolean
): HandoffReadiness {
  if (targetId === "workbench") {
    return hasBg
      ? { status: "workbench", label: "综合工作台", priority: 3 }
      : { status: "need_bg", label: "需补底图", priority: 3 };
  }
  const meta = TOOL_BY_ID[targetId];
  if (meta.inputContract === "char") {
    return hasChar
      ? { status: "ready", label: "可直达", priority: 0 }
      : { status: "need_char", label: "需角色图", priority: 2 };
  }
  if (meta.inputContract === "bg") {
    return hasBg
      ? { status: "ready", label: "可直达", priority: 0 }
      : { status: "need_bg", label: "需底图", priority: 2 };
  }
  // inputContract === "both"
  if (hasChar && hasBg) return { status: "ready", label: "可直达", priority: 0 };
  if (hasChar && !hasBg) return { status: "need_bg", label: "需补底图", priority: 1 };
  if (!hasChar && hasBg) return { status: "need_char", label: "需补角色", priority: 1 };
  return { status: "need_both", label: "需角色+底图", priority: 2 };
}

export function filterTools(
  query: string,
  category: string,
  recentIds: AtomicToolId[]
): ToolMeta[] {
  const q = query.trim().toLowerCase();
  let list: ToolMeta[];

  if (category === "recent") {
    list = recentIds.map((id) => TOOL_BY_ID[id]).filter(Boolean);
  } else if (category === "all" || !category) {
    list = TOOL_REGISTRY;
  } else {
    list = TOOL_REGISTRY.filter((t) => t.category === category);
  }

  if (!q) return list;

  return list.filter((t) => {
    if (t.title.toLowerCase().includes(q)) return true;
    if (t.shortDesc.toLowerCase().includes(q)) return true;
    if (t.badges.some((b) => b.toLowerCase().includes(q))) return true;
    return t.keywords.some((k) => k.toLowerCase().includes(q));
  });
}
