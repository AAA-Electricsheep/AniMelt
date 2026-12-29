import React, { useRef, useState } from "react";
import {
  Brush,
  Crosshair,
  Download,
  Eraser,
  ImagePlus,
  Layers,
  Maximize2,
  RotateCcw,
  Scissors,
  Settings,
  Sparkles,
  Sun,
  Trash2,
  Undo2,
  Upload,
  Wand2,
} from "lucide-react";
import { useShallow } from "zustand/react/shallow";
import { api, resolveApiUrl } from "../../api";
import { useWorkbenchStore } from "../../store/useWorkbenchStore";
import { TOOL_BY_ID } from "../../tools/registry";
import type { AtomicToolId } from "../../tools/types";
import type { FilmPreset, ProjectState } from "../../types";
import type { CanvasActions } from "../CanvasWorkspace";
import { SectionCard } from "../SectionCard";
import { SegmentedControl } from "../ui/SegmentedControl";
import { SliderField } from "../ui/SliderField";
import { ToggleSwitch } from "../ui/ToggleSwitch";

interface Props {
  toolId: AtomicToolId;
  actionsRef: React.MutableRefObject<CanvasActions | null>;
  onPersistPatch: (patch: Partial<ProjectState>) => void;
  onOpenSettings: () => void;
}

const FILM_PRESETS: Array<{ value: FilmPreset; label: string; desc: string; swatch: string }> = [
  { value: "none", label: "原图", desc: "保持原始色彩直出", swatch: "from-zinc-700 via-zinc-500 to-zinc-300" },
  { value: "jp_airy", label: "日系青空", desc: "滨田英明清淡空气感，低反差清透", swatch: "from-sky-900 via-cyan-300/80 to-zinc-100" },
  { value: "shinkai", label: "新海诚晴空", desc: "钴蓝天空与暖金高光微发光", swatch: "from-indigo-800 via-sky-400 to-amber-200" },
  { value: "classic_neg", label: "富士 NC", desc: "冷青绿暗部 + 复古砖红高光", swatch: "from-teal-950 via-emerald-700/80 to-orange-300/90" },
  { value: "film_warm", label: "落日金光", desc: "柯达暖阳电影，适合逆光与夕阳", swatch: "from-slate-800 via-amber-500/85 to-yellow-200" },
  { value: "cinestill", label: "电影 800T", desc: "青橙电影调 + 真实高光橙红 Halation", swatch: "from-cyan-950 via-teal-500/75 to-orange-500/90" },
  { value: "wkw_green", label: "港风胶片", desc: "墨绿暗部 + 暖黄中灰复古光晕", swatch: "from-emerald-950 via-lime-700/80 to-amber-300/85" },
  { value: "retro_ccd", label: "复古 CCD", desc: "千禧年卡片机褪色冷紫与高光溢出", swatch: "from-violet-950 via-fuchsia-400/70 to-rose-200" },
  { value: "bw_film", label: "黑白银盐", desc: "高反差银盐黑白，消除二次元色差", swatch: "from-zinc-950 via-zinc-500 to-stone-100" },
];

export const AtomicToolSidebar: React.FC<Props> = ({
  toolId,
  actionsRef,
  onPersistPatch,
  onOpenSettings,
}) => {
  const {
    project,
    health,
    tool,
    brush,
    samMode,
    showMaskOverlay,
    lightDragEnabled,
    setProject,
    setTool,
    updateBrush,
    setSamMode,
    setShowMaskOverlay,
    setLightDragEnabled,
    setBusy,
    notify,
    updateTransform,
    updateMatting,
    updateFusion,
  } = useWorkbenchStore(
    useShallow((s) => ({
      project: s.project,
      health: s.health,
      tool: s.tool,
      brush: s.brush,
      samMode: s.samMode,
      showMaskOverlay: s.showMaskOverlay,
      lightDragEnabled: s.lightDragEnabled,
      setProject: s.setProject,
      setTool: s.setTool,
      updateBrush: s.updateBrush,
      setSamMode: s.setSamMode,
      setShowMaskOverlay: s.setShowMaskOverlay,
      setLightDragEnabled: s.setLightDragEnabled,
      setBusy: s.setBusy,
      notify: s.notify,
      updateTransform: s.updateTransform,
      updateMatting: s.updateMatting,
      updateFusion: s.updateFusion,
    }))
  );

  const charInputRef = useRef<HTMLInputElement>(null);
  const bgInputRef = useRef<HTMLInputElement>(null);
  const erodeTimerRef = useRef<number | null>(null);
  const [depthPreviewUrl, setDepthPreviewUrl] = useState<string | null>(null);

  if (!project) return null;

  const meta = TOOL_BY_ID[toolId];
  const isLiteMode = health?.inference_backend === "onnx";

  const uploadFile = async (file: File, target: "character" | "background") => {
    try {
      if (file.name.toLowerCase().endsWith(".psd")) {
        setBusy("正在解析 PSD 图层...");
        const info = await api.inspectPsd(project.id, file);
        useWorkbenchStore.getState().setPendingPsd(info);
        return;
      }
      if (target === "character") {
        setBusy("正在导入角色并自动抠图...");
        const updated = await api.uploadCharacter(project.id, file);
        setProject(updated);
        notify("success", `角色已导入 (${updated.char_width}×${updated.char_height})`);
      } else {
        setBusy("正在导入图片...");
        const updated = await api.uploadBackground(project.id, file);
        setProject(updated);
        setDepthPreviewUrl(null);
        notify("success", `图片已导入 (${updated.bg_width}×${updated.bg_height})`);
      }
    } catch (err) {
      notify("error", `导入失败: ${(err as Error).message}`);
    } finally {
      setBusy(null);
    }
  };

  const clearSlot = async (target: "character" | "background") => {
    try {
      const updated =
        target === "character"
          ? await api.clearCharacter(project.id)
          : await api.clearBackground(project.id, false);
      setProject(updated);
      if (target === "background") setDepthPreviewUrl(null);
      notify("info", target === "character" ? "已清空当前角色" : "已清空当前图片");
    } catch (err) {
      notify("error", `清空失败: ${(err as Error).message}`);
    }
  };

  const patchFusion = (patch: Partial<typeof project.fusion>) => {
    updateFusion({ enabled: true, ...patch });
    const cur = useWorkbenchStore.getState().project?.fusion;
    if (cur) onPersistPatch({ fusion: cur });
  };

  const handlePostprocess = (patch: Partial<typeof project.matting>, immediate = false) => {
    const pid = project.id;
    updateMatting(patch);
    const run = async () => {
      const cur = useWorkbenchStore.getState().project;
      if (!cur || cur.id !== pid) return;
      try {
        const updated = await api.postprocessMatting(pid, cur.matting);
        if (useWorkbenchStore.getState().project?.id === pid) setProject(updated);
      } catch (err) {
        notify("error", `边缘调节失败: ${(err as Error).message}`);
      }
    };
    if (erodeTimerRef.current) window.clearTimeout(erodeTimerRef.current);
    if (immediate) run();
    else erodeTimerRef.current = window.setTimeout(run, 180);
  };

  const renderSlotButton = (
    target: "character" | "background",
    label: string,
    hasAsset: boolean,
    dimText: string
  ) => (
    <div className="flex items-center justify-between gap-2 p-2.5 rounded-lg bg-[#0e0e10] border border-white/[0.07]">
      <div className="min-w-0">
        <div className="text-[11.5px] font-medium text-zinc-200 truncate">{label}</div>
        <div className="text-[10.5px] text-zinc-500 truncate mt-0.5">
          {hasAsset ? dimText : "未导入 · 可点击导入或 Ctrl+V"}
        </div>
      </div>
      <div className="flex items-center gap-1 shrink-0">
        <button
          type="button"
          onClick={() => (target === "character" ? charInputRef : bgInputRef).current?.click()}
          className="h-7 px-2.5 rounded bg-white/[0.07] hover:bg-white/[0.13] text-[11px] text-zinc-100 inline-flex items-center gap-1 transition"
        >
          <Upload className="w-3 h-3" />
          <span>{hasAsset ? "换图" : "导入"}</span>
        </button>
        {hasAsset && (
          <button
            type="button"
            onClick={() => clearSlot(target)}
            className="h-7 w-7 rounded bg-white/[0.04] hover:bg-rose-500/20 text-zinc-400 hover:text-rose-300 inline-flex items-center justify-center transition"
            title="清空当前槽位"
          >
            <Trash2 className="w-3 h-3" />
          </button>
        )}
      </div>
    </div>
  );

  return (
    <aside className="w-[316px] h-full bg-[#141416] border-l border-white/[0.07] flex flex-col shrink-0">
      {/* Hidden File Inputs */}
      <input
        ref={charInputRef}
        type="file"
        accept="image/*,.psd"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          e.target.value = "";
          if (f) uploadFile(f, "character");
        }}
      />
      <input
        ref={bgInputRef}
        type="file"
        accept="image/*,.psd"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          e.target.value = "";
          if (f) uploadFile(f, "background");
        }}
      />

      {/* Focused Single-Tool Header */}
      <div className="px-4 py-2.5 border-b border-white/[0.07] bg-[#121214] shrink-0">
        <div className="text-[12px] font-semibold text-zinc-100 tracking-tight">{meta.title}</div>
        <div className="text-[10.5px] text-zinc-500 mt-0.5 leading-snug">{meta.shortDesc}</div>
      </div>

      <div className="flex-1 overflow-y-auto text-xs">
        {/* 1. AI 发丝抠图与修边 */}
        {toolId === "matting" && (
          <>
            <SectionCard title="输入图像" defaultOpen>
              {renderSlotButton(
                "character",
                "待抠图角色 / 立绘",
                project.has_cutout,
                `${project.char_width} × ${project.char_height} px`
              )}
              <button
                type="button"
                disabled={!project.has_cutout}
                title={project.has_cutout ? "使用 AI 模型重新执行发丝抠图" : "还差：先导入角色图片"}
                onClick={async () => {
                  try {
                    setBusy("正在重新 AI 抠图...");
                    const updated = await api.runMatting(project.id, { ...project.matting, mode: "auto" });
                    setProject(updated);
                    notify("success", "重新抠图完成");
                  } catch (err) {
                    notify("error", `抠图失败: ${(err as Error).message}`);
                  } finally {
                    setBusy(null);
                  }
                }}
                className="w-full h-8 rounded-md bg-zinc-100 hover:bg-white disabled:opacity-40 disabled:cursor-not-allowed text-zinc-950 font-medium text-[11.5px] inline-flex items-center justify-center gap-1.5 transition"
              >
                <Scissors className="w-3.5 h-3.5" />
                <span>重新 AI 发丝抠图</span>
              </button>
            </SectionCard>

            <SectionCard title="魔棒清底 · 橡皮擦 · 还原擦子" defaultOpen>
              <div className="grid grid-cols-3 gap-1.5">
                <button
                  type="button"
                  disabled={!project.has_cutout}
                  title={project.has_cutout ? "点击画面残留白底即可挖空" : "还差：先导入角色图"}
                  onClick={() => setTool("magic_wand")}
                  className={`h-8 px-1.5 rounded-md border text-[11px] inline-flex items-center justify-center gap-1 transition disabled:opacity-40 ${
                    tool === "magic_wand"
                      ? "bg-zinc-100 border-zinc-100 text-zinc-950 font-medium"
                      : "bg-white/[0.03] border-white/[0.07] text-zinc-300 hover:bg-white/[0.07]"
                  }`}
                >
                  <Wand2 className="w-3.5 h-3.5 shrink-0" />
                  <span>魔棒</span>
                </button>
                <button
                  type="button"
                  disabled={!project.has_cutout}
                  title={project.has_cutout ? "手动涂抹擦除细碎边缘残留杂点（红圈）" : "还差：先导入角色图"}
                  onClick={() => setTool("matting_erase")}
                  className={`h-8 px-1.5 rounded-md border text-[11px] inline-flex items-center justify-center gap-1 transition disabled:opacity-40 ${
                    tool === "matting_erase"
                      ? "bg-zinc-100 border-zinc-100 text-zinc-950 font-medium"
                      : "bg-white/[0.03] border-white/[0.07] text-zinc-300 hover:bg-white/[0.07]"
                  }`}
                >
                  <Eraser className="w-3.5 h-3.5 shrink-0" />
                  <span>橡皮擦</span>
                </button>
                <button
                  type="button"
                  disabled={!project.has_cutout}
                  title={project.has_cutout ? "涂抹误擦或误抠穿的部位，从原图还原回来（绿圈）" : "还差：先导入角色图"}
                  onClick={() => setTool("matting_restore")}
                  className={`h-8 px-1.5 rounded-md border text-[11px] inline-flex items-center justify-center gap-1 transition disabled:opacity-40 ${
                    tool === "matting_restore"
                      ? "bg-zinc-100 border-zinc-100 text-zinc-950 font-medium"
                      : "bg-white/[0.03] border-white/[0.07] text-zinc-300 hover:bg-white/[0.07]"
                  }`}
                >
                  <Brush className="w-3.5 h-3.5 shrink-0" />
                  <span>还原擦子</span>
                </button>
              </div>

              {tool === "magic_wand" && (
                <SliderField
                  label="魔棒容差"
                  value={brush.wandTolerance}
                  min={4}
                  max={100}
                  step={1}
                  defaultValue={24}
                  displayValue={`${brush.wandTolerance}`}
                  hint="数值越大清除越广；细碎边缘杂点建议切到「橡皮擦」"
                  onChange={(v) => updateBrush({ wandTolerance: v })}
                />
              )}

              {(tool === "matting_erase" || tool === "matting_restore") && (
                <div className="space-y-2">
                  <SliderField
                    label={tool === "matting_erase" ? "橡皮擦大小" : "还原擦子大小"}
                    value={brush.size}
                    min={4}
                    max={180}
                    step={2}
                    defaultValue={32}
                    displayValue={`${brush.size}px`}
                    onChange={(v) => updateBrush({ size: v })}
                  />
                  <p className="text-[10.5px] text-zinc-400 leading-relaxed">
                    {tool === "matting_erase"
                      ? "左键涂抹擦除细碎残留；滚轮可放大画面、右键拖动精修边缘。"
                      : "左键涂抹误擦或误抠穿的部位，松手即从原图还原回来。"}
                  </p>
                </div>
              )}

              <div className="grid grid-cols-2 gap-1.5">
                <button
                  type="button"
                  disabled={!project.has_cutout}
                  onClick={async () => {
                    try {
                      const res = await api.undoMatting(project.id);
                      if (res.state) setProject(res.state);
                      notify("info", res.undone ? "已撤销上一步抠图修边" : "没有可撤销的记录");
                    } catch (err) {
                      notify("error", (err as Error).message);
                    }
                  }}
                  className="h-7 rounded bg-white/[0.04] hover:bg-white/[0.09] disabled:opacity-40 text-[11px] text-zinc-300 inline-flex items-center justify-center gap-1 transition"
                >
                  <Undo2 className="w-3 h-3" />
                  <span>撤销修边</span>
                </button>
                <button
                  type="button"
                  disabled={!project.has_cutout}
                  onClick={async () => {
                    try {
                      const updated = await api.resetMagicWand(project.id);
                      setProject(updated);
                      notify("info", "已重置所有魔棒漏洞");
                    } catch (err) {
                      notify("error", (err as Error).message);
                    }
                  }}
                  className="h-7 rounded bg-white/[0.04] hover:bg-white/[0.09] disabled:opacity-40 text-[11px] text-zinc-300 inline-flex items-center justify-center gap-1 transition"
                >
                  <RotateCcw className="w-3 h-3" />
                  <span>重置漏洞</span>
                </button>
              </div>
              <ToggleSwitch
                checked={showMaskOverlay}
                onChange={setShowMaskOverlay}
                label="显示红色遮罩叠加"
              />
            </SectionCard>

            <SectionCard title="边缘收边与去白边" collapsible defaultOpen>
              <SliderField
                label="边缘内缩 (px)"
                value={project.matting.erode_px}
                min={0}
                max={6}
                step={0.5}
                defaultValue={0}
                displayValue={`${project.matting.erode_px}px`}
                onChange={(v) => handlePostprocess({ erode_px: v })}
              />
              <ToggleSwitch
                checked={project.matting.remove_islands}
                onChange={(v) => handlePostprocess({ remove_islands: v }, true)}
                label="清理边缘孤岛杂点"
              />
              <ToggleSwitch
                checked={project.matting.decontaminate}
                onChange={(v) => handlePostprocess({ decontaminate: v }, true)}
                label="智能去白边 / 净色"
              />
            </SectionCard>
          </>
        )}

        {/* 2. 二次元 2x/4x 超分 */}
        {toolId === "upscale" && (
          <>
            <SectionCard title="待放大图像" defaultOpen>
              {renderSlotButton(
                "character",
                "立绘 / 透明角色图",
                project.has_cutout,
                `${project.char_width} × ${project.char_height} px`
              )}
            </SectionCard>
            <SectionCard title="超分倍率（保留 Alpha 透明）" defaultOpen>
              <div className="grid grid-cols-2 gap-2">
                {([2, 4] as const).map((scale) => (
                  <button
                    key={scale}
                    type="button"
                    disabled={!project.has_cutout}
                    title={
                      project.has_cutout
                        ? `将当前角色放大 ${scale} 倍并完整保留透明通道`
                        : "还差：先导入待放大图片"
                    }
                    onClick={async () => {
                      try {
                        setBusy(`正在超分放大 ${scale}×...`);
                        const updated = await api.upscaleCharacter(project.id, scale);
                        setProject(updated);
                        notify("success", `已放大至 ${updated.char_width}×${updated.char_height}`);
                      } catch (err) {
                        notify("error", `放大失败: ${(err as Error).message}`);
                      } finally {
                        setBusy(null);
                      }
                    }}
                    className={`h-10 rounded-md font-medium text-[12px] inline-flex items-center justify-center gap-1.5 transition disabled:opacity-40 disabled:cursor-not-allowed ${
                      scale === 2
                        ? "bg-zinc-100 hover:bg-white text-zinc-950"
                        : "bg-white/[0.08] hover:bg-white/[0.14] text-zinc-100 border border-white/[0.1]"
                    }`}
                  >
                    <Maximize2 className="w-3.5 h-3.5" />
                    <span>{scale}× 放大</span>
                  </button>
                ))}
              </div>
              <p className="text-[10.5px] text-zinc-500 leading-relaxed">
                放大后可直接点击底部「复制回 PS」贴回 Photoshop，或「送往下一工具」继续打光。
              </p>
            </SectionCard>
          </>
        )}

        {/* 3. 法线定向打光 */}
        {toolId === "normal_relight" && (
          <>
            <SectionCard title="素材输入" defaultOpen>
              {renderSlotButton(
                "character",
                "主体角色（必填）",
                project.has_cutout,
                `${project.char_width} × ${project.char_height} px`
              )}
              {renderSlotButton(
                "background",
                "参考底图（可选，用于估测光向）",
                Boolean(project.bg_filename),
                `${project.bg_width} × ${project.bg_height} px`
              )}
            </SectionCard>
            <SectionCard title="定向主光参数" defaultOpen>
              <div className="grid grid-cols-2 gap-1.5">
                <button
                  type="button"
                  disabled={!project.bg_filename || !project.has_cutout}
                  title={
                    project.bg_filename && project.has_cutout
                      ? lightDragEnabled
                        ? "点击锁定光源位置"
                        : "开启后可在画布上点击或拖拽调整光源位置"
                      : "还差：同时导入主体角色与参考底图"
                  }
                  onClick={() => {
                    const next = !lightDragEnabled;
                    setLightDragEnabled(next);
                    if (next) {
                      patchFusion({ light_mode: "directional", preserve_original_lighting: false });
                    }
                    notify(
                      "info",
                      next ? "已开启移动光源：现在可在画布上拖拽光源位置" : "已锁定光源位置"
                    );
                  }}
                  className={`h-8 rounded-md font-medium text-[11px] inline-flex items-center justify-center gap-1.5 transition border disabled:opacity-40 disabled:cursor-not-allowed ${
                    lightDragEnabled
                      ? "bg-amber-500/20 border-amber-400/40 text-amber-300"
                      : "bg-white/[0.06] hover:bg-white/[0.12] border-white/[0.08] text-zinc-100"
                  }`}
                >
                  <Crosshair className="w-3.5 h-3.5" />
                  <span>{lightDragEnabled ? "移动光源中" : "移动光源"}</span>
                </button>
                <button
                  type="button"
                  disabled={!project.bg_filename || !project.has_cutout}
                  title={
                    project.bg_filename && project.has_cutout
                      ? "按底图主亮区自动估测光源方向"
                      : "还差：同时导入主体角色与参考底图"
                  }
                  onClick={async () => {
                    try {
                      const updated = await api.fusionAutoLight(project.id);
                      setProject(updated);
                      notify("success", "已自动估测参考底图光源方向");
                    } catch (err) {
                      notify("error", (err as Error).message);
                    }
                  }}
                  className="h-8 rounded-md bg-zinc-100 hover:bg-white disabled:opacity-40 disabled:cursor-not-allowed text-zinc-950 font-medium text-[11px] inline-flex items-center justify-center gap-1.5 transition"
                >
                  <Sun className="w-3.5 h-3.5" />
                  <span>自动估测光源</span>
                </button>
              </div>
              <div className="grid grid-cols-3 gap-1 bg-[#0e0e10] p-0.5 rounded-md border border-white/[0.08]">
                {(
                  [
                    { label: "逆光", z: -0.7, active: (project.fusion.light_z ?? 0.25) < -0.15 },
                    {
                      label: "侧光",
                      z: 0.1,
                      active:
                        (project.fusion.light_z ?? 0.25) >= -0.15 &&
                        (project.fusion.light_z ?? 0.25) <= 0.45,
                    },
                    { label: "顺光", z: 0.75, active: (project.fusion.light_z ?? 0.25) > 0.45 },
                  ] as const
                ).map((item) => (
                  <button
                    key={item.label}
                    type="button"
                    onClick={() =>
                      patchFusion({ light_mode: "directional", preserve_original_lighting: false, light_z: item.z })
                    }
                    className={`h-6 rounded text-[10.5px] transition ${
                      item.active ? "bg-white/[0.15] text-zinc-100 font-medium" : "text-zinc-400 hover:text-zinc-200"
                    }`}
                  >
                    {item.label}
                  </button>
                ))}
              </div>
              <SliderField
                label="直射强度"
                value={project.fusion.light_strength}
                min={0}
                max={1}
                step={0.02}
                defaultValue={0.75}
                displayValue={`${Math.round(project.fusion.light_strength * 100)}%`}
                onChange={(v) => patchFusion({ light_mode: "directional", preserve_original_lighting: false, light_strength: v })}
              />
              <SliderField
                label="光线软硬"
                value={project.fusion.light_hardness ?? 0.35}
                min={0}
                max={1}
                step={0.02}
                defaultValue={0.35}
                displayValue={`${Math.round((project.fusion.light_hardness ?? 0.35) * 100)}%`}
                onChange={(v) => patchFusion({ light_hardness: v })}
              />
              <SliderField
                label="光色冷暖"
                value={project.fusion.light_warmth ?? 0}
                min={-1}
                max={1}
                step={0.05}
                defaultValue={0}
                displayValue={`${Math.round((project.fusion.light_warmth ?? 0) * 100)}%`}
                onChange={(v) => patchFusion({ light_warmth: v })}
              />
              <SliderField
                label="边缘融光"
                value={project.fusion.light_wrap}
                min={0}
                max={1}
                step={0.02}
                defaultValue={0.6}
                displayValue={`${Math.round(project.fusion.light_wrap * 100)}%`}
                onChange={(v) => patchFusion({ light_wrap: v })}
              />
              <SliderField
                label="自阴影强度"
                value={project.fusion.self_shadow ?? 0.42}
                min={0}
                max={1}
                step={0.02}
                defaultValue={0.42}
                displayValue={`${Math.round((project.fusion.self_shadow ?? 0.42) * 100)}%`}
                hint="2D 深度自遮挡阴影（刘海/衣领/肢体投影）"
                onChange={(v) => patchFusion({ self_shadow: v })}
              />
              <div className={isLiteMode ? "opacity-60" : ""}>
                <ToggleSwitch
                  checked={!isLiteMode && (project.fusion.use_dsine_normal ?? true)}
                  onChange={(checked) => {
                    if (isLiteMode) {
                      notify("info", "DSINE 高精度法线需在设置中切换 PyTorch 完整版");
                      return;
                    }
                    patchFusion({ use_dsine_normal: checked });
                  }}
                  label={isLiteMode ? "DSINE 高精度法线（需满血版）" : "DSINE 高精度表面法线"}
                />
              </div>
            </SectionCard>

            <SectionCard title="2.5D 视角微旋（同步法线）" collapsible defaultOpen={false}>
              <SliderField
                label="水平微旋 Yaw"
                value={project.transform.yaw ?? 0}
                min={-12}
                max={12}
                step={0.5}
                defaultValue={0}
                displayValue={`${(project.transform.yaw ?? 0) > 0 ? "+" : ""}${(project.transform.yaw ?? 0).toFixed(1)}°`}
                hint="零飞点连续视差微旋，同步旋转法线方向"
                onChange={(v) => {
                  updateTransform({ yaw: v });
                  const cur = useWorkbenchStore.getState().project?.transform;
                  if (cur) onPersistPatch({ transform: cur });
                }}
              />
              <SliderField
                label="俯仰微旋 Pitch"
                value={project.transform.pitch ?? 0}
                min={-10}
                max={10}
                step={0.5}
                defaultValue={0}
                displayValue={`${(project.transform.pitch ?? 0) > 0 ? "+" : ""}${(project.transform.pitch ?? 0).toFixed(1)}°`}
                onChange={(v) => {
                  updateTransform({ pitch: v });
                  const cur = useWorkbenchStore.getState().project?.transform;
                  if (cur) onPersistPatch({ transform: cur });
                }}
              />
            </SectionCard>

            <SectionCard title="IC-Light 环境补光（可选）" collapsible defaultOpen>
              {isLiteMode ? (
                <div className="p-3 rounded-lg bg-[#0e0e10] border border-white/[0.08] space-y-2.5">
                  <p className="text-[11px] text-zinc-300 leading-relaxed">
                    当前为 <span className="text-zinc-100 font-medium">ONNX 轻量模式</span>，IC-Light 环境补光需要切换为 PyTorch 完整版并配备 6GB+ 显存。
                  </p>
                  <button
                    type="button"
                    onClick={onOpenSettings}
                    className="w-full h-8 rounded-md bg-white/[0.08] hover:bg-white/[0.14] text-zinc-100 font-medium text-[11.5px] inline-flex items-center justify-center gap-1.5 transition border border-white/[0.1]"
                  >
                    <Settings className="w-3.5 h-3.5" />
                    <span>打开设置切换完整版</span>
                  </button>
                </div>
              ) : (
                <>
                  <button
                    type="button"
                    disabled={!project.has_cutout || !project.bg_filename}
                    title={
                      project.has_cutout && project.bg_filename
                        ? "运行 IC-Light SD1.5 计算环境光场基底"
                        : "还差：同时导入角色与参考底图"
                    }
                    onClick={async () => {
                      try {
                        setBusy("正在运行 IC-Light 计算环境基底光...");
                        const updated = await api.fusionAiRelight(project.id);
                        setProject(updated);
                        notify("success", "IC-Light 环境补光计算完成");
                      } catch (err) {
                        notify("error", `计算失败: ${(err as Error).message}`);
                      } finally {
                        setBusy(null);
                      }
                    }}
                    className="w-full h-8 rounded-md bg-white/[0.08] hover:bg-white/[0.14] disabled:opacity-40 disabled:cursor-not-allowed text-zinc-100 font-medium text-[11.5px] inline-flex items-center justify-center gap-1.5 transition border border-white/[0.1]"
                  >
                    <Sparkles className="w-3.5 h-3.5" />
                    <span>
                      {project.fusion.has_ai_relight_cache ? "重新计算 IC-Light" : "开始 IC-Light 补光"}
                    </span>
                  </button>
                  {project.fusion.has_ai_relight_cache && (
                    <>
                      <ToggleSwitch
                        checked={project.fusion.ai_relight_enabled}
                        onChange={(v) => patchFusion({ ai_relight_enabled: v })}
                        label="启用 IC-Light 光场叠加"
                      />
                      <SliderField
                        label="补光权重"
                        value={project.fusion.ai_relight_strength}
                        min={0}
                        max={1}
                        step={0.02}
                        defaultValue={0.65}
                        displayValue={`${Math.round(project.fusion.ai_relight_strength * 100)}%`}
                        onChange={(v) => patchFusion({ ai_relight_strength: v, ai_relight_enabled: true })}
                      />
                    </>
                  )}
                </>
              )}
            </SectionCard>
          </>
        )}

        {/* 4. 接触阴影生成 */}
        {toolId === "contact_shadow" && (
          <>
            <SectionCard title="素材输入" defaultOpen>
              {renderSlotButton(
                "character",
                "主体角色（必填）",
                project.has_cutout,
                `${project.char_width} × ${project.char_height} px`
              )}
              {renderSlotButton(
                "background",
                "承影底图（必填）",
                Boolean(project.bg_filename),
                `${project.bg_width} × ${project.bg_height} px`
              )}
            </SectionCard>
            <SectionCard title="自动投影（导出为独立 Multiply 层）" defaultOpen>
              <SegmentedControl
                value={project.fusion.shadow_mode}
                options={[
                  { value: "none", label: "无投影" },
                  { value: "ground", label: "地面投影" },
                  { value: "wall", label: "靠墙投影" },
                ]}
                onChange={(m) => patchFusion({ shadow_mode: m })}
              />
              {project.fusion.shadow_mode !== "none" && (
                <SliderField
                  label="投影浓度"
                  value={project.fusion.shadow_opacity}
                  min={0.1}
                  max={1}
                  step={0.02}
                  defaultValue={0.55}
                  displayValue={`${Math.round(project.fusion.shadow_opacity * 100)}%`}
                  onChange={(v) => patchFusion({ shadow_opacity: v })}
                />
              )}
            </SectionCard>
            <SectionCard title="手绘脚底接触影" defaultOpen>
              <div className="grid grid-cols-2 gap-1.5">
                <button
                  type="button"
                  disabled={!project.bg_filename}
                  onClick={() => setTool("brush_contact")}
                  className={`h-8 rounded-md border text-[11px] inline-flex items-center justify-center gap-1.5 transition disabled:opacity-40 ${
                    tool === "brush_contact"
                      ? "bg-white/[0.14] border-white/[0.22] text-white font-medium"
                      : "bg-white/[0.03] border-white/[0.07] text-zinc-300 hover:bg-white/[0.07]"
                  }`}
                >
                  <Brush className="w-3.5 h-3.5" />
                  <span>接触影画笔</span>
                </button>
                <button
                  type="button"
                  disabled={!project.bg_filename}
                  onClick={() => actionsRef.current?.clearLayer("contact_shadow")}
                  className="h-8 rounded-md bg-white/[0.04] hover:bg-white/[0.09] disabled:opacity-40 text-[11px] text-zinc-300 inline-flex items-center justify-center gap-1 transition"
                >
                  <Trash2 className="w-3 h-3" />
                  <span>清空手绘影</span>
                </button>
              </div>
            </SectionCard>
          </>
        )}

        {/* 6. Depth 深度图提取 */}
        {toolId === "depth" && (
          <>
            <SectionCard title="目标图像" defaultOpen>
              {renderSlotButton(
                "background",
                "待提取深度图的照片",
                Boolean(project.bg_filename),
                `${project.bg_width} × ${project.bg_height} px`
              )}
              <button
                type="button"
                disabled={!project.bg_filename}
                title={project.bg_filename ? "使用 Depth Anything V2 提取灰度深度图" : "还差：先导入目标图片"}
                onClick={async () => {
                  try {
                    setBusy("正在提取 Depth Anything V2 深度图...");
                    const url = resolveApiUrl(`/api/projects/${project.id}/depth/bg?t=${Date.now()}`);
                    const res = await fetch(url);
                    if (!res.ok) throw new Error(`HTTP ${res.status}`);
                    const blob = await res.blob();
                    const objUrl = URL.createObjectURL(blob);
                    setDepthPreviewUrl((prev) => {
                      if (prev) URL.revokeObjectURL(prev);
                      return objUrl;
                    });
                    notify("success", "深度图提取完成，可下载 PNG 回 PS「镜头模糊」使用");
                  } catch (err) {
                    notify("error", `深度图提取失败: ${(err as Error).message}`);
                  } finally {
                    setBusy(null);
                  }
                }}
                className="w-full h-8 rounded-md bg-zinc-100 hover:bg-white disabled:opacity-40 disabled:cursor-not-allowed text-zinc-950 font-medium text-[11.5px] inline-flex items-center justify-center gap-1.5 transition"
              >
                <Layers className="w-3.5 h-3.5" />
                <span>提取灰度深度图</span>
              </button>
            </SectionCard>

            {depthPreviewUrl && (
              <SectionCard title="深度图预览与保存" defaultOpen>
                <div className="rounded-md overflow-hidden border border-white/[0.1] bg-black">
                  <img src={depthPreviewUrl} alt="Depth Map" className="w-full h-auto block" />
                </div>
                <a
                  href={depthPreviewUrl}
                  download="animelt_depth_map.png"
                  className="w-full h-8 rounded-md bg-white/[0.08] hover:bg-white/[0.14] text-zinc-100 text-[11.5px] font-medium inline-flex items-center justify-center gap-1.5 transition"
                >
                  <Download className="w-3.5 h-3.5" />
                  <span>保存灰度深度图 PNG</span>
                </a>
                <p className="text-[10.5px] text-zinc-500 leading-relaxed">
                  提示：在 Photoshop 中将该灰度图复制到 Alpha 通道，再打开「滤镜 → 模糊 → 镜头模糊」选择该通道作为深度源。
                </p>
              </SectionCard>
            )}
          </>
        )}

        {/* 6. SAM 前景提取 */}
        {toolId === "sam" && (
          <>
            <SectionCard title="素材输入（背景 + 人物）" defaultOpen>
              {renderSlotButton(
                "background",
                "场景底图（必填）",
                Boolean(project.bg_filename),
                `${project.bg_width} × ${project.bg_height} px`
              )}
              {renderSlotButton(
                "character",
                "主体角色（对照穿插遮挡）",
                project.has_cutout,
                `${project.char_width} × ${project.char_height} px`
              )}
            </SectionCard>
            <SectionCard title="点选提取模式" defaultOpen>
              <SegmentedControl
                value={samMode}
                options={[
                  { value: "sam", label: "SAM 智能" },
                  { value: "quick", label: "轻量边缘" },
                ]}
                onChange={(m) => {
                  setSamMode(m);
                  setTool("sam_occlude");
                }}
              />
              <button
                type="button"
                disabled={!project.bg_filename}
                onClick={() => setTool("sam_occlude")}
                className={`w-full h-8 rounded-md font-medium text-[11.5px] inline-flex items-center justify-center gap-1.5 transition disabled:opacity-40 ${
                  tool === "sam_occlude"
                    ? "bg-zinc-100 text-zinc-950"
                    : "bg-white/[0.08] hover:bg-white/[0.14] text-zinc-100"
                }`}
              >
                <ImagePlus className="w-3.5 h-3.5" />
                <span>激活前景点选工具</span>
              </button>
              <p className="text-[10.5px] text-zinc-500 leading-relaxed">
                在画布上 <span className="text-zinc-300">左键</span> 点击要保留的前景物体，<span className="text-zinc-300">右键</span> 排除背景区域，完成后点击顶部浮条「应用遮罩」。
              </p>
              <button
                type="button"
                disabled={!project.bg_filename}
                onClick={() => actionsRef.current?.clearLayer("occlusion")}
                className="w-full h-7 rounded bg-white/[0.04] hover:bg-white/[0.09] disabled:opacity-40 text-[11px] text-zinc-300 inline-flex items-center justify-center gap-1 transition"
              >
                <Trash2 className="w-3 h-3" />
                <span>清空当前前景遮罩</span>
              </button>
            </SectionCard>
          </>
        )}

        {/* 8. 胶片暗房调色 */}
        {toolId === "film_grade" && (
          <>
            <SectionCard title="目标图像" defaultOpen>
              {renderSlotButton(
                "background",
                "待调色图片 / 成品图",
                Boolean(project.bg_filename),
                `${project.bg_width} × ${project.bg_height} px`
              )}
            </SectionCard>
            <SectionCard title="9 款暗房胶片预设" defaultOpen>
              <div className="grid grid-cols-3 gap-1.5">
                {FILM_PRESETS.map((preset) => {
                  const active = (project.fusion.film_preset ?? "none") === preset.value;
                  return (
                    <button
                      key={preset.value}
                      type="button"
                      title={preset.desc}
                      onClick={() =>
                        patchFusion({
                          film_preset: preset.value,
                          ...(preset.value !== "none" && (project.fusion.film_strength ?? 0.8) < 0.1
                            ? { film_strength: 0.8 }
                            : {}),
                        })
                      }
                      className={`p-1.5 rounded-md text-left transition flex flex-col gap-1.5 ${
                        active
                          ? "bg-white/[0.14] text-zinc-100 font-medium ring-1 ring-white/25"
                          : "bg-white/[0.04] text-zinc-400 hover:bg-white/[0.08] hover:text-zinc-200"
                      }`}
                    >
                      <span className={`block w-full h-2 rounded-xs bg-gradient-to-r ${preset.swatch} opacity-90`} />
                      <span className="text-[10.5px] leading-none truncate">{preset.label}</span>
                    </button>
                  );
                })}
              </div>
              {(project.fusion.film_preset ?? "none") !== "none" && (
                <SliderField
                  label="滤镜强度"
                  value={project.fusion.film_strength ?? 0.8}
                  min={0}
                  max={1}
                  step={0.02}
                  defaultValue={0.8}
                  displayValue={`${Math.round((project.fusion.film_strength ?? 0.8) * 100)}%`}
                  onChange={(v) => patchFusion({ film_strength: v })}
                />
              )}
              <SliderField
                label="高光辉光 (Halation)"
                value={project.fusion.bloom_strength ?? 0}
                min={0}
                max={1}
                step={0.02}
                defaultValue={0}
                displayValue={`${Math.round((project.fusion.bloom_strength ?? 0) * 100)}%`}
                onChange={(v) => patchFusion({ bloom_strength: v })}
              />
            </SectionCard>
          </>
        )}
      </div>
    </aside>
  );
};
