import React, { useRef, useState } from "react";
import {
  Brush,
  Copy,
  Crosshair,
  Download,
  Eraser,
  FlipHorizontal2,
  FolderOpen,
  Layers,
  Move,
  RotateCcw,
  Sparkles,
  Trash2,
  Upload,
  Wand2,
} from "lucide-react";
import { useShallow } from "zustand/react/shallow";
import { api, resolveApiUrl } from "../../api";
import { useWorkbenchStore } from "../../store/useWorkbenchStore";
import type { ProjectState } from "../../types";
import type { CanvasActions } from "../CanvasWorkspace";
import { SectionCard } from "../SectionCard";
import { SliderField } from "../ui/SliderField";
import { ToggleSwitch } from "../ui/ToggleSwitch";

interface Props {
  actionsRef: React.MutableRefObject<CanvasActions | null>;
  onPersistPatch: (patch: Partial<ProjectState>) => void;
}

export const StepCutoutPanel: React.FC<Props> = ({ actionsRef, onPersistPatch }) => {
  const {
    project,
    health,
    tool,
    showMaskOverlay,
    setProject,
    setTool,
    setShowMaskOverlay,
    setSamMode,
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
      showMaskOverlay: s.showMaskOverlay,
      setProject: s.setProject,
      setTool: s.setTool,
      setShowMaskOverlay: s.setShowMaskOverlay,
      setSamMode: s.setSamMode,
      setBusy: s.setBusy,
      notify: s.notify,
      updateTransform: s.updateTransform,
      updateMatting: s.updateMatting,
      updateFusion: s.updateFusion,
    }))
  );

  const erodeTimerRef = useRef<number | null>(null);
  const quickCharInputRef = useRef<HTMLInputElement>(null);
  const [lastSavedCutout, setLastSavedCutout] = useState<string | undefined>(undefined);
  const [confirmClearOcc, setConfirmClearOcc] = useState(false);
  const [confirmClearChar, setConfirmClearChar] = useState(false);

  if (!project) return null;

  const isLiteMode = health?.inference_backend === "onnx";

  const handleQuickUploadChar = async (file: File) => {
    try {
      if (file.name.toLowerCase().endsWith(".psd")) {
        setBusy("正在解析 PSD 图层...");
        const info = await api.inspectPsd(project.id, file);
        useWorkbenchStore.getState().setPendingPsd(info);
        return;
      }
      setBusy("导入角色并自动抠图中...");
      const updated = await api.uploadCharacter(project.id, file);
      setProject(updated);
      notify("success", "已完成 AI 抠图，可直接复制或导出 .psd 回 PS");
    } catch (err) {
      notify("error", `角色上传失败: ${(err as Error).message}`);
    } finally {
      setBusy(null);
    }
  };

  const handleCopyCutoutPng = async () => {
    if (!project.has_cutout) return;
    try {
      const url = api.fileUrl(project.id, "assets/char_cutout.png", project.cutout_version);
      const res = await fetch(url);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const blob = await res.blob();
      await navigator.clipboard.write([new ClipboardItem({ "image/png": blob })]);
      notify("success", "已复制透明 PNG，切回 PS 按 Ctrl+V 即可贴入");
    } catch (err) {
      notify("error", `复制失败: ${(err as Error).message}`);
    }
  };

  const handleExportCutoutPsd = async () => {
    try {
      setBusy("正在导出抠图 .psd...");
      const res = await api.exportPsd(project.id, { mode: "cutout_only" });
      useWorkbenchStore.getState().setLastExport(project.id, {
        filename: res.filename,
        url: resolveApiUrl(res.url),
        path: res.path,
      });
      await api.revealExport(project.id, res.filename);
      notify("success", `已导出 ${res.filename}（含原图与透明结果层）`);
    } catch (err) {
      notify("error", `导出 PSD 失败: ${(err as Error).message}`);
    } finally {
      setBusy(null);
    }
  };

  const patchFusion = (patch: Partial<typeof project.fusion>) => {
    updateFusion(patch);
    const cur = useWorkbenchStore.getState().project?.fusion;
    if (cur) onPersistPatch({ fusion: cur });
  };

  const handleRunMatting = async () => {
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
  };

  const handlePostprocess = (patch: Partial<typeof project.matting>, immediate = false) => {
    const targetProjectId = project.id;
    updateMatting(patch);
    const run = async () => {
      const cur = useWorkbenchStore.getState().project;
      if (!cur || cur.id !== targetProjectId) return;
      try {
        const updated = await api.postprocessMatting(targetProjectId, cur.matting);
        if (useWorkbenchStore.getState().project?.id === targetProjectId) {
          setProject(updated);
        }
      } catch (err) {
        notify("error", `后处理失败: ${(err as Error).message}`);
      }
    };
    if (erodeTimerRef.current) window.clearTimeout(erodeTimerRef.current);
    if (immediate) run();
    else erodeTimerRef.current = window.setTimeout(run, 180);
  };

  const handleUpscale = async (scale: 2 | 4) => {
    try {
      setBusy(`正在超分放大 ${scale}×...`);
      const updated = await api.upscaleCharacter(project.id, scale);
      setProject(updated);
      notify("success", `角色已放大至 ${updated.char_width}×${updated.char_height}`);
    } catch (err) {
      notify("error", `放大失败: ${(err as Error).message}`);
    } finally {
      setBusy(null);
    }
  };

  const handleSaveCutoutLocal = async () => {
    try {
      setBusy("正在保存透明抠图到本地...");
      const res = await api.saveCutoutLocal(project.id);
      setLastSavedCutout(res.filename);
      notify("success", `抠图已保存至 cutouts/${res.filename}`);
    } catch (err) {
      notify("error", `保存抠图失败: ${(err as Error).message}`);
    } finally {
      setBusy(null);
    }
  };

  const handleRevealCutouts = async () => {
    try {
      await api.revealCutouts(lastSavedCutout);
    } catch (err) {
      notify("error", `打开目录失败: ${(err as Error).message}`);
    }
  };

  return (
    <>
      <input
        ref={quickCharInputRef}
        type="file"
        accept="image/*,.psd"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) handleQuickUploadChar(f);
          e.target.value = "";
        }}
      />

      {!project.has_cutout && !project.char_filename && (
        <SectionCard title="独立抠图（免底图可用）">
          <p className="text-[11px] text-zinc-400">
            从 PS 裁切好角色后可直接导入或按 Ctrl+V 粘贴，抠完一键复制透明 PNG 或导出 .psd 回 PS。
          </p>
          <button
            type="button"
            onClick={() => quickCharInputRef.current?.click()}
            className="w-full h-9 rounded-md bg-zinc-100 hover:bg-white text-zinc-950 font-medium flex items-center justify-center gap-1.5 transition"
          >
            <Upload className="w-3.5 h-3.5" />
            <span>导入图片或 .psd 开始抠图</span>
          </button>
        </SectionCard>
      )}

      {project.has_cutout && (
        <SectionCard title="回传 Photoshop">
          <div className="grid grid-cols-2 gap-1.5">
            <button
              type="button"
              onClick={handleCopyCutoutPng}
              className="h-8 rounded-md bg-zinc-100 hover:bg-white text-zinc-950 font-medium flex items-center justify-center gap-1.5 text-[11px] transition"
              title="将透明 PNG 写入剪贴板，切回 PS 按 Ctrl+V"
            >
              <Copy className="w-3.5 h-3.5" />
              <span>复制透明 PNG</span>
            </button>
            <button
              type="button"
              onClick={handleExportCutoutPsd}
              className="h-8 rounded-md bg-white/[0.08] hover:bg-white/[0.14] text-zinc-100 font-medium flex items-center justify-center gap-1.5 text-[11px] transition"
              title="导出包含原图（隐藏）与透明抠图层的 .psd"
            >
              <Layers className="w-3.5 h-3.5" />
              <span>导出 .psd</span>
            </button>
          </div>
        </SectionCard>
      )}

      <SectionCard
        title="摆位"
        action={
          project.has_cutout || project.char_filename ? (
            confirmClearChar ? (
              <div className="flex items-center gap-1">
                <button
                  type="button"
                  onClick={() => setConfirmClearChar(false)}
                  className="px-1.5 py-0.5 rounded bg-white/[0.06] hover:bg-white/[0.12] text-[10px] text-zinc-300 transition"
                >
                  取消
                </button>
                <button
                  type="button"
                  onClick={async () => {
                    try {
                      setConfirmClearChar(false);
                      setBusy("正在清除角色与蒙版缓存...");
                      const updated = await api.clearCharacter(project.id);
                      setProject(updated);
                      notify("success", "已清除当前角色与遮挡缓存");
                    } catch (err) {
                      notify("error", `清除角色失败: ${(err as Error).message}`);
                    } finally {
                      setBusy(null);
                    }
                  }}
                  className="px-1.5 py-0.5 rounded bg-rose-600 hover:bg-rose-500 text-[10px] text-white font-medium transition"
                >
                  确认清除
                </button>
              </div>
            ) : (
              <button
                type="button"
                onClick={() => setConfirmClearChar(true)}
                className="px-1.5 py-0.5 rounded bg-white/[0.05] hover:bg-rose-500/20 text-[10.5px] text-zinc-400 hover:text-rose-300 flex items-center gap-0.5 transition"
                title="清除当前角色与遮挡缓存"
              >
                <Trash2 className="w-3 h-3" />
                <span>清除角色</span>
              </button>
            )
          ) : undefined
        }
      >
        <div className="grid grid-cols-2 gap-1.5">
          <button
            type="button"
            onClick={() => setTool("move")}
            className={`h-8 rounded-md flex items-center justify-center gap-1.5 text-[11px] font-medium transition ${
              tool === "move"
                ? "bg-zinc-100 text-zinc-950"
                : "bg-white/[0.05] hover:bg-white/[0.09] text-zinc-300"
            }`}
          >
            <Move className="w-3.5 h-3.5" />
            <span>移动缩放</span>
          </button>
          <button
            type="button"
            onClick={() => {
              const next = !project.transform.flip_x;
              updateTransform({ flip_x: next });
              const cur = useWorkbenchStore.getState().project?.transform;
              if (cur) onPersistPatch({ transform: cur });
            }}
            className={`h-8 rounded-md flex items-center justify-center gap-1.5 text-[11px] font-medium transition ${
              project.transform.flip_x
                ? "bg-white/[0.15] text-white"
                : "bg-white/[0.05] hover:bg-white/[0.09] text-zinc-300"
            }`}
          >
            <FlipHorizontal2 className="w-3.5 h-3.5" />
            <span>水平翻转</span>
          </button>
        </div>
      </SectionCard>

      <SectionCard
        title="抠图与清晰度"
        badge={project.char_width ? `${project.char_width}×${project.char_height}` : undefined}
      >
        <p className="text-[11px] text-zinc-400 -mt-1">
          魔棒清底后若误抠角色，可用「修补恢复」涂回或点撤销
        </p>

        <div className="grid grid-cols-2 gap-1.5">
          <button
            type="button"
            onClick={handleRunMatting}
            disabled={!project.char_filename}
            title={
              !project.char_filename
                ? "还差：先导入角色图片"
                : "重新运行 AI 抠图（会重置当前魔棒清底结果）"
            }
            className="h-8 rounded-md bg-white/[0.07] hover:bg-white/[0.12] disabled:opacity-35 text-zinc-100 font-medium flex items-center justify-center gap-1.5 text-[11px] transition"
          >
            <Sparkles className="w-3.5 h-3.5" />
            <span>重新抠图</span>
          </button>
          <button
            type="button"
            onClick={() => setTool("magic_wand")}
            disabled={!project.has_cutout}
            title={!project.has_cutout ? "还差：先完成角色抠图" : "点击画面残留白底即可挖空"}
            className={`h-8 rounded-md flex items-center justify-center gap-1.5 text-[11px] font-medium transition disabled:opacity-35 ${
              tool === "magic_wand"
                ? "bg-zinc-100 text-zinc-950"
                : "bg-white/[0.05] hover:bg-white/[0.09] text-zinc-300"
            }`}
          >
            <Wand2 className="w-3.5 h-3.5" />
            <span>魔棒清底</span>
          </button>
          <button
            type="button"
            onClick={() => setTool("matting_erase")}
            disabled={!project.has_cutout}
            title={
              !project.has_cutout
                ? "还差：先完成角色抠图"
                : "手动涂抹擦除残留的边缘杂点或白边"
            }
            className={`h-8 rounded-md flex items-center justify-center gap-1.5 text-[11px] font-medium transition disabled:opacity-35 ${
              tool === "matting_erase"
                ? "bg-zinc-100 text-zinc-950"
                : "bg-white/[0.05] hover:bg-white/[0.09] text-zinc-300"
            }`}
          >
            <Eraser className="w-3.5 h-3.5" />
            <span>橡皮擦</span>
          </button>
          <button
            type="button"
            onClick={() => setTool("matting_restore")}
            disabled={!project.has_cutout}
            title={
              !project.has_cutout
                ? "还差：先完成角色抠图"
                : "涂抹被误擦或误抠穿的角色部位，从原图还原回来"
            }
            className={`h-8 rounded-md flex items-center justify-center gap-1.5 text-[11px] font-medium transition disabled:opacity-35 ${
              tool === "matting_restore"
                ? "bg-zinc-100 text-zinc-950"
                : "bg-white/[0.05] hover:bg-white/[0.09] text-zinc-300"
            }`}
          >
            <Brush className="w-3.5 h-3.5" />
            <span>还原擦子</span>
          </button>
          <button
            type="button"
            onClick={async () => {
              try {
                const res = await api.undoMatting(project.id);
                if (res.undone) {
                  setProject(res.state);
                  notify("info", "已撤销上一步魔棒/抠图修补");
                } else {
                  notify("info", "没有可撤销的抠图记录");
                }
              } catch (err) {
                notify("error", `撤销失败: ${(err as Error).message}`);
              }
            }}
            disabled={!project.has_cutout}
            title="撤销上一步魔棒清底或修补画笔（Ctrl+Z）"
            className="h-8 rounded-md bg-white/[0.05] hover:bg-white/[0.09] disabled:opacity-35 text-zinc-300 font-medium flex items-center justify-center gap-1.5 text-[11px] transition"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            <span>撤销清底</span>
          </button>
        </div>

        <SliderField
          label="边缘收缩"
          value={project.matting.erode_px}
          min={0}
          max={2.5}
          step={0.1}
          defaultValue={0}
          displayValue={`${project.matting.erode_px.toFixed(1)} px`}
          onChange={(v) => handlePostprocess({ erode_px: v })}
        />

        <ToggleSwitch
          checked={project.matting.decontaminate}
          onChange={(checked) => handlePostprocess({ decontaminate: checked }, true)}
          label="去除白边"
        />

        {(() => {
          const alreadyUpscaled =
            project.upscale_factor >= 2 ||
            Math.max(project.char_width, project.char_height) >= 2400;
          const upscaleDisabled = !project.char_filename || alreadyUpscaled || isLiteMode;
          const upscaleHint = isLiteMode
            ? "当前为 ONNX 轻量版，清晰度增强需在顶部「设置」中切换为 PyTorch 满血版"
            : !project.char_filename
            ? "还差：先在步骤 1 导入或生成角色"
            : alreadyUpscaled
            ? `当前清晰度已达标（${project.char_width}×${project.char_height}，${project.upscale_factor}×），避免重复放大`
            : "将角色清晰度放大 2×";
          return (
            <button
              type="button"
              onClick={() => handleUpscale(2)}
              disabled={upscaleDisabled}
              title={upscaleHint}
              className="w-full h-7 rounded-md bg-white/[0.05] hover:bg-white/[0.1] disabled:opacity-35 disabled:cursor-not-allowed text-zinc-200 text-[11px] transition"
            >
              {alreadyUpscaled
                ? `已清晰度增强 (${project.upscale_factor}×)`
                : "清晰度增强 (2×)"}
            </button>
          );
        })()}

        <div className="grid grid-cols-2 gap-1.5 pt-0.5">
          <button
            type="button"
            onClick={handleSaveCutoutLocal}
            disabled={!project.has_cutout}
            title={!project.has_cutout ? "还差：生成或导入角色抠图" : "保存当前透明抠图到本地 cutouts 目录"}
            className="h-7 rounded-md bg-white/[0.07] hover:bg-white/[0.13] disabled:opacity-35 text-zinc-100 flex items-center justify-center gap-1 text-[11px] transition"
          >
            <Download className="w-3 h-3" />
            <span>保存抠图</span>
          </button>
          <button
            type="button"
            onClick={handleRevealCutouts}
            className="h-7 rounded-md bg-white/[0.04] hover:bg-white/[0.09] text-zinc-300 flex items-center justify-center gap-1 text-[11px] transition"
          >
            <FolderOpen className="w-3 h-3" />
            <span>打开目录</span>
          </button>
        </div>
      </SectionCard>

      <SectionCard title="前景遮挡" badge={project.fusion.depth_occlude_enabled ? "Depth" : undefined}>
        <ToggleSwitch
          checked={project.fusion.depth_occlude_enabled}
          onChange={(checked) => patchFusion({ depth_occlude_enabled: checked })}
          label="自动景深遮挡 (Depth V2)"
          description="利用背景深度图让近景物体自动挡在角色前面"
        />

        {project.fusion.depth_occlude_enabled && (
          <SliderField
            label="角色纵深位置"
            value={project.fusion.char_depth_z}
            min={0.05}
            max={0.98}
            step={0.01}
            defaultValue={0.5}
            displayValue={`${Math.round(project.fusion.char_depth_z * 100)}%`}
            hint="往左推靠近背景，近景栏杆/树枝自动遮挡角色"
            onChange={(v) => patchFusion({ char_depth_z: v })}
          />
        )}

        <div className="grid grid-cols-3 gap-1.5 pt-1">
          <button
            type="button"
            disabled={isLiteMode}
            title={
              isLiteMode
                ? "当前为 ONNX 轻量版，SAM 精准分割需在顶部「设置」中切换为 PyTorch 满血版"
                : "SAM 点选前景自动生成遮挡蒙版"
            }
            onClick={() => {
              setSamMode("sam");
              setTool("sam_occlude");
            }}
            className={`h-8 rounded-md flex items-center justify-center gap-1 text-[11px] font-medium transition disabled:opacity-35 disabled:cursor-not-allowed ${
              tool === "sam_occlude"
                ? "bg-zinc-100 text-zinc-950"
                : "bg-white/[0.05] hover:bg-white/[0.09] text-zinc-300"
            }`}
          >
            <Crosshair className="w-3.5 h-3.5" />
            <span>点选遮挡</span>
          </button>
          <button
            type="button"
            onClick={() => setTool("brush_erase")}
            className={`h-8 rounded-md flex items-center justify-center gap-1 text-[11px] font-medium transition ${
              tool === "brush_erase"
                ? "bg-zinc-100 text-zinc-950"
                : "bg-white/[0.05] hover:bg-white/[0.09] text-zinc-300"
            }`}
          >
            <Eraser className="w-3.5 h-3.5" />
            <span>擦除</span>
          </button>
          <button
            type="button"
            onClick={() => setTool("brush_restore")}
            className={`h-8 rounded-md flex items-center justify-center gap-1 text-[11px] font-medium transition ${
              tool === "brush_restore"
                ? "bg-zinc-100 text-zinc-950"
                : "bg-white/[0.05] hover:bg-white/[0.09] text-zinc-300"
            }`}
          >
            <Brush className="w-3.5 h-3.5" />
            <span>恢复</span>
          </button>
        </div>

        {tool === "sam_occlude" && (
          <p className="text-[10px] text-zinc-400">
            SAM 精准分割：左键标前景，右键排除，按 Enter 确认
          </p>
        )}

        <ToggleSwitch
          checked={showMaskOverlay}
          onChange={setShowMaskOverlay}
          accent="rose"
          label="高亮已遮挡区域"
        />

        {confirmClearOcc ? (
          <div className="grid grid-cols-2 gap-1.5">
            <button
              type="button"
              onClick={() => setConfirmClearOcc(false)}
              className="h-7 rounded-md bg-white/[0.05] hover:bg-white/[0.1] text-zinc-300 text-[11px] transition"
            >
              取消
            </button>
            <button
              type="button"
              onClick={async () => {
                setConfirmClearOcc(false);
                await actionsRef.current?.clearLayer("occlusion");
              }}
              className="h-7 rounded-md bg-rose-600 hover:bg-rose-500 text-white font-medium text-[11px] transition"
            >
              确认清空遮挡
            </button>
          </div>
        ) : (
          <button
            type="button"
            onClick={() => setConfirmClearOcc(true)}
            className="w-full h-7 rounded-md bg-white/[0.04] hover:bg-rose-500/15 text-zinc-400 hover:text-rose-300 flex items-center justify-center gap-1.5 text-[11px] transition"
          >
            <Trash2 className="w-3 h-3" />
            <span>清空遮挡</span>
          </button>
        )}
      </SectionCard>
    </>
  );
};
