import React, { Suspense, lazy, useRef, useState } from "react";
import { ImagePlus, Sparkles, Trash2, Upload, UserRound, X } from "lucide-react";
import { useShallow } from "zustand/react/shallow";
import { api } from "../../api";
import { useWorkbenchStore } from "../../store/useWorkbenchStore";
import type { ProjectState } from "../../types";
import { SectionCard } from "../SectionCard";
import { SegmentedControl } from "../ui/SegmentedControl";

// Temporarily disable AI generation branch while focusing on direct image upload & compositing.
const ENABLE_AI_GEN = false;

const AiGenPanel = lazy(() =>
  import("../AiGenPanel").then((m) => ({ default: m.AiGenPanel }))
);

interface Props {
  onPersistPatch: (patch: Partial<ProjectState>) => void;
  onOpenSettings: () => void;
}

export const StepSourcePanel: React.FC<Props> = ({ onPersistPatch, onOpenSettings }) => {
  const { project, sourceMode, setProject, setStep, setSourceMode, setBusy, notify } =
    useWorkbenchStore(
      useShallow((s) => ({
        project: s.project,
        sourceMode: s.sourceMode,
        setProject: s.setProject,
        setStep: s.setStep,
        setSourceMode: s.setSourceMode,
        setBusy: s.setBusy,
        notify: s.notify,
      }))
    );

  const bgInputRef = useRef<HTMLInputElement>(null);
  const charInputRef = useRef<HTMLInputElement>(null);
  const [bgDragOver, setBgDragOver] = useState(false);
  const [charDragOver, setCharDragOver] = useState(false);
  const [confirmClearBg, setConfirmClearBg] = useState(false);
  const [confirmClearChar, setConfirmClearChar] = useState(false);

  if (!project) return null;

  const hasChar = Boolean(project.char_filename || project.has_cutout);

  const uploadBgFile = async (file: File) => {
    try {
      setConfirmClearBg(false);
      setBusy("上传并生成预览中...");
      const updated = await api.uploadBackground(project.id, file);
      setProject(updated);
      notify("success", `实景底图已导入 (${updated.bg_width}×${updated.bg_height})`);
    } catch (err) {
      notify("error", `底图上传失败: ${(err as Error).message}`);
    } finally {
      setBusy(null);
    }
  };

  const handleClearBg = async () => {
    try {
      setConfirmClearBg(false);
      setBusy("正在关闭底图并清理缓存...");
      const updated = await api.clearBackground(project.id, true);
      setProject(updated);
      notify("success", "已关闭底图并清理场景缓存");
    } catch (err) {
      notify("error", `关闭底图失败: ${(err as Error).message}`);
    } finally {
      setBusy(null);
    }
  };

  const uploadCharFile = async (file: File) => {
    if (!project.bg_filename) {
      notify("info", "请先导入实景底图");
      return;
    }
    try {
      setConfirmClearChar(false);
      setBusy("导入角色并自动抠图中...");
      const updated = await api.uploadCharacter(project.id, file);
      setProject(updated);
      setStep("cutout");
      notify("success", "角色已导入并完成抠图");
    } catch (err) {
      notify("error", `角色上传失败: ${(err as Error).message}`);
    } finally {
      setBusy(null);
    }
  };

  const handleClearChar = async () => {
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
  };

  const handleSwitchSourceMode = (mode: "upload" | "ai") => {
    if (mode === "ai" && !ENABLE_AI_GEN) return;
    if (mode === sourceMode) return;
    setSourceMode(mode);
  };

  const effectiveSourceMode: "upload" | "ai" = ENABLE_AI_GEN ? sourceMode : "upload";

  return (
    <>
      <input
        ref={bgInputRef}
        type="file"
        accept="image/*"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) uploadBgFile(f);
          e.target.value = "";
        }}
      />
      <input
        ref={charInputRef}
        type="file"
        accept="image/*"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) uploadCharFile(f);
          e.target.value = "";
        }}
      />

      <SectionCard
        title="实景底图"
        badge={project.bg_width ? `${project.bg_width}×${project.bg_height}` : undefined}
        action={
          project.bg_filename ? (
            confirmClearBg ? (
              <div className="flex items-center gap-1">
                <button
                  type="button"
                  onClick={() => setConfirmClearBg(false)}
                  className="px-1.5 py-0.5 rounded bg-white/[0.06] hover:bg-white/[0.12] text-[10px] text-zinc-300 transition"
                >
                  取消
                </button>
                <button
                  type="button"
                  onClick={handleClearBg}
                  className="px-1.5 py-0.5 rounded bg-rose-600 hover:bg-rose-500 text-[10px] text-white font-medium transition"
                >
                  确认关闭
                </button>
              </div>
            ) : (
              <button
                type="button"
                onClick={() => setConfirmClearBg(true)}
                className="px-1.5 py-0.5 rounded bg-white/[0.05] hover:bg-rose-500/20 text-[10.5px] text-zinc-400 hover:text-rose-300 flex items-center gap-0.5 transition"
                title="关闭当前底图并清空场景缓存"
              >
                <X className="w-3 h-3" />
                <span>关闭底图</span>
              </button>
            )
          ) : undefined
        }
      >
        <button
          type="button"
          onClick={() => bgInputRef.current?.click()}
          onDragOver={(e) => {
            e.preventDefault();
            setBgDragOver(true);
          }}
          onDragLeave={() => setBgDragOver(false)}
          onDrop={(e) => {
            e.preventDefault();
            setBgDragOver(false);
            const f = e.dataTransfer.files?.[0];
            if (f && f.type.startsWith("image/")) uploadBgFile(f);
          }}
          className={`w-full py-5 px-3 rounded-lg border border-dashed transition flex flex-col items-center justify-center gap-1.5 ${
            bgDragOver
              ? "bg-white/[0.08] border-zinc-300 text-white"
              : "bg-black/25 hover:bg-white/[0.04] border-white/[0.12] text-zinc-300"
          }`}
        >
          <ImagePlus className="w-4 h-4 text-zinc-400" />
          <span className="text-xs font-medium">
            {project.bg_filename ? "更换实景底图" : "导入或拖入实景照片"}
          </span>
        </button>
      </SectionCard>

      <SectionCard
        title="角色素材"
        action={
          hasChar ? (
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
                  onClick={handleClearChar}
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
                title="清除当前角色图片与遮挡缓存"
              >
                <Trash2 className="w-3 h-3" />
                <span>清除角色</span>
              </button>
            )
          ) : undefined
        }
      >
        <SegmentedControl
          value={effectiveSourceMode}
          options={[
            {
              value: "upload",
              label: "本地上传",
              icon: <UserRound className="w-3 h-3" />,
            },
            {
              value: "ai",
              label: ENABLE_AI_GEN ? "AI 生成" : "AI 生成 (暂关)",
              icon: <Sparkles className="w-3 h-3" />,
              disabled: !ENABLE_AI_GEN,
              title: !ENABLE_AI_GEN
                ? "AI 生成分支已暂时禁用，当前专注图片直接导入融合"
                : undefined,
            },
          ]}
          onChange={handleSwitchSourceMode}
        />

        {effectiveSourceMode === "upload" ? (
          <div className="space-y-2">
            <button
              type="button"
              onClick={() => charInputRef.current?.click()}
              disabled={!project.bg_filename}
              onDragOver={(e) => {
                if (!project.bg_filename) return;
                e.preventDefault();
                setCharDragOver(true);
              }}
              onDragLeave={() => setCharDragOver(false)}
              onDrop={(e) => {
                e.preventDefault();
                setCharDragOver(false);
                const f = e.dataTransfer.files?.[0];
                if (f && f.type.startsWith("image/")) uploadCharFile(f);
              }}
              className={`w-full h-9 px-3 rounded-md font-medium flex items-center justify-center gap-1.5 transition disabled:opacity-30 disabled:cursor-not-allowed ${
                charDragOver
                  ? "bg-white text-zinc-950"
                  : "bg-zinc-100 hover:bg-white text-zinc-950"
              }`}
            >
              <Upload className="w-3.5 h-3.5" />
              <span>{hasChar ? "更换角色图片" : "上传角色图片"}</span>
            </button>

            {!project.bg_filename && (
              <p className="text-[10.5px] text-zinc-500 text-center">
                还差：先在上方导入实景底图
              </p>
            )}
          </div>
        ) : (
          <Suspense fallback={null}>
            <AiGenPanel onPersistPatch={onPersistPatch} onOpenSettings={onOpenSettings} />
          </Suspense>
        )}
      </SectionCard>
    </>
  );
};
