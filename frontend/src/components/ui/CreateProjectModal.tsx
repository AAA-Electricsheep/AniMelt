import React, { useEffect, useRef, useState } from "react";
import { X } from "lucide-react";

interface CreateProjectModalProps {
  open: boolean;
  defaultName: string;
  onClose: () => void;
  onCreate: (name: string) => Promise<void>;
}

export const CreateProjectModal: React.FC<CreateProjectModalProps> = ({
  open,
  defaultName,
  onClose,
  onCreate,
}) => {
  const [name, setName] = useState(defaultName);
  const [submitting, setSubmitting] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!open) return;
    setName(defaultName);
    const id = window.setTimeout(() => {
      inputRef.current?.focus();
      inputRef.current?.select();
    }, 20);
    return () => window.clearTimeout(id);
  }, [open, defaultName]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = name.trim();
    if (!trimmed || submitting) return;
    setSubmitting(true);
    try {
      await onCreate(trimmed);
      onClose();
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 bg-black/70 backdrop-blur-[2px] flex items-center justify-center p-4"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <form
        onSubmit={handleSubmit}
        className="w-full max-w-sm rounded-xl bg-[#18181b] border border-white/[0.1] shadow-2xl overflow-hidden text-xs"
      >
        <div className="px-4 py-3 border-b border-white/[0.07] flex items-center justify-between">
          <h2 className="font-semibold text-[13px] text-zinc-100">新建工程</h2>
          <button
            type="button"
            onClick={onClose}
            className="p-1 rounded-md hover:bg-white/[0.07] text-zinc-400 hover:text-zinc-200 transition"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-4 space-y-2">
          <label className="block text-[11px] text-zinc-400">工程名称</label>
          <input
            ref={inputRef}
            type="text"
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="例如：秋叶原夜景融合"
            className="w-full bg-[#111113] border border-white/[0.1] focus:border-zinc-400 rounded-md px-3 py-2 text-xs text-zinc-100 placeholder:text-zinc-600 focus:outline-none transition"
          />
        </div>

        <div className="px-4 py-3 border-t border-white/[0.07] bg-black/20 flex justify-end gap-2">
          <button
            type="button"
            onClick={onClose}
            className="px-3 py-1.5 rounded-md bg-white/[0.06] hover:bg-white/[0.11] text-zinc-300 transition"
          >
            取消
          </button>
          <button
            type="submit"
            disabled={!name.trim() || submitting}
            className="px-4 py-1.5 rounded-md bg-zinc-100 hover:bg-white disabled:opacity-40 text-zinc-950 font-medium transition"
          >
            {submitting ? "创建中..." : "创建"}
          </button>
        </div>
      </form>
    </div>
  );
};
