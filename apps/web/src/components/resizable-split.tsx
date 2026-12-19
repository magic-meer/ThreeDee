import { useRef, useState } from "react";
import type { CSSProperties, KeyboardEvent, PointerEvent, ReactNode } from "react";

const DEFAULT_RATIO = 0.5;
const MIN_PANEL_PX = 280;
const KEYBOARD_STEP = 0.02;

function readStoredRatio(key: string, fallback: number): number {
  try {
    const raw = window.localStorage.getItem(key);
    const value = raw === null ? Number.NaN : Number(raw);
    return Number.isFinite(value) && value > 0 && value < 1 ? value : fallback;
  } catch {
    return fallback;
  }
}

function storeRatio(key: string, ratio: number) {
  try {
    window.localStorage.setItem(key, String(ratio));
  } catch {
    // Storage can be unavailable (private mode); the split still works this session.
  }
}

function clampRatio(ratio: number, width: number): number {
  if (!Number.isFinite(width) || width <= 0) return Math.min(0.9, Math.max(0.1, ratio));
  const min = Math.min(0.9, MIN_PANEL_PX / width);
  const max = Math.max(min, 1 - MIN_PANEL_PX / width);
  return Math.min(max, Math.max(min, ratio));
}

interface ResizableSplitProps {
  start: ReactNode;
  end: ReactNode;
  storageKey: string;
  defaultRatio?: number;
  className?: string;
}

/**
 * Side-by-side panels with a draggable divider at xl and up; stacked below.
 * The ratio is persisted in localStorage and reset by double-clicking the divider.
 */
export default function ResizableSplit({
  start,
  end,
  storageKey,
  defaultRatio = DEFAULT_RATIO,
  className = "",
}: ResizableSplitProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const draggingRef = useRef(false);
  const [ratio, setRatio] = useState(() => readStoredRatio(storageKey, defaultRatio));
  const ratioRef = useRef(ratio);

  function updateRatio(next: number) {
    ratioRef.current = next;
    setRatio(next);
  }

  function commitRatio(next: number) {
    updateRatio(next);
    storeRatio(storageKey, next);
  }

  function ratioAt(clientX: number): number {
    const rect = containerRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0) return ratioRef.current;
    return clampRatio((clientX - rect.left) / rect.width, rect.width);
  }

  function handlePointerDown(event: PointerEvent<HTMLDivElement>) {
    if (event.button !== 0) return;
    event.preventDefault();
    draggingRef.current = true;
    event.currentTarget.setPointerCapture(event.pointerId);
  }

  function handlePointerMove(event: PointerEvent<HTMLDivElement>) {
    if (!draggingRef.current) return;
    updateRatio(ratioAt(event.clientX));
  }

  function endDrag(event: PointerEvent<HTMLDivElement>) {
    if (!draggingRef.current) return;
    draggingRef.current = false;
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
    storeRatio(storageKey, ratioRef.current);
  }

  function resetRatio() {
    commitRatio(defaultRatio);
  }

  function handleKeyDown(event: KeyboardEvent<HTMLDivElement>) {
    let next: number | null = null;
    if (event.key === "ArrowLeft") next = ratioRef.current - KEYBOARD_STEP;
    else if (event.key === "ArrowRight") next = ratioRef.current + KEYBOARD_STEP;
    else if (event.key === "Home") next = 0;
    else if (event.key === "End") next = 1;
    if (next === null) return;
    event.preventDefault();
    const width = containerRef.current?.getBoundingClientRect().width ?? 0;
    commitRatio(clampRatio(next, width));
  }

  return (
    <div
      ref={containerRef}
      className={`flex min-h-0 flex-col gap-3 xl:flex-row xl:gap-0 ${className}`}
      style={{ "--split": `${ratio * 100}%` } as CSSProperties}
    >
      <div className="flex min-h-0 min-w-0 flex-col xl:min-w-[280px] xl:shrink xl:grow-0 xl:basis-[var(--split)]">
        {start}
      </div>
      <div
        role="separator"
        aria-orientation="vertical"
        aria-label="Resize runs and datasets panels"
        aria-valuenow={Math.round(ratio * 100)}
        aria-valuemin={0}
        aria-valuemax={100}
        tabIndex={0}
        title="Drag to resize · double-click to reset"
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={endDrag}
        onPointerCancel={endDrag}
        onDoubleClick={resetRatio}
        onKeyDown={handleKeyDown}
        className="group hidden w-2 shrink-0 cursor-col-resize touch-none select-none items-stretch justify-center focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-neutral-900 dark:focus-visible:ring-neutral-100 xl:flex"
      >
        <span
          aria-hidden
          className="w-px bg-neutral-200 dark:bg-neutral-700 transition-colors group-hover:bg-neutral-400 dark:group-hover:bg-neutral-500 group-focus-visible:bg-neutral-900 dark:group-focus-visible:bg-neutral-100"
        />
      </div>
      <div className="flex min-h-0 min-w-0 flex-col xl:min-w-[280px] xl:shrink xl:grow xl:basis-[280px]">
        {end}
      </div>
    </div>
  );
}
