import { Fragment, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";

export type StageState = "done" | "current" | "failed" | "cancelled" | "unknown";

export interface StageRow {
  name: string;
  state: StageState;
}

export interface PackedStageRow {
  /** Indices into the stage list, in reading order. */
  items: number[];
  /** ltr on even rows, rtl on odd rows: the snake continues where the last row ended. */
  direction: "ltr" | "rtl";
}

export const ROW_GAP_PX = 6;
export const CONNECTOR_WIDTH_PX = 24;

/**
 * Greedy serpentine packing: a row keeps items while they fit, a single item
 * always fits (so extreme narrow widths degrade to one item per row), and the
 * direction alternates per row.
 */
export function packStageRows(
  itemWidths: number[],
  containerWidth: number,
  gap: number = ROW_GAP_PX,
  connectorWidth: number = CONNECTOR_WIDTH_PX,
): PackedStageRow[] {
  const rows: PackedStageRow[] = [];
  let row: number[] = [];
  let rowWidth = 0;
  const flush = () => {
    if (row.length === 0) return;
    rows.push({ items: row, direction: rows.length % 2 === 0 ? "ltr" : "rtl" });
    row = [];
    rowWidth = 0;
  };
  itemWidths.forEach((raw, index) => {
    const width = Math.max(raw, 0);
    const extra = gap * 2 + connectorWidth + width;
    if (row.length > 0 && rowWidth + extra > containerWidth) flush();
    rowWidth += row.length === 0 ? width : extra;
    row.push(index);
  });
  flush();
  return rows;
}

export function stageIcon(state: StageState): string {
  switch (state) {
    case "done":
      return "✓";
    case "current":
      return "●";
    case "failed":
      return "✕";
    case "cancelled":
      return "–";
    case "unknown":
      return "·";
  }
}

export function stageText(state: StageState): string {
  switch (state) {
    case "done":
      return "text-green-700 dark:text-green-400";
    case "current":
      return "font-semibold text-blue-700 dark:text-blue-300";
    case "failed":
      return "font-semibold text-red-700 dark:text-red-400";
    case "cancelled":
      return "text-gray-600 dark:text-gray-400";
    case "unknown":
      return "text-gray-400 dark:text-gray-500";
  }
}

export function stageNote(state: StageState): string {
  switch (state) {
    case "done":
      return "";
    case "current":
      return "current";
    case "failed":
      return "failed here";
    case "cancelled":
      return "cancelled here";
    case "unknown":
      return "not reported";
  }
}

function stateLabel(state: StageState): string {
  switch (state) {
    case "done":
      return "completed";
    case "current":
      return "current stage";
    case "failed":
      return "failed here";
    case "cancelled":
      return "cancelled here";
    case "unknown":
      return "not reported";
  }
}

function stageCircle(state: StageState): string {
  switch (state) {
    case "done":
      return "border-green-600 bg-green-50 text-green-700 dark:border-green-500 dark:bg-green-950 dark:text-green-300";
    case "current":
      return "ladder-pulse border-blue-600 bg-blue-50 text-blue-700 dark:border-blue-400 dark:bg-blue-950 dark:text-blue-300";
    case "failed":
      return "border-red-600 bg-red-50 text-red-700 dark:border-red-500 dark:bg-red-950 dark:text-red-300";
    case "cancelled":
      return "border-gray-500 bg-gray-100 text-gray-700 dark:border-gray-400 dark:bg-neutral-800 dark:text-gray-300";
    case "unknown":
      return "border-gray-300 bg-white text-gray-400 dark:border-neutral-700 dark:bg-neutral-900 dark:text-neutral-500";
  }
}

/** Connector color follows the item it leads INTO. */
function connectorText(state: StageState): string {
  switch (state) {
    case "done":
      return "text-green-600 dark:text-green-400";
    case "current":
      return "text-blue-600 dark:text-blue-400";
    case "failed":
      return "text-red-600 dark:text-red-400";
    case "cancelled":
      return "text-gray-500 dark:text-gray-400";
    case "unknown":
      return "text-gray-300 dark:text-gray-600";
  }
}

// Self-contained so the ladder needs no shared stylesheet edits. Reduced motion
// turns both animations off; the state is still readable from color and text.
const LADDER_STYLES = `
@keyframes ladder-pulse {
  0%, 100% { box-shadow: 0 0 0 0 rgba(37, 99, 235, 0.45); }
  50% { box-shadow: 0 0 0 5px rgba(37, 99, 235, 0); }
}
.ladder-pulse { animation: ladder-pulse 1.8s ease-in-out infinite; }
@keyframes ladder-dash { to { background-position-x: 8px; } }
.ladder-line { flex: 1 1 0%; height: 2px; border-radius: 9999px; background: currentColor; }
.ladder-flow {
  background: repeating-linear-gradient(90deg, currentColor 0 4px, transparent 4px 8px);
  animation: ladder-dash 0.5s linear infinite;
}
.ladder-flow-rtl { animation-direction: reverse; }
@media (prefers-reduced-motion: reduce) {
  .ladder-pulse, .ladder-flow { animation: none; }
}
`;

function Connector({ direction, nextState }: { direction: "ltr" | "rtl"; nextState: StageState }) {
  const animated = nextState === "current";
  return (
    <span aria-hidden="true" className={`flex w-6 shrink-0 items-center ${connectorText(nextState)}`}>
      {direction === "ltr" ? (
        <>
          <span className={`ladder-line ${animated ? "ladder-flow" : ""}`} />
          <span className="text-[10px] leading-none">▸</span>
        </>
      ) : (
        <>
          <span className="text-[10px] leading-none">◂</span>
          <span className={`ladder-line ${animated ? "ladder-flow ladder-flow-rtl" : ""}`} />
        </>
      )}
    </span>
  );
}

export default function StageLadder({ stages }: { stages: StageRow[] }) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const itemRefs = useRef<Array<HTMLDivElement | null>>([]);
  const [containerWidth, setContainerWidth] = useState(0);
  const [itemWidths, setItemWidths] = useState<number[]>([]);

  // Measure before paint so the first painted frame is already packed.
  useLayoutEffect(() => {
    const node = containerRef.current;
    if (node) setContainerWidth((prev) => (prev === node.clientWidth ? prev : node.clientWidth));
    const widths = stages.map((_, index) => itemRefs.current[index]?.offsetWidth ?? 0);
    setItemWidths((prev) =>
      prev.length === widths.length && prev.every((width, index) => width === widths[index])
        ? prev
        : widths,
    );
  }, [stages, containerWidth]);

  useEffect(() => {
    const node = containerRef.current;
    if (!node || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(() => {
      setContainerWidth((prev) => (prev === node.clientWidth ? prev : node.clientWidth));
    });
    observer.observe(node);
    return () => observer.disconnect();
  }, []);

  const rows = useMemo(() => {
    if (stages.length === 0) return [];
    const measured = containerWidth > 0 && itemWidths.length === stages.length;
    if (!measured) {
      // Until measurement lands, one row beats flashing a one-per-row layout.
      return [{ items: stages.map((_, index) => index), direction: "ltr" as const }];
    }
    return packStageRows(itemWidths, containerWidth);
  }, [containerWidth, itemWidths, stages]);

  return (
    <>
      <style>{LADDER_STYLES}</style>
      <div
        ref={containerRef}
        role="list"
        aria-label="Run stage progress"
        className="flex w-full flex-col gap-1.5"
      >
        {rows.map((row, rowIndex) => {
          const nextRow = rows[rowIndex + 1];
          return (
            <div key={rowIndex} className="flex flex-col gap-1">
              <div
                className={`flex items-center gap-1.5 ${
                  row.direction === "rtl" ? "flex-row-reverse" : ""
                }`}
              >
                {row.items.map((itemIndex, position) => {
                  const stage = stages[itemIndex];
                  const next = row.items[position + 1];
                  return (
                    <Fragment key={stage.name}>
                      <div
                        ref={(node) => {
                          itemRefs.current[itemIndex] = node;
                        }}
                        role="listitem"
                        aria-label={`${stage.name}: ${stateLabel(stage.state)}`}
                        className="flex shrink-0 items-center gap-1.5 whitespace-nowrap"
                      >
                        <span
                          className={`flex h-5 w-5 shrink-0 items-center justify-center rounded-full border font-mono text-[10px] leading-none transition-colors duration-300 ${stageCircle(stage.state)}`}
                        >
                          <span aria-hidden="true">{stageIcon(stage.state)}</span>
                        </span>
                        <span
                          className={`text-xs transition-colors duration-300 ${stageText(stage.state)}`}
                        >
                          {stage.name}
                        </span>
                        {stageNote(stage.state) && (
                          <span className="text-[10px] uppercase tracking-wide text-gray-500 dark:text-gray-400">
                            {stageNote(stage.state)}
                          </span>
                        )}
                      </div>
                      {next !== undefined && (
                        <Connector direction={row.direction} nextState={stages[next].state} />
                      )}
                    </Fragment>
                  );
                })}
              </div>
              {nextRow && (
                <div
                  aria-hidden="true"
                  className={`flex px-2 ${row.direction === "ltr" ? "justify-end" : "justify-start"}`}
                >
                  <span
                    className={`text-[10px] leading-none ${connectorText(stages[nextRow.items[0]].state)}`}
                  >
                    ▼
                  </span>
                </div>
              )}
            </div>
          );
        })}
      </div>
    </>
  );
}
