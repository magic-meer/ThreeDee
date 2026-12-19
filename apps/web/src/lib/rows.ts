import type { KeyboardEvent, MouseEvent } from "react";

/** A drag-to-select inside the row must not navigate when the mouse is released. */
function selectionActive(): boolean {
  const selection = window.getSelection();
  return selection !== null && !selection.isCollapsed;
}

export const clickableRowClass =
  "cursor-pointer focus-visible:outline focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-neutral-900";

/**
 * Props that make a whole table row activate like its primary link.
 * Nested controls must stopPropagation so their own click does not navigate.
 */
export function rowActivation(onActivate: () => void) {
  return {
    tabIndex: 0,
    onClick: (event: MouseEvent<HTMLElement>) => {
      if (event.button !== 0 || selectionActive()) return;
      onActivate();
    },
    onKeyDown: (event: KeyboardEvent<HTMLElement>) => {
      // Keys pressed inside a nested control belong to that control.
      if (event.target !== event.currentTarget) return;
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        onActivate();
      }
    },
  };
}
