// Self-check for the serpentine row packing of the stage ladder.
// Run with: bun fixtures/check-stage-ladder-layout.ts
import { packStageRows } from "../src/components/stage-ladder";
import type { PackedStageRow } from "../src/components/stage-ladder";

const GAP = 6;
const CONNECTOR = 24;
const UNIT = 100;

let checks = 0;
function assert(condition: boolean, label: string) {
  checks += 1;
  if (!condition) {
    console.error("FAIL:", label);
    process.exit(1);
  }
}

const widths = (count: number) => Array.from({ length: count }, () => UNIT);
const rowWidth = (count: number) => count * UNIT + (count - 1) * (GAP * 2 + CONNECTOR);
const same = (a: number[], b: number[]) => JSON.stringify(a) === JSON.stringify(b);
const usedWidth = (row: PackedStageRow, all: number[]) =>
  row.items.reduce((sum, index) => sum + all[index], 0) + (row.items.length - 1) * (GAP * 2 + CONNECTOR);

// Wide container: 7 items fit in 1000px, the eighth wraps to row 2.
let rows = packStageRows(widths(8), 1000);
assert(rows.length === 2, `1000px packs 8x100px into 2 rows (got ${rows.length})`);
assert(same(rows[0].items, [0, 1, 2, 3, 4, 5, 6]), "row 1 holds items 0-6 in order");
assert(same(rows[1].items, [7]), "row 2 holds item 7");
assert(rows[0].direction === "ltr" && rows[1].direction === "rtl", "directions alternate ltr -> rtl");

// Exact fit stays on one row; one pixel less wraps.
assert(packStageRows(widths(7), rowWidth(7)).length === 1, "exact fit stays on one row");
assert(packStageRows(widths(7), rowWidth(7) - 1).length === 2, "one pixel less wraps");

// Snake continuity: rows concatenate back to reading order and alternate.
rows = packStageRows(widths(10), rowWidth(3));
assert(same(rows.flatMap((row) => row.items), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]), "rows concatenate to 0-9");
rows.forEach((row, index) => {
  assert(row.direction === (index % 2 === 0 ? "ltr" : "rtl"), `row ${index} alternates direction`);
});

// Extreme narrow: one item per row, directions still alternate.
rows = packStageRows(widths(5), 90);
assert(rows.length === 5, `90px packs 5x100px into 5 rows (got ${rows.length})`);
assert(rows.every((row) => row.items.length === 1), "extreme narrow is one item per row");
assert(
  rows.map((row) => row.direction).join(",") === "ltr,rtl,ltr,rtl,ltr",
  "narrow rows alternate ltr,rtl,ltr,rtl,ltr",
);

// Empty input packs to no rows.
assert(packStageRows([], 500).length === 0, "no items packs to no rows");

// Mixed widths: every row fits and every item appears exactly once.
const mixed = [150, 40, 40, 40, 40, 40];
rows = packStageRows(mixed, 300);
assert(rows.every((row) => usedWidth(row, mixed) <= 300), "mixed rows never exceed the container");
assert(same(rows.flatMap((row) => row.items), [0, 1, 2, 3, 4, 5]), "mixed rows keep every item once");
assert(same(rows[0].items, [0, 1]), `mixed row 1 is [0,1] (got [${rows[0].items}])`);

console.log(`PASS ${checks} checks`);
