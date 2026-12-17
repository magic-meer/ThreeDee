/**
 * Pure-helper checks for src/lib/image-prep.ts, runnable without a DOM:
 *
 *   bun fixtures/check-image-prep.ts
 *
 * JPEG re-encoding itself needs a browser canvas, so only the pure helpers
 * (filtering, max-side math, filename mapping, status aggregation) are tested.
 */
import {
  extensionOf,
  isImageFile,
  jpegFilename,
  summarizeImages,
  targetSize,
} from "../src/lib/image-prep";
import type { PreparedImage } from "../src/lib/image-prep";

let checks = 0;
function check(condition: boolean, message: string): void {
  checks += 1;
  if (!condition) throw new Error(`FAILED: ${message}`);
}

// --- extensionOf ------------------------------------------------------------
check(extensionOf("photo.PNG") === ".png", "extension is lowercased");
check(extensionOf("no-extension") === "", "missing extension is empty");
check(extensionOf("archive.tar.gz") === ".gz", "only the last suffix counts");

// --- isImageFile ------------------------------------------------------------
check(isImageFile({ name: "a.png", type: "" }), "png accepted by extension");
check(isImageFile({ name: "a.heic", type: "" }), "heic accepted by extension (may fail conversion)");
check(isImageFile({ name: "blob", type: "image/webp" }), "image/* accepted by mime type");
check(!isImageFile({ name: "notes.txt", type: "text/plain" }), "text file rejected");
check(!isImageFile({ name: "archive.zip", type: "application/zip" }), "zip rejected");

// --- targetSize -------------------------------------------------------------
const landscape = targetSize(4000, 3000, 1600);
check(landscape.width === 1600 && landscape.height === 1200, "landscape scaled to 1600x1200");
const portrait = targetSize(3000, 4000, 1600);
check(portrait.width === 1200 && portrait.height === 1600, "portrait scaled to 1200x1600");
const small = targetSize(640, 480, 1600);
check(small.width === 640 && small.height === 480, "small image is never upscaled");
const skinny = targetSize(1, 10000, 1600);
check(skinny.width === 1 && skinny.height === 1600, "extreme aspect keeps at least one pixel");
const square = targetSize(2000, 2000, 1200);
check(square.width === 1200 && square.height === 1200, "square fits max side exactly");
const invalid = targetSize(0, 100, 1600);
check(invalid.width === 0 && invalid.height === 0, "zero dimension is rejected");

// --- jpegFilename -----------------------------------------------------------
check(jpegFilename("IMG_1.png") === "IMG_1.jpg", "png becomes jpg");
check(jpegFilename("photo.HEIC") === "photo.jpg", "heic becomes jpg");
check(jpegFilename("already.jpeg") === "already.jpg", "jpeg becomes jpg");
check(jpegFilename("noext") === "noext.jpg", "missing extension gets .jpg");

// --- summarizeImages --------------------------------------------------------
function image(
  id: string,
  name: string,
  status: PreparedImage["status"],
  extra: Partial<PreparedImage> = {},
): PreparedImage {
  return {
    id,
    file: { name } as File,
    previewUrl: `blob:${id}`,
    status,
    ...extra,
  };
}
const summary = summarizeImages([
  image("1", "a.png", "ready", { converted: { size: 100 } as File }),
  image("2", "b.png", "ready", { converted: { size: 250 } as File }),
  image("3", "c.heic", "error", { error: "unsupported or corrupt image format" }),
  image("4", "d.png", "converting"),
  image("5", "e.png", "pending"),
]);
check(summary.total === 5, "summary counts every image");
check(summary.ready === 2 && summary.failed === 1, "summary counts ready and failed");
check(summary.converting === 1 && summary.pending === 1, "summary counts in-flight images");
check(summary.convertedBytes === 350, "summary sums converted bytes");
check(
  summary.failures.length === 1 &&
    summary.failures[0].name === "c.heic" &&
    summary.failures[0].error.includes("unsupported"),
  "summary reports each failure with its reason",
);

console.log(`PASS ${checks} checks`);
console.log(
  `  targetSize: 4000x3000 -> ${landscape.width}x${landscape.height}, 3000x4000 -> ${portrait.width}x${portrait.height}`,
);
console.log(`  summary: ${summary.ready} ready, ${summary.failed} failed, ${summary.convertedBytes} bytes`);
