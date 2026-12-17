/**
 * Client-side image normalization: decode each picked image and re-encode it
 * as a uniformly sized JPEG before upload, so every file the worker receives
 * is splatfacto-compatible regardless of its original format.
 */

export const DEFAULT_MAX_SIDE = 1600;
export const MAX_SIDE_CHOICES = [800, 1200, 1600] as const;
export const JPEG_QUALITY = 0.92;

// Extensions we accept from the picker and drag-drop. The converter decides
// what can actually be decoded (HEIC, for example, usually cannot).
const IMAGE_EXTENSIONS = new Set([
  ".png",
  ".jpg",
  ".jpeg",
  ".webp",
  ".gif",
  ".bmp",
  ".avif",
  ".tif",
  ".tiff",
  ".heic",
  ".heif",
]);

export type ImageStatus = "pending" | "converting" | "ready" | "error";

export interface PreparedImage {
  id: string;
  file: File;
  previewUrl: string;
  status: ImageStatus;
  converted?: File;
  width?: number;
  height?: number;
  error?: string;
}

export interface ImageSummary {
  total: number;
  pending: number;
  converting: number;
  ready: number;
  failed: number;
  convertedBytes: number;
  failures: Array<{ name: string; error: string }>;
}

export interface ConvertedImage {
  file: File;
  width: number;
  height: number;
}

export function extensionOf(name: string): string {
  const index = name.lastIndexOf(".");
  return index === -1 ? "" : name.slice(index).toLowerCase();
}

export function isImageFile(file: { name: string; type?: string }): boolean {
  if (file.type && file.type.startsWith("image/")) return true;
  return IMAGE_EXTENSIONS.has(extensionOf(file.name));
}

/** Scale a decoded image down to fit inside maxSide; never upscale. */
export function targetSize(
  width: number,
  height: number,
  maxSide: number,
): { width: number; height: number } {
  if (
    !Number.isFinite(width) ||
    !Number.isFinite(height) ||
    width <= 0 ||
    height <= 0 ||
    !Number.isFinite(maxSide) ||
    maxSide <= 0
  ) {
    return { width: 0, height: 0 };
  }
  const longest = Math.max(width, height);
  if (longest <= maxSide) {
    return { width: Math.round(width), height: Math.round(height) };
  }
  const scale = maxSide / longest;
  return {
    width: Math.max(1, Math.round(width * scale)),
    height: Math.max(1, Math.round(height * scale)),
  };
}

/** The upload filename after re-encoding: same stem, always a .jpg suffix. */
export function jpegFilename(name: string): string {
  const index = name.lastIndexOf(".");
  const stem = index > 0 ? name.slice(0, index) : name;
  return `${stem || "image"}.jpg`;
}

export function summarizeImages(images: PreparedImage[]): ImageSummary {
  const summary: ImageSummary = {
    total: images.length,
    pending: 0,
    converting: 0,
    ready: 0,
    failed: 0,
    convertedBytes: 0,
    failures: [],
  };
  for (const image of images) {
    if (image.status === "ready") {
      summary.ready += 1;
      summary.convertedBytes += image.converted?.size ?? 0;
    } else if (image.status === "error") {
      summary.failed += 1;
      summary.failures.push({
        name: image.file.name,
        error: image.error ?? "unknown error",
      });
    } else if (image.status === "converting") {
      summary.converting += 1;
    } else {
      summary.pending += 1;
    }
  }
  return summary;
}

/**
 * Decode one image, scale it to fit maxSide and re-encode it as JPEG.
 *
 * The decoded bitmap and the canvas backing store are released before the
 * promise settles, so converting hundreds of images sequentially does not
 * accumulate GPU/CPU memory.
 */
export async function convertToJpeg(
  file: File,
  maxSide: number = DEFAULT_MAX_SIDE,
): Promise<ConvertedImage> {
  if (file.size === 0) throw new Error("empty file");

  let bitmap: ImageBitmap;
  try {
    // Respect EXIF orientation so portrait photos are not rotated.
    bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
  } catch {
    try {
      bitmap = await createImageBitmap(file);
    } catch {
      throw new Error("unsupported or corrupt image format");
    }
  }

  try {
    const size = targetSize(bitmap.width, bitmap.height, maxSide);
    if (size.width === 0 || size.height === 0) {
      throw new Error("image has no pixels");
    }
    const canvas = document.createElement("canvas");
    canvas.width = size.width;
    canvas.height = size.height;
    try {
      const context = canvas.getContext("2d");
      if (!context) throw new Error("canvas 2D context is unavailable");
      context.drawImage(bitmap, 0, 0, size.width, size.height);
      const blob = await new Promise<Blob | null>((resolve) =>
        canvas.toBlob(resolve, "image/jpeg", JPEG_QUALITY),
      );
      if (!blob) throw new Error("JPEG encoding failed");
      return {
        file: new File([blob], jpegFilename(file.name), {
          type: "image/jpeg",
          lastModified: file.lastModified,
        }),
        width: size.width,
        height: size.height,
      };
    } finally {
      // Zeroing the canvas releases its backing store immediately.
      canvas.width = 0;
      canvas.height = 0;
    }
  } finally {
    bitmap.close();
  }
}
