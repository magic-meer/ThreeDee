import { useEffect, useRef, useState } from "react";
import type { ChangeEvent, DragEvent } from "react";
import { Link, useParams } from "react-router-dom";
import {
  createDataset,
  createRun,
  datasetRunnableReason,
  datasetStatusLabel,
  errorMessage,
  getKaggleStatus,
  isDatasetRunnable,
  listDatasets,
  uploadDatasetFiles,
} from "../lib/api";
import type { Dataset, KaggleStatus, Run, UploadResult } from "../lib/api";
import KaggleStatusPanel, { kaggleDispatchBlockedReason } from "../components/kaggle-status";
import { formatBytes } from "../lib/format";
import { describeEstimate, estimateRun } from "../lib/estimate";
import {
  DEFAULT_MAX_SIDE,
  MAX_SIDE_CHOICES,
  convertToJpeg,
  extensionOf,
  isImageFile,
  summarizeImages,
} from "../lib/image-prep";
import type { PreparedImage } from "../lib/image-prep";

const ACCEPT_ATTR = "image/*,.heic,.heif,video/*,.mp4,.mov,.m4v,.avi,.mkv,.webm";
const VIDEO_EXTENSIONS = new Set([".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"]);
// Client-side guards mirror the backend defaults; the API enforces the real limits.
const MAX_FILES = 500;
const MAX_FILE_BYTES = 2048 * 1024 * 1024;

function isVideoFile(file: { name: string; type?: string }): boolean {
  if (file.type && file.type.startsWith("video/")) return true;
  return VIDEO_EXTENSIONS.has(extensionOf(file.name));
}

const METHODS = [
  {
    value: "splatfacto",
    label: "Splatfacto",
    hint: "Gaussian splats - recommended for speed.",
  },
  {
    value: "nerfacto",
    label: "Nerfacto",
    hint: "Neural field - slower, denser reconstruction.",
  },
] as const;

const ITERATION_PRESETS = [
  { value: 1000, hint: "" },
  { value: 3000, hint: "recommended quick" },
  { value: 20000, hint: "recommended quality" },
] as const;

const RECOMMENDED_STRIDE = 4;
// Extracted video frames are already dense; striding them again starves COLMAP.
const RECOMMENDED_VIDEO_STRIDE = 1;
const RECOMMENDED_MAX_SIDE = 1200;
const DEFAULT_SMOKE_STRIDE = 8;

// Video capture treatment; the driver enforces the same ranges (1..60, 1..1000).
// A 60 fps phone source can be sampled at 15/30/60; 15 suits handheld motion.
const VIDEO_FPS_CHOICES = [2, 4, 8, 15, 30, 60] as const;
const RECOMMENDED_VIDEO_FPS = 15;
const VIDEO_MAX_FRAME_CHOICES = [100, 300, 600, 1000] as const;
const RECOMMENDED_VIDEO_MAX_FRAMES = 300;

function fileKey(file: File): string {
  return `${file.webkitRelativePath || file.name}:${file.size}:${file.lastModified}`;
}

function readDirectoryEntries(reader: FileSystemDirectoryReader): Promise<FileSystemEntry[]> {
  return new Promise((resolve, reject) => reader.readEntries(resolve, reject));
}

async function filesFromEntry(entry: FileSystemEntry): Promise<File[]> {
  if (entry.isFile) {
    return [
      await new Promise<File>((resolve, reject) =>
        (entry as FileSystemFileEntry).file(resolve, reject),
      ),
    ];
  }
  if (entry.isDirectory) {
    const reader = (entry as FileSystemDirectoryEntry).createReader();
    const collected: File[] = [];
    // readEntries returns batches; an empty batch means the directory is done.
    for (;;) {
      const children = await readDirectoryEntries(reader);
      if (children.length === 0) break;
      for (const child of children) collected.push(...(await filesFromEntry(child)));
    }
    return collected;
  }
  return [];
}

function statusLabel(image: PreparedImage): string {
  switch (image.status) {
    case "pending":
      return "pending";
    case "converting":
      return "converting…";
    case "ready":
      return "ready";
    case "error":
      return "failed";
  }
}

function statusClasses(image: PreparedImage): string {
  switch (image.status) {
    case "pending":
      return "text-gray-500 dark:text-gray-400";
    case "converting":
      return "text-blue-700 dark:text-blue-300";
    case "ready":
      return "text-green-700 dark:text-green-300";
    case "error":
      return "text-red-700 dark:text-red-300";
  }
}

export default function UploadPage() {
  const { projectId } = useParams();
  const filesInputRef = useRef<HTMLInputElement | null>(null);
  const folderInputRef = useRef<HTMLInputElement | null>(null);

  const [images, setImages] = useState<PreparedImage[]>([]);
  const imagesRef = useRef<PreparedImage[]>([]);
  const [video, setVideo] = useState<File | null>(null);
  const videoRef = useRef<File | null>(null);
  const urlsRef = useRef<Set<string>>(new Set());
  const nextIdRef = useRef(1);
  const queueRef = useRef<string[]>([]);
  const runningRef = useRef(false);
  const pausedRef = useRef(false);

  const [dragging, setDragging] = useState(false);
  const [notices, setNotices] = useState<string[]>([]);
  const [converting, setConverting] = useState(false);
  const [paused, setPaused] = useState(false);
  const [convertMaxSide, setConvertMaxSide] = useState<number>(DEFAULT_MAX_SIDE);
  const convertMaxSideRef = useRef(convertMaxSide);

  const [busy, setBusy] = useState(false);
  const [dataset, setDataset] = useState<Dataset | null>(null);
  const [datasetImageCount, setDatasetImageCount] = useState(0);
  const [availableDatasets, setAvailableDatasets] = useState<Dataset[]>([]);
  const [datasetsError, setDatasetsError] = useState<string | null>(null);
  const [runDatasetId, setRunDatasetId] = useState("");
  const [uploadResult, setUploadResult] = useState<UploadResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [method, setMethod] = useState<string>("splatfacto");
  const [iterations, setIterations] = useState("3000");
  const [stride, setStride] = useState(RECOMMENDED_STRIDE);
  const [runMaxSide, setRunMaxSide] = useState(RECOMMENDED_MAX_SIDE);
  const [smokeStride, setSmokeStride] = useState(String(DEFAULT_SMOKE_STRIDE));
  const [videoFps, setVideoFps] = useState<number>(RECOMMENDED_VIDEO_FPS);
  const [videoMaxFrames, setVideoMaxFrames] = useState<number>(RECOMMENDED_VIDEO_MAX_FRAMES);
  const [cudaDevice, setCudaDevice] = useState("");
  const [executionTarget, setExecutionTarget] = useState<"local" | "kaggle">("local");
  const [kaggleStatus, setKaggleStatus] = useState<KaggleStatus | null>(null);
  const [kaggleError, setKaggleError] = useState<string | null>(null);
  const [runBusy, setRunBusy] = useState(false);
  const [runError, setRunError] = useState<string | null>(null);
  const [createdRun, setCreatedRun] = useState<Run | null>(null);

  useEffect(() => {
    // webkitdirectory is not in React's input types; set it on the real node.
    folderInputRef.current?.setAttribute("webkitdirectory", "");
    folderInputRef.current?.setAttribute("directory", "");
  }, []);

  useEffect(() => {
    return () => {
      for (const url of urlsRef.current) URL.revokeObjectURL(url);
      urlsRef.current.clear();
    };
  }, []);

  useEffect(() => {
    let cancelled = false;
    getKaggleStatus()
      .then((status) => {
        if (!cancelled) setKaggleStatus(status);
      })
      .catch((err) => {
        if (!cancelled) setKaggleError(errorMessage(err));
      });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (!projectId) return;
    let cancelled = false;
    listDatasets(projectId)
      .then((next) => {
        if (cancelled) return;
        setAvailableDatasets(next);
        setRunDatasetId(next.find(isDatasetRunnable)?.id ?? "");
      })
      .catch((err) => {
        if (!cancelled) setDatasetsError(errorMessage(err));
      });
    return () => {
      cancelled = true;
    };
  }, [projectId]);

  // Every known dataset is listed; only ones with usable stored files can run.
  const runDatasets = [...availableDatasets];
  if (dataset && !runDatasets.some((item) => item.id === dataset.id)) {
    runDatasets.unshift({
      ...dataset,
      image_count: datasetImageCount,
      // The in-session counts are fresher than any earlier server status.
      effective_status: undefined,
      storage_present: undefined,
      stored_file_count: undefined,
    });
  }
  const runnableDatasets = runDatasets.filter(isDatasetRunnable);
  const runDataset =
    runDatasets.find((item) => item.id === runDatasetId && isDatasetRunnable(item)) ??
    runnableDatasets[0] ??
    null;
  // Frame sampling applies to a chosen video file or a selected video capture.
  const videoCapture = video !== null || runDataset?.source_type === "video";
  const recommendedStride = videoCapture ? RECOMMENDED_VIDEO_STRIDE : RECOMMENDED_STRIDE;

  function applyUpdate(id: string, patch: Partial<PreparedImage>) {    imagesRef.current = imagesRef.current.map((item) =>
      item.id === id ? { ...item, ...patch } : item,
    );
    setImages(imagesRef.current);
  }

  async function drainQueue() {
    if (runningRef.current) return;
    runningRef.current = true;
    setConverting(true);
    try {
      while (queueRef.current.length > 0 && !pausedRef.current) {
        const id = queueRef.current.shift();
        if (!id) continue;
        const entry = imagesRef.current.find((item) => item.id === id);
        if (!entry) continue;
        applyUpdate(id, { status: "converting", error: undefined });
        try {
          const converted = await convertToJpeg(entry.file, convertMaxSideRef.current);
          applyUpdate(id, {
            status: "ready",
            converted: converted.file,
            width: converted.width,
            height: converted.height,
            error: undefined,
          });
        } catch (err) {
          applyUpdate(id, { status: "error", error: errorMessage(err) });
        }
      }
    } finally {
      runningRef.current = false;
      setConverting(false);
    }
  }

  function enqueue(ids: string[]) {
    if (ids.length === 0) return;
    queueRef.current.push(...ids);
    void drainQueue();
  }

  function addFiles(incoming: File[]) {
    const problems: string[] = [];
    const next = [...imagesRef.current];
    const added: string[] = [];
    let ignored = 0;

    for (const file of incoming) {
      if (isVideoFile(file)) {
        if (file.size === 0) {
          problems.push(`${file.name}: empty file`);
          continue;
        }
        if (file.size > MAX_FILE_BYTES) {
          problems.push(
            `${file.name}: ${formatBytes(file.size)} exceeds the client limit of ${formatBytes(MAX_FILE_BYTES)}`,
          );
          continue;
        }
        if (next.length > 0) {
          problems.push(
            `${file.name}: a dataset is either images or one video; remove the images first`,
          );
          continue;
        }
        if (videoRef.current) {
          problems.push(
            `${file.name}: only one video per dataset (${videoRef.current.name} is selected)`,
          );
          continue;
        }
        videoRef.current = file;
        setVideo(file);
        continue;
      }
      if (!isImageFile(file)) {
        ignored += 1;
        continue;
      }
      if (videoRef.current) {
        problems.push(
          `${file.name}: a dataset is either images or one video; remove the video first`,
        );
        continue;
      }
      if (file.size === 0) {
        problems.push(`${file.name}: empty file`);
        continue;
      }
      if (file.size > MAX_FILE_BYTES) {
        problems.push(
          `${file.name}: ${formatBytes(file.size)} exceeds the client limit of ${formatBytes(MAX_FILE_BYTES)}`,
        );
        continue;
      }
      if (next.length >= MAX_FILES) {
        problems.push(`${file.name}: skipped, the ${MAX_FILES} file limit was reached`);
        break;
      }
      if (next.some((item) => fileKey(item.file) === fileKey(file))) {
        problems.push(`${file.name}: already selected`);
        continue;
      }
      const previewUrl = URL.createObjectURL(file);
      urlsRef.current.add(previewUrl);
      const id = `img-${nextIdRef.current}`;
      nextIdRef.current += 1;
      next.push({ id, file, previewUrl, status: "pending" });
      added.push(id);
    }

    if (ignored > 0) {
      problems.unshift(`${ignored} non-image file${ignored === 1 ? "" : "s"} ignored`);
    }
    imagesRef.current = next;
    setImages(next);
    setNotices(problems);
    enqueue(added);
  }

  function handleInput(event: ChangeEvent<HTMLInputElement>) {
    if (event.target.files) addFiles(Array.from(event.target.files));
    event.target.value = "";
  }

  function handleDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setDragging(false);
    // Entries must be read synchronously: the DataTransfer is invalid afterwards.
    const entries = Array.from(event.dataTransfer.items ?? [])
      .filter((item) => item.kind === "file")
      .map((item) =>
        typeof item.webkitGetAsEntry === "function" ? item.webkitGetAsEntry() : null,
      )
      .filter((entry): entry is FileSystemEntry => entry !== null);

    if (entries.length === 0) {
      addFiles(Array.from(event.dataTransfer.files));
      return;
    }
    void (async () => {
      const collected: File[] = [];
      for (const entry of entries) collected.push(...(await filesFromEntry(entry)));
      if (collected.length === 0) {
        setNotices(["No files were found in the dropped items."]);
        return;
      }
      addFiles(collected);
    })();
  }

  function revoke(url: string) {
    URL.revokeObjectURL(url);
    urlsRef.current.delete(url);
  }

  function removeImage(id: string) {
    const target = imagesRef.current.find((item) => item.id === id);
    if (target) revoke(target.previewUrl);
    imagesRef.current = imagesRef.current.filter((item) => item.id !== id);
    setImages(imagesRef.current);
  }

  function clearImages() {
    for (const item of imagesRef.current) revoke(item.previewUrl);
    imagesRef.current = [];
    queueRef.current = [];
    pausedRef.current = false;
    videoRef.current = null;
    setVideo(null);
    setPaused(false);
    setImages([]);
    setNotices([]);
  }

  function removeVideo() {
    videoRef.current = null;
    setVideo(null);
  }

  function togglePause() {
    pausedRef.current = !pausedRef.current;
    setPaused(pausedRef.current);
    if (!pausedRef.current) void drainQueue();
  }

  function handleConvertMaxSide(value: number) {
    setConvertMaxSide(value);
    convertMaxSideRef.current = value;
    if (imagesRef.current.length === 0) return;
    // Every file must end up at the same size, so re-queue what is already done.
    imagesRef.current = imagesRef.current.map((item) => ({
      ...item,
      status: "pending",
      converted: undefined,
      width: undefined,
      height: undefined,
      error: undefined,
    }));
    setImages(imagesRef.current);
    enqueue(imagesRef.current.map((item) => item.id));
  }

  async function handleUpload() {
    if (!projectId || busy) return;
    const selectedVideo = videoRef.current;
    const ready = imagesRef.current.filter(
      (item): item is PreparedImage & { converted: File } =>
        item.status === "ready" && item.converted !== undefined,
    );
    if (!selectedVideo && ready.length === 0) return;
    setBusy(true);
    setError(null);
    try {
      let target = dataset;
      if (!target) {
        target = await createDataset(projectId, {
          name: `Upload ${new Date().toLocaleString()}`,
          source_type: selectedVideo ? "video" : "images",
        });
        setDataset(target);
        setDatasetImageCount(target.image_count);
      }
      // Images go as normalized JPEGs; a video goes as-is and is split into
      // frames by the worker. Originals never leave the browser for images.
      const result = await uploadDatasetFiles(
        target.id,
        selectedVideo ? [selectedVideo] : ready.map((item) => item.converted),
      );
      setUploadResult(result);
      setDatasetImageCount(result.image_count);
      setRunDatasetId(target.id);
      if (selectedVideo) {
        setDataset({ ...target, source_type: "video", status: "uploaded" });
      }
      setAvailableDatasets((previous) => {
        const sourceType = selectedVideo ? "video" : target.source_type;
        // The upload just stored real files, so the derived status is fresh.
        const fresh: Dataset = {
          ...target,
          source_type: sourceType,
          image_count: result.image_count,
          storage_present: true,
          stored_file_count: selectedVideo ? 1 : result.image_count,
          effective_status: "ready",
        };
        if (!previous.some((item) => item.id === target.id)) {
          return [fresh, ...previous];
        }
        return previous.map((item) => (item.id === target.id ? fresh : item));
      });
      clearImages();
    } catch (err) {
      setError(errorMessage(err));
      setUploadResult(null);
    } finally {
      setBusy(false);
    }
  }

  async function handleCreateRun() {
    if (!projectId || !runDataset || runBusy) return;
    setRunError(null);
    const iterationValue = Number(iterations);
    if (!Number.isInteger(iterationValue) || iterationValue < 1) {
      setRunError("Iterations must be a positive integer.");
      return;
    }
    const smokeStrideValue = Number(smokeStride);
    if (!Number.isInteger(smokeStrideValue) || smokeStrideValue < 1) {
      setRunError("Smoke stride must be a positive integer.");
      return;
    }
    const config: Record<string, unknown> = {
      execution_target: executionTarget,
      iterations: iterationValue,
      stride,
      max_side: runMaxSide,
      smoke_stride: smokeStrideValue,
    };
    if (videoCapture) {
      config.video_fps = videoFps;
      config.video_max_frames = videoMaxFrames;
    }
    if (executionTarget === "local") {
      // The local engine reads max_num_iterations; Kaggle's driver reads iterations.
      config.max_num_iterations = iterationValue;
    }
    if (cudaDevice.trim()) {
      const value = Number(cudaDevice);
      if (!Number.isInteger(value) || value < 0) {
        setRunError("CUDA device must be a non-negative integer.");
        return;
      }
      config.cuda_device = value;
    }
    if (executionTarget === "kaggle") {
      // The page may be stale (quota can drain while it is open): re-check now.
      let fresh: KaggleStatus;
      try {
        fresh = await getKaggleStatus();
      } catch (err) {
        const message = errorMessage(err);
        setKaggleError(message);
        setRunError(`Kaggle run refused: could not refresh Kaggle status (${message}).`);
        return;
      }
      setKaggleStatus(fresh);
      setKaggleError(null);
      const blocked = kaggleDispatchBlockedReason(fresh, null);
      if (blocked) {
        setRunError(`Kaggle run refused: ${blocked}`);
        return;
      }
    }
    setRunBusy(true);
    try {
      const run = await createRun(projectId, {
        dataset_id: runDataset.id,
        method,
        config,
      });
      setCreatedRun(run);
    } catch (err) {
      setRunError(errorMessage(err));
      setCreatedRun(null);
    } finally {
      setRunBusy(false);
    }
  }

  if (!projectId) {
    return (
      <div className="p-6">
        <p className="rounded border border-red-300 dark:border-red-800 bg-red-50 dark:bg-red-950/40 p-3 text-red-700 dark:text-red-300">
          Missing project id in the URL.
        </p>
      </div>
    );
  }

  const summary = summarizeImages(images);
  const remaining = summary.pending + summary.converting;
  const readyCount = summary.ready;
  const kaggleAvailable = kaggleDispatchBlockedReason(kaggleStatus, kaggleError) === null;
  const runEstimate = estimateRun(
    { method, iterations: Number(iterations), max_num_iterations: Number(iterations), stride },
    { imageCount: runDataset?.image_count ?? 0, executionTarget },
  );

  return (
    <div className="mx-auto max-w-4xl p-6">
      <p className="text-sm text-gray-500 dark:text-gray-400">
        <Link to={`/projects/${projectId}`} className="underline">
          Project
        </Link>{" "}
        / upload
      </p>
      <h1 className="mb-4 text-2xl font-bold">Upload images or a video</h1>

      <div
        onDragOver={(event) => {
          event.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={handleDrop}
        className={`rounded border-2 border-dashed p-8 text-center ${
          dragging ? "border-blue-500 bg-blue-50 dark:bg-blue-950/40" : "border-gray-300 dark:border-neutral-700"
        }`}
      >
        <p className="mb-2 text-gray-700 dark:text-gray-300">
          Drag and drop images, a whole folder, or one video here. Images are re-encoded to
          JPEG before upload; a video is sent as-is and split into frames on the worker.
        </p>
        <div className="flex flex-wrap items-center justify-center gap-2">
          <button
            type="button"
            onClick={() => filesInputRef.current?.click()}
            className="rounded border border-gray-300 dark:border-neutral-700 px-3 py-1 text-sm hover:bg-gray-100 dark:hover:bg-neutral-800"
          >
            Choose files
          </button>
          <button
            type="button"
            onClick={() => folderInputRef.current?.click()}
            className="rounded border border-gray-300 dark:border-neutral-700 px-3 py-1 text-sm hover:bg-gray-100 dark:hover:bg-neutral-800"
          >
            Choose folder
          </button>
        </div>
        <input
          ref={filesInputRef}
          type="file"
          multiple
          accept={ACCEPT_ATTR}
          onChange={handleInput}
          className="hidden"
        />
        <input
          ref={folderInputRef}
          type="file"
          multiple
          onChange={handleInput}
          className="hidden"
        />
      </div>

      {notices.length > 0 && (
        <ul className="mt-3 list-disc space-y-1 rounded border border-amber-300 dark:border-amber-800 bg-amber-50 dark:bg-amber-950/40 p-3 pl-8 text-sm text-amber-800 dark:text-amber-200">
          {notices.map((notice, index) => (
            <li key={`${index}-${notice}`}>{notice}</li>
          ))}
        </ul>
      )}

      {datasetsError && (
        <p className="mt-3 rounded border border-amber-300 dark:border-amber-800 bg-amber-50 dark:bg-amber-950/40 p-3 text-sm text-amber-800 dark:text-amber-200">
          Could not list existing datasets: {datasetsError}
        </p>
      )}

      {video && (
        <div className="mt-4 flex items-center gap-3 rounded border border-gray-200 dark:border-neutral-800 px-3 py-2 text-sm">
          <span className="flex h-10 w-10 shrink-0 items-center justify-center rounded border border-gray-200 dark:border-neutral-800 bg-gray-50 dark:bg-neutral-800/60 text-xs text-gray-500 dark:text-gray-400">
            video
          </span>
          <div className="min-w-0 flex-1">
            <p className="truncate">{video.name}</p>
            <p className="text-xs text-gray-500 dark:text-gray-400">
              {formatBytes(video.size)} · duration unknown · sent as-is, frames are extracted on
              the worker
            </p>
          </div>
          <button
            type="button"
            onClick={removeVideo}
            className="shrink-0 text-gray-600 dark:text-gray-400 underline"
          >
            Remove
          </button>
        </div>
      )}

      {images.length > 0 && (
        <div className="mt-4 rounded border border-gray-200 dark:border-neutral-800">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-gray-200 dark:border-neutral-800 px-3 py-2">
            <h2 className="font-semibold">Selected images ({images.length})</h2>
            <div className="flex flex-wrap items-center gap-3 text-sm">
              <label className="flex items-center gap-1 text-gray-700 dark:text-gray-300">
                Max side
                <select
                  value={convertMaxSide}
                  onChange={(event) => handleConvertMaxSide(Number(event.target.value))}
                  className="rounded border border-gray-300 dark:border-neutral-700 px-1 py-0.5"
                >
                  {MAX_SIDE_CHOICES.map((size) => (
                    <option key={size} value={size}>
                      {size}px
                    </option>
                  ))}
                </select>
              </label>
              {(converting || paused || remaining > 0) && (
                <button type="button" onClick={togglePause} className="underline">
                  {paused ? "Resume conversion" : "Pause conversion"}
                </button>
              )}
              <button type="button" onClick={clearImages} className="text-gray-600 dark:text-gray-400 underline">
                Clear
              </button>
            </div>
          </div>

          <div className="border-b border-gray-100 dark:border-neutral-800 px-3 py-2 text-sm">
            <p>
              {summary.ready} converted, {summary.failed} failed
              {remaining > 0 ? `, ${remaining} remaining` : ""}
              {summary.convertedBytes > 0
                ? ` · ${formatBytes(summary.convertedBytes)} of JPEGs`
                : ""}
            </p>
            {summary.failures.length > 0 && (
              <ul className="mt-1 list-disc space-y-0.5 pl-5 text-xs text-red-700 dark:text-red-300">
                {summary.failures.slice(0, 10).map((failure, index) => (
                  <li key={`${index}-${failure.name}-${failure.error}`}>
                    {failure.name}: {failure.error}
                  </li>
                ))}
                {summary.failures.length > 10 && (
                  <li>and {summary.failures.length - 10} more…</li>
                )}
              </ul>
            )}
          </div>

          <ul className="max-h-80 divide-y divide-gray-100 dark:divide-neutral-800 overflow-auto">
            {images.map((image) => (
              <li key={image.id} className="flex items-center gap-3 px-3 py-2 text-sm">
                <img
                  src={image.previewUrl}
                  alt=""
                  onError={(event) => {
                    // HEIC and friends cannot be previewed by most browsers.
                    event.currentTarget.style.display = "none";
                  }}
                  className="h-10 w-10 shrink-0 rounded border border-gray-200 dark:border-neutral-800 object-cover"
                />
                <div className="min-w-0 flex-1">
                  <p className="truncate">{image.file.name}</p>
                  <p className="text-xs text-gray-500 dark:text-gray-400">
                    {formatBytes(image.file.size)} original
                    {image.status === "ready" && image.converted
                      ? ` · ${image.width}×${image.height} JPEG · ${formatBytes(image.converted.size)}`
                      : ""}
                    {image.status === "error" ? ` · ${image.error}` : ""}
                  </p>
                </div>
                <span className={`shrink-0 text-xs ${statusClasses(image)}`}>
                  {statusLabel(image)}
                </span>
                <button
                  type="button"
                  onClick={() => removeImage(image.id)}
                  className="shrink-0 text-gray-600 dark:text-gray-400 underline"
                >
                  Remove
                </button>
              </li>
            ))}
          </ul>
        </div>
      )}

      <div className="mt-4 flex flex-wrap items-center gap-3">
        <button
          type="button"
          onClick={handleUpload}
          disabled={(!video && readyCount === 0) || busy}
          className="rounded bg-gray-900 px-4 py-2 text-sm text-white hover:bg-gray-700 disabled:opacity-50 dark:bg-neutral-100 dark:text-neutral-900 dark:hover:bg-neutral-300"
        >
          {busy
            ? "Uploading files…"
            : video
              ? `Upload video ${video.name}`
              : dataset
                ? `Upload ${readyCount} converted image${readyCount === 1 ? "" : "s"} into dataset ${dataset.id}`
                : `Upload ${readyCount} converted image${readyCount === 1 ? "" : "s"}`}
        </button>
        {busy && (
          <span className="text-sm text-gray-600 dark:text-gray-400">
            Waiting for the server to validate and store the files. No progress percentage is
            shown because the API does not report one.
          </span>
        )}
        {!busy && remaining > 0 && readyCount > 0 && (
          <span className="text-sm text-gray-600 dark:text-gray-400">
            {remaining} image(s) are still being converted and will not be uploaded.
          </span>
        )}
        {!busy && readyCount === 0 && images.length > 0 && remaining === 0 && (
          <span className="text-sm text-red-700 dark:text-red-300">
            No image converted successfully; remove the failed ones or add more.
          </span>
        )}
      </div>

      {dataset && (
        <p className="mt-3 text-sm text-gray-600 dark:text-gray-400">
          Dataset <span className="font-mono">{dataset.id}</span> ·{" "}
          {dataset.source_type === "video"
            ? "video capture"
            : `stored images: ${datasetImageCount}`}
        </p>
      )}

      {error && (
        <div className="mt-4 rounded border border-red-300 dark:border-red-800 bg-red-50 dark:bg-red-950/40 p-3 text-sm text-red-700 dark:text-red-300">
          <p className="font-semibold">Upload failed</p>
          <p>{error}</p>
          {dataset && (
            <p className="mt-1">
              The dataset exists; uploading again will add files to{" "}
              <span className="font-mono">{dataset.id}</span>.
            </p>
          )}
        </div>
      )}

      {uploadResult && (
        <div className="mt-4 rounded border border-green-300 dark:border-green-800 bg-green-50 dark:bg-green-950/40 p-3 text-sm text-green-800 dark:text-green-300">
          <p className="font-semibold">
            Uploaded {uploadResult.uploaded} file(s). Dataset now has{" "}
            {uploadResult.image_count} image(s).
          </p>
          {uploadResult.files.length > 0 && (
            <ul className="mt-2 space-y-1">
              {uploadResult.files.map((file) => (
                <li key={file.filename} className="flex justify-between gap-3">
                  <span className="truncate font-mono">{file.filename}</span>
                  <span className="shrink-0">
                    {formatBytes(file.size_bytes)}
                    {file.width && file.height ? ` · ${file.width}×${file.height}` : ""}
                  </span>
                </li>
              ))}
            </ul>
          )}
        </div>
      )}

      {runDatasets.length > 0 && (
        <section className="mt-8 border-t border-gray-200 dark:border-neutral-800 pt-6">
          <h2 className="mb-1 text-xl font-bold">Configure reconstruction run</h2>
          <p className="mb-4 text-sm text-gray-600 dark:text-gray-400">
            Runs are scene-specific and can take a long time. The run page shows the real
            status, logs and metrics reported by the worker.
          </p>

          {!runDataset && (
            <p className="mb-4 rounded border border-amber-300 dark:border-amber-800 bg-amber-50 dark:bg-amber-950/40 p-3 text-sm text-amber-800 dark:text-amber-200">
              No dataset can start a run:{" "}
              {runDatasets
                .map((item) => `${item.name} (${datasetRunnableReason(item)})`)
                .join("; ")}
              .
            </p>
          )}

          <div className="grid gap-4 sm:grid-cols-2">
            {runDatasets.length > 1 && (
              <label className="text-sm sm:col-span-2">
                <span className="mb-1 block font-medium">Dataset</span>
                <select
                  value={runDataset?.id ?? ""}
                  onChange={(event) => setRunDatasetId(event.target.value)}
                  className="w-full rounded border border-gray-300 dark:border-neutral-700 px-2 py-1.5 sm:w-96"
                >
                  {runDatasets.map((item) => {
                    const reason = datasetRunnableReason(item);
                    return (
                      <option key={item.id} value={item.id} disabled={reason !== null}>
                        {item.name} · {datasetStatusLabel(item)}
                        {reason ? ` · ${reason}` : ""}
                      </option>
                    );
                  })}
                </select>
                <span className="mt-1 block text-xs text-gray-500 dark:text-gray-400">
                  {runDataset
                    ? "The run trains on this dataset's images, or on frames extracted from its video."
                    : "No dataset has stored images or video; upload files first."}
                </span>
              </label>
            )}
            <label className="text-sm">
              <span className="mb-1 block font-medium">Method</span>
              <select
                value={method}
                onChange={(event) => setMethod(event.target.value)}
                className="w-full rounded border border-gray-300 dark:border-neutral-700 px-2 py-1.5"
              >
                {METHODS.map((item) => (
                  <option key={item.value} value={item.value}>
                    {item.label}
                    {item.value === "splatfacto" ? " (recommended for speed)" : ""}
                  </option>
                ))}
              </select>
              <span className="mt-1 block text-xs text-gray-500 dark:text-gray-400">
                {METHODS.find((item) => item.value === method)?.hint}
              </span>
            </label>

            <div className="text-sm">
              <span className="mb-1 block font-medium">Iterations</span>
              <input
                type="number"
                min={1}
                step={1}
                value={iterations}
                onChange={(event) => setIterations(event.target.value)}
                className="w-full rounded border border-gray-300 dark:border-neutral-700 px-2 py-1.5"
              />
              <div className="mt-1 flex flex-wrap gap-1">
                {ITERATION_PRESETS.map((preset) => (
                  <button
                    key={preset.value}
                    type="button"
                    onClick={() => setIterations(String(preset.value))}
                    className={`rounded border px-2 py-0.5 text-xs ${
                      Number(iterations) === preset.value
                        ? "border-gray-900 bg-gray-900 text-white dark:border-neutral-100 dark:bg-neutral-100 dark:text-neutral-900"
                        : "border-gray-300 dark:border-neutral-700 text-gray-700 dark:text-gray-300 hover:bg-gray-100 dark:hover:bg-neutral-800"
                    }`}
                  >
                    {preset.value.toLocaleString()}
                    {preset.hint ? ` · ${preset.hint}` : ""}
                  </button>
                ))}
              </div>
              <span className="mt-1 block text-xs text-gray-500 dark:text-gray-400">
                More iterations refine the scene but take proportionally longer.
              </span>
            </div>

            <label className="text-sm">
              <span className="mb-1 block font-medium">
                Stride
                <span className="ml-2 rounded border border-green-600 dark:border-green-500 bg-green-50 dark:bg-green-950/40 px-1 text-xs font-normal text-green-700 dark:text-green-300">
                  recommended {recommendedStride}
                </span>
              </span>
              <span className="flex items-center gap-3">
                <input
                  type="range"
                  min={1}
                  max={8}
                  step={1}
                  value={stride}
                  onChange={(event) => setStride(Number(event.target.value))}
                  className="w-full"
                />
                <span className="w-6 text-right font-mono">{stride}</span>
              </span>
              <span className="mt-1 block text-xs text-gray-500 dark:text-gray-400">
                {videoCapture
                  ? "Video frames are already dense; raise stride only for very long clips."
                  : "Take every Nth image for COLMAP: a higher stride means fewer images and faster preprocessing."}
              </span>
            </label>

            <label className="text-sm">
              <span className="mb-1 block font-medium">Max side (COLMAP)</span>
              <select
                value={runMaxSide}
                onChange={(event) => setRunMaxSide(Number(event.target.value))}
                className="w-full rounded border border-gray-300 dark:border-neutral-700 px-2 py-1.5"
              >
                {MAX_SIDE_CHOICES.map((size) => (
                  <option key={size} value={size}>
                    {size}px{size === RECOMMENDED_MAX_SIDE ? " (recommended)" : ""}
                  </option>
                ))}
              </select>
              <span className="mt-1 block text-xs text-gray-500 dark:text-gray-400">
                Longest side COLMAP works at; smaller is faster and less accurate.
              </span>
            </label>

            {videoCapture && (
              <>
                <label className="text-sm">
                  <span className="mb-1 block font-medium">
                    Frames per second
                    <span className="ml-2 rounded border border-green-600 dark:border-green-500 bg-green-50 dark:bg-green-950/40 px-1 text-xs font-normal text-green-700 dark:text-green-300">
                      recommended {RECOMMENDED_VIDEO_FPS}
                    </span>
                  </span>
                  <select
                    value={videoFps}
                    onChange={(event) => setVideoFps(Number(event.target.value))}
                    className="w-full rounded border border-gray-300 dark:border-neutral-700 px-2 py-1.5"
                  >
                    {VIDEO_FPS_CHOICES.map((value) => (
                      <option key={value} value={value}>
                        {value} fps
                      </option>
                    ))}
                  </select>
                  <span className="mt-1 block text-xs text-gray-500 dark:text-gray-400">
                    How many frames are sampled per second of video. 15 fps is recommended for
                    handheld video; raise it when the camera moves fast.
                  </span>
                </label>

                <label className="text-sm">
                  <span className="mb-1 block font-medium">
                    Max frames
                    <span className="ml-2 rounded border border-green-600 dark:border-green-500 bg-green-50 dark:bg-green-950/40 px-1 text-xs font-normal text-green-700 dark:text-green-300">
                      recommended {RECOMMENDED_VIDEO_MAX_FRAMES}
                    </span>
                  </span>
                  <select
                    value={videoMaxFrames}
                    onChange={(event) => setVideoMaxFrames(Number(event.target.value))}
                    className="w-full rounded border border-gray-300 dark:border-neutral-700 px-2 py-1.5"
                  >
                    {VIDEO_MAX_FRAME_CHOICES.map((value) => (
                      <option key={value} value={value}>
                        {value} frames
                      </option>
                    ))}
                  </select>
                  <span className="mt-1 block text-xs text-gray-500 dark:text-gray-400">
                    More frames = better overlap but slower COLMAP. 300 is recommended.
                  </span>
                </label>
              </>
            )}

            <label className="text-sm sm:col-span-2">
              <span className="mb-1 block font-medium">Execution</span>
              <select
                value={executionTarget}
                onChange={(event) =>
                  setExecutionTarget(event.target.value === "kaggle" ? "kaggle" : "local")
                }
                className="w-full rounded border border-gray-300 dark:border-neutral-700 px-2 py-1.5 sm:w-72"
              >
                <option value="local">Local worker</option>
                <option value="kaggle" disabled={!kaggleAvailable}>
                  Kaggle GPU
                </option>
              </select>
              <KaggleStatusPanel status={kaggleStatus} error={kaggleError} />
              {executionTarget === "kaggle" && (
                <span className="mt-2 block rounded border border-blue-200 dark:border-blue-800 bg-blue-50 dark:bg-blue-950/40 p-2 text-xs text-blue-800 dark:text-blue-200">
                  Expect minutes of latency: Kaggle session startup plus training. Results are
                  pulled back into this run automatically.
                </span>
              )}
            </label>

            <details className="text-sm sm:col-span-2">
              <summary className="cursor-pointer font-medium text-gray-700 dark:text-gray-300">
                Advanced options
              </summary>
              <div className="mt-3 grid gap-4 sm:grid-cols-2">
                <label className="text-sm">
                  <span className="mb-1 block font-medium">Smoke stride</span>
                  <input
                    type="number"
                    min={1}
                    step={1}
                    value={smokeStride}
                    onChange={(event) => setSmokeStride(event.target.value)}
                    className="w-full rounded border border-gray-300 dark:border-neutral-700 px-2 py-1.5"
                  />
                  <span className="mt-1 block text-xs text-gray-500 dark:text-gray-400">
                    Image stride for the Kaggle smoke-test pass (default {DEFAULT_SMOKE_STRIDE}).
                  </span>
                </label>
                <label className="text-sm">
                  <span className="mb-1 block font-medium">CUDA device (optional)</span>
                  <input
                    type="number"
                    min={0}
                    step={1}
                    value={cudaDevice}
                    onChange={(event) => setCudaDevice(event.target.value)}
                    placeholder="e.g. 0"
                    className="w-full rounded border border-gray-300 dark:border-neutral-700 px-2 py-1.5"
                  />
                  <span className="mt-1 block text-xs text-gray-500 dark:text-gray-400">
                    Only used by GPU methods.
                  </span>
                </label>
              </div>
            </details>
          </div>

          <p
            className="mt-4 text-sm text-gray-600 dark:text-gray-400"
            title={runEstimate?.basis.join("\n")}
          >
            {runEstimate ? describeEstimate(runEstimate) : "Estimate unavailable."}
          </p>

          <button
            type="button"
            onClick={handleCreateRun}
            disabled={runBusy || !runDataset}
            className="mt-4 rounded bg-gray-900 px-4 py-2 text-sm text-white hover:bg-gray-700 disabled:opacity-50 dark:bg-neutral-100 dark:text-neutral-900 dark:hover:bg-neutral-300"
          >
            {runBusy ? "Creating run…" : "Create run"}
          </button>

          {runError && (
            <p className="mt-3 rounded border border-red-300 dark:border-red-800 bg-red-50 dark:bg-red-950/40 p-3 text-sm text-red-700 dark:text-red-300">
              {runError}
            </p>
          )}

          {createdRun && (
            <div className="mt-3 rounded border border-gray-200 dark:border-neutral-800 p-3 text-sm">
              <p>
                Run created: <span className="font-mono">{createdRun.id}</span> · method{" "}
                <span className="font-mono">{createdRun.method}</span> · status{" "}
                <span className="font-mono">{createdRun.status}</span>
              </p>
              <Link to={`/runs/${createdRun.id}`} className="mt-2 inline-block underline">
                Open run detail
              </Link>
            </div>
          )}
        </section>
      )}
    </div>
  );
}
