import { useEffect, useRef, useState } from "react";
import type { ChangeEvent, DragEvent } from "react";
import { Link, useParams } from "react-router-dom";
import {
  createDataset,
  createRun,
  errorMessage,
  getKaggleStatus,
  uploadDatasetFiles,
} from "../lib/api";
import type { Dataset, KaggleStatus, Run, UploadResult } from "../lib/api";
import { formatBytes } from "../lib/format";

const ACCEPT_ATTR = "image/png,image/jpeg,image/webp";
const ACCEPTED_EXTENSIONS = [".png", ".jpg", ".jpeg", ".webp"];
// Client-side guards mirror the backend defaults; the API enforces the real limits.
const MAX_FILES = 500;
const MAX_FILE_BYTES = 2048 * 1024 * 1024;

const METHODS = [
  { value: "nerfacto", label: "Nerfacto" },
  { value: "splatfacto", label: "Splatfacto" },
  { value: "tiny_nerf", label: "Tiny NeRF" },
] as const;

interface PickedFile {
  file: File;
  key: string;
}

function extensionOf(name: string): string {
  const index = name.lastIndexOf(".");
  return index === -1 ? "" : name.slice(index).toLowerCase();
}

export default function UploadPage() {
  const { projectId } = useParams();
  const inputRef = useRef<HTMLInputElement | null>(null);

  const [files, setFiles] = useState<PickedFile[]>([]);
  const [dragging, setDragging] = useState(false);
  const [notices, setNotices] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [dataset, setDataset] = useState<Dataset | null>(null);
  const [datasetImageCount, setDatasetImageCount] = useState(0);
  const [uploadResult, setUploadResult] = useState<UploadResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [method, setMethod] = useState<string>("nerfacto");
  const [maxIterations, setMaxIterations] = useState("");
  const [cudaDevice, setCudaDevice] = useState("");
  const [executionTarget, setExecutionTarget] = useState<"local" | "kaggle">("local");
  const [kaggleStatus, setKaggleStatus] = useState<KaggleStatus | null>(null);
  const [kaggleError, setKaggleError] = useState<string | null>(null);
  const [runBusy, setRunBusy] = useState(false);
  const [runError, setRunError] = useState<string | null>(null);
  const [createdRun, setCreatedRun] = useState<Run | null>(null);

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

  function addFiles(incoming: File[]) {
    const problems: string[] = [];
    const next = [...files];
    for (const file of incoming) {
      const extension = extensionOf(file.name);
      if (!ACCEPTED_EXTENSIONS.includes(extension)) {
        problems.push(`${file.name}: unsupported type (${extension || "no extension"})`);
        continue;
      }
      if (file.size > MAX_FILE_BYTES) {
        problems.push(
          `${file.name}: ${formatBytes(file.size)} exceeds the client limit of ${formatBytes(MAX_FILE_BYTES)}`,
        );
        continue;
      }
      const key = `${file.name}:${file.size}:${file.lastModified}`;
      if (next.some((item) => item.key === key)) {
        problems.push(`${file.name}: already selected`);
        continue;
      }
      if (next.length >= MAX_FILES) {
        problems.push(`${file.name}: skipped, the ${MAX_FILES} file limit was reached`);
        continue;
      }
      next.push({ file, key });
    }
    setFiles(next);
    setNotices(problems);
  }

  function handleInput(event: ChangeEvent<HTMLInputElement>) {
    if (event.target.files) addFiles(Array.from(event.target.files));
    event.target.value = "";
  }

  function handleDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setDragging(false);
    addFiles(Array.from(event.dataTransfer.files));
  }

  function removeFile(key: string) {
    setFiles((current) => current.filter((item) => item.key !== key));
  }

  async function handleUpload() {
    if (!projectId || files.length === 0 || busy) return;
    setBusy(true);
    setError(null);
    try {
      let target = dataset;
      if (!target) {
        target = await createDataset(projectId, {
          name: `Upload ${new Date().toLocaleString()}`,
          source_type: "images",
        });
        setDataset(target);
        setDatasetImageCount(target.image_count);
      }
      const result = await uploadDatasetFiles(
        target.id,
        files.map((item) => item.file),
      );
      setUploadResult(result);
      setDatasetImageCount(result.image_count);
      setFiles([]);
      setNotices([]);
    } catch (err) {
      setError(errorMessage(err));
      setUploadResult(null);
    } finally {
      setBusy(false);
    }
  }

  async function handleCreateRun() {
    if (!projectId || !dataset || runBusy) return;
    setRunError(null);
    if (executionTarget === "kaggle" && !kaggleStatus?.configured) {
      setRunError("Kaggle GPU execution is not configured on the backend.");
      return;
    }
    const config: Record<string, unknown> = { execution_target: executionTarget };
    if (maxIterations.trim()) {
      const value = Number(maxIterations);
      if (!Number.isInteger(value) || value < 1) {
        setRunError("Max iterations must be a positive integer.");
        return;
      }
      config[method === "tiny_nerf" ? "num_iters" : "max_num_iterations"] = value;
    }
    if (cudaDevice.trim()) {
      const value = Number(cudaDevice);
      if (!Number.isInteger(value) || value < 0) {
        setRunError("CUDA device must be a non-negative integer.");
        return;
      }
      config.cuda_device = value;
    }
    setRunBusy(true);
    try {
      const run = await createRun(projectId, {
        dataset_id: dataset.id,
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
        <p className="rounded border border-red-300 bg-red-50 p-3 text-red-700">
          Missing project id in the URL.
        </p>
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-4xl p-6">
      <p className="text-sm text-gray-500">
        <Link to={`/projects/${projectId}`} className="underline">
          Project
        </Link>{" "}
        / upload
      </p>
      <h1 className="mb-4 text-2xl font-bold">Upload images</h1>

      <div
        onDragOver={(event) => {
          event.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={handleDrop}
        className={`rounded border-2 border-dashed p-8 text-center ${
          dragging ? "border-blue-500 bg-blue-50" : "border-gray-300"
        }`}
      >
        <p className="mb-2 text-gray-700">Drag and drop PNG, JPEG or WebP images here.</p>
        <button
          type="button"
          onClick={() => inputRef.current?.click()}
          className="rounded border border-gray-300 px-3 py-1 text-sm hover:bg-gray-100"
        >
          Choose files
        </button>
        <input
          ref={inputRef}
          type="file"
          multiple
          accept={ACCEPT_ATTR}
          onChange={handleInput}
          className="hidden"
        />
      </div>

      {notices.length > 0 && (
        <ul className="mt-3 list-disc space-y-1 rounded border border-amber-300 bg-amber-50 p-3 pl-8 text-sm text-amber-800">
          {notices.map((notice) => (
            <li key={notice}>{notice}</li>
          ))}
        </ul>
      )}

      {files.length > 0 && (
        <div className="mt-4 rounded border border-gray-200">
          <div className="flex items-center justify-between border-b border-gray-200 px-3 py-2">
            <h2 className="font-semibold">Selected files ({files.length})</h2>
            <button
              type="button"
              onClick={() => setFiles([])}
              className="text-sm text-gray-600 underline"
            >
              Clear
            </button>
          </div>
          <ul className="divide-y divide-gray-100">
            {files.map((item) => (
              <li
                key={item.key}
                className="flex items-center justify-between gap-3 px-3 py-1.5 text-sm"
              >
                <span className="truncate">{item.file.name}</span>
                <span className="flex shrink-0 items-center gap-3 text-gray-500">
                  {formatBytes(item.file.size)}
                  <button
                    type="button"
                    onClick={() => removeFile(item.key)}
                    className="underline"
                  >
                    Remove
                  </button>
                </span>
              </li>
            ))}
          </ul>
        </div>
      )}

      <div className="mt-4 flex flex-wrap items-center gap-3">
        <button
          type="button"
          onClick={handleUpload}
          disabled={files.length === 0 || busy}
          className="rounded bg-gray-900 px-4 py-2 text-sm text-white hover:bg-gray-700 disabled:opacity-50"
        >
          {busy ? "Uploading files…" : dataset ? `Upload into dataset ${dataset.id}` : "Upload files"}
        </button>
        {busy && (
          <span className="text-sm text-gray-600">
            Waiting for the server to validate and store the files. No progress percentage is
            shown because the API does not report one.
          </span>
        )}
      </div>

      {dataset && (
        <p className="mt-3 text-sm text-gray-600">
          Dataset <span className="font-mono">{dataset.id}</span> · stored images:{" "}
          {datasetImageCount}
        </p>
      )}

      {error && (
        <div className="mt-4 rounded border border-red-300 bg-red-50 p-3 text-sm text-red-700">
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
        <div className="mt-4 rounded border border-green-300 bg-green-50 p-3 text-sm text-green-800">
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

      {dataset && datasetImageCount > 0 && (
        <section className="mt-8 border-t border-gray-200 pt-6">
          <h2 className="mb-1 text-xl font-bold">Configure reconstruction run</h2>
          <p className="mb-4 text-sm text-gray-600">
            Runs are scene-specific and can take a long time. The run page shows the real
            status, logs and metrics reported by the worker.
          </p>

          <div className="grid gap-4 sm:grid-cols-3">
            <label className="text-sm">
              <span className="mb-1 block font-medium">Method</span>
              <select
                value={method}
                onChange={(event) => setMethod(event.target.value)}
                className="w-full rounded border border-gray-300 px-2 py-1.5"
              >
                {METHODS.map((item) => (
                  <option key={item.value} value={item.value}>
                    {item.label}
                  </option>
                ))}
              </select>
            </label>
            <label className="text-sm">
              <span className="mb-1 block font-medium">Max iterations (optional)</span>
              <input
                type="number"
                min={1}
                step={1}
                value={maxIterations}
                onChange={(event) => setMaxIterations(event.target.value)}
                placeholder="engine default"
                className="w-full rounded border border-gray-300 px-2 py-1.5"
              />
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
                className="w-full rounded border border-gray-300 px-2 py-1.5"
              />
              <span className="text-xs text-gray-500">Only used by GPU methods.</span>
            </label>
            <label className="text-sm sm:col-span-3">
              <span className="mb-1 block font-medium">Execution</span>
              <select
                value={executionTarget}
                onChange={(event) =>
                  setExecutionTarget(event.target.value === "kaggle" ? "kaggle" : "local")
                }
                className="w-full rounded border border-gray-300 px-2 py-1.5 sm:w-72"
              >
                <option value="local">Local worker</option>
                <option value="kaggle" disabled={!kaggleStatus?.configured}>
                  Kaggle GPU
                </option>
              </select>
              {!kaggleStatus && !kaggleError && (
                <span className="mt-1 block text-xs text-gray-500">
                  Checking Kaggle availability…
                </span>
              )}
              {kaggleError && (
                <span className="mt-1 block text-xs text-amber-700">
                  Kaggle status unavailable ({kaggleError}); only the local worker can run this.
                </span>
              )}
              {kaggleStatus && !kaggleStatus.configured && (
                <span className="mt-1 block text-xs text-gray-500">
                  Kaggle GPU is disabled until the backend environment has{" "}
                  <span className="font-mono">{kaggleStatus.missing.join(", ")}</span>.
                </span>
              )}
              {kaggleStatus?.configured && (
                <span className="mt-1 block text-xs text-gray-500">
                  Kernels run under the slug prefix{" "}
                  <span className="font-mono">{kaggleStatus.kernel_slug_prefix}</span>.
                </span>
              )}
              {executionTarget === "kaggle" && (
                <span className="mt-2 block rounded border border-blue-200 bg-blue-50 p-2 text-xs text-blue-800">
                  Expect minutes of latency: Kaggle session startup plus training. Results are
                  pulled back into this run automatically.
                </span>
              )}
            </label>
          </div>

          <button
            type="button"
            onClick={handleCreateRun}
            disabled={runBusy}
            className="mt-4 rounded bg-gray-900 px-4 py-2 text-sm text-white hover:bg-gray-700 disabled:opacity-50"
          >
            {runBusy ? "Creating run…" : "Create run"}
          </button>

          {runError && (
            <p className="mt-3 rounded border border-red-300 bg-red-50 p-3 text-sm text-red-700">
              {runError}
            </p>
          )}

          {createdRun && (
            <div className="mt-3 rounded border border-gray-200 p-3 text-sm">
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
