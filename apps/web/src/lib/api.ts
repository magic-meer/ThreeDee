const API_PREFIX = "/api/v1";

export class ApiError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

export function isNotFound(error: unknown): boolean {
  return error instanceof ApiError && error.status === 404;
}

export function errorMessage(error: unknown): string {
  if (error instanceof Error) return error.message;
  return String(error);
}

async function readDetail(response: Response): Promise<string> {
  try {
    const body: unknown = await response.json();
    if (body && typeof body === "object" && "detail" in body) {
      const detail = (body as { detail: unknown }).detail;
      if (typeof detail === "string") return detail;
      if (Array.isArray(detail)) {
        return detail
          .map((item) => {
            if (item && typeof item === "object" && "msg" in item) {
              return String((item as { msg: unknown }).msg);
            }
            return JSON.stringify(item);
          })
          .join("; ");
      }
      if (detail !== null && detail !== undefined) return JSON.stringify(detail);
    }
  } catch {
    // Non-JSON error body; fall through to the status text.
  }
  return response.statusText || `HTTP ${response.status}`;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_PREFIX}${path}`, init);
  } catch (error) {
    throw new ApiError(0, `Cannot reach the API at ${API_PREFIX}: ${errorMessage(error)}`);
  }
  if (!response.ok) {
    throw new ApiError(response.status, await readDetail(response));
  }
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

function jsonRequest(method: string, body: unknown): RequestInit {
  return {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
}

export interface Project {
  id: string;
  name: string;
  description: string | null;
  created_at: string | null;
  updated_at: string | null;
}

export interface Dataset {
  id: string;
  project_id: string;
  name: string;
  source_type: string;
  storage_path: string | null;
  manifest_path: string | null;
  status: string;
  // Server-derived disk state; older servers omit these.
  storage_present?: boolean;
  stored_file_count?: number;
  effective_status?: string;
  image_count: number;
  width: number | null;
  height: number | null;
  created_at: string | null;
}

/** The honest dataset state, preferring the server's disk-derived status. */
export function datasetEffectiveStatus(dataset: Dataset): string {
  return dataset.effective_status ?? dataset.status;
}

/** Chip label: an external-import dataset reads as "imported". */
export function datasetStatusLabel(dataset: Dataset): string {
  const status = datasetEffectiveStatus(dataset);
  return status === "external_import" ? "imported" : status;
}

/** Why a dataset cannot start a run, or null when it can. */
export function datasetRunnableReason(dataset: Dataset): string | null {
  if (dataset.effective_status !== undefined) {
    switch (dataset.effective_status) {
      case "ready":
        return null;
      case "external_import":
        return "imported runs only; no stored images or video";
      case "missing":
        return "stored files are gone from disk";
      case "empty":
        return "the storage folder has no images or video";
      default:
        return `dataset status is ${dataset.effective_status}`;
    }
  }
  return dataset.image_count > 0 || dataset.source_type === "video"
    ? null
    : "no stored images or video";
}

export function isDatasetRunnable(dataset: Dataset): boolean {
  return datasetRunnableReason(dataset) === null;
}

export interface UploadedFile {
  filename: string;
  size_bytes: number;
  width?: number | null;
  height?: number | null;
}

export interface UploadResult {
  dataset_id: string;
  uploaded: number;
  image_count: number;
  files: UploadedFile[];
}

export interface Run {
  id: string;
  project_id: string;
  dataset_id: string;
  method: string;
  status: string;
  config: Record<string, unknown>;
  progress: Record<string, unknown>;
  error: unknown;
  worker_id: string | null;
  heartbeat_at: string | null;
  created_at: string | null;
  started_at: string | null;
  finished_at: string | null;
}

export interface Artifact {
  id?: string;
  kind?: string;
  relative_path?: string;
  mime_type?: string | null;
  size_bytes?: number | null;
  source?: string;
  created_at?: string | null;
  /** The file is on disk in the run's output directory. Older servers omit it. */
  cached?: boolean;
  /** The file is missing locally but the run has a Kaggle kernel to fetch it from. */
  fetchable?: boolean;
}

export interface FetchArtifactResult {
  status: string;
  relative_path: string;
  size_bytes: number;
}

export interface RunLogs {
  run_id: string;
  logs: unknown[];
}

export interface MissingArtifact {
  relative_path: string;
  reason: string;
}

export interface RunArtifacts {
  run_id: string;
  artifacts: Artifact[];
  missing?: MissingArtifact[];
  warnings?: string[];
}

export interface RunMetrics {
  run_id: string;
  measured?: boolean;
  metrics: unknown;
  warnings?: string[];
}

export interface Comparison {
  id: string;
  title: string;
  project_id: string;
  run_ids: string[];
  created_at: string | null;
}

export interface KaggleGpuQuota {
  used_seconds: number | null;
  allowed_seconds: number | null;
  remaining_seconds: number | null;
}

export interface KaggleStatus {
  enabled: boolean;
  configured: boolean;
  missing: string[];
  kernel_slug_prefix: string;
  // Optional: older servers only return the fields above.
  verified?: boolean;
  verification_error?: string | null;
  gpu_quota?: KaggleGpuQuota | null;
  can_dispatch?: boolean;
  min_gpu_seconds?: number;
}

export function listProjects(): Promise<Project[]> {
  return request<{ projects: Project[] }>("/projects").then((body) => body.projects);
}

export function getProject(projectId: string): Promise<Project> {
  return request<Project>(`/projects/${projectId}`);
}

export function createProject(input: {
  name: string;
  description?: string;
}): Promise<Project> {
  return request<Project>("/projects", jsonRequest("POST", input));
}

export function createDataset(
  projectId: string,
  input: { name?: string; source_type?: string },
): Promise<Dataset> {
  return request<Dataset>(
    `/projects/${projectId}/datasets`,
    jsonRequest("POST", input),
  );
}

export function listDatasets(projectId: string): Promise<Dataset[]> {
  return request<{ datasets: Dataset[] }>(`/projects/${projectId}/datasets`).then(
    (body) => body.datasets,
  );
}

function artifactPath(runId: string, relativePath: string): string {
  const encoded = relativePath.split("/").map(encodeURIComponent).join("/");
  return `/runs/${encodeURIComponent(runId)}/artifacts/${encoded}`;
}

export function artifactDownloadUrl(runId: string, relativePath: string): string {
  return `${API_PREFIX}${artifactPath(runId, relativePath)}`;
}

/** Ask the backend to pull one remote artifact from the run's Kaggle kernel output. */
export function fetchArtifact(
  runId: string,
  relativePath: string,
): Promise<FetchArtifactResult> {
  return request<FetchArtifactResult>(`${artifactPath(runId, relativePath)}/fetch`, {
    method: "POST",
  });
}

export function uploadDatasetFiles(datasetId: string, files: File[]): Promise<UploadResult> {
  const form = new FormData();
  for (const file of files) form.append("files", file);
  return request<UploadResult>(`/datasets/${datasetId}/files`, {
    method: "POST",
    body: form,
  });
}

export function listRuns(projectId?: string): Promise<Run[]> {
  const query = projectId ? `?project_id=${encodeURIComponent(projectId)}` : "";
  return request<{ runs: Run[] }>(`/runs${query}`).then((body) => body.runs);
}

export function getRun(runId: string): Promise<Run> {
  return request<Run>(`/runs/${runId}`);
}

export function createRun(
  projectId: string,
  input: { dataset_id: string; method: string; config: Record<string, unknown> },
): Promise<Run> {
  return request<Run>(`/projects/${projectId}/runs`, jsonRequest("POST", input));
}

export function importRun(
  projectId: string,
  input: { source_dir: string; method?: string; title?: string },
): Promise<Run> {
  return request<Run>(`/projects/${projectId}/runs/import`, jsonRequest("POST", input));
}

export function cancelRun(runId: string): Promise<{ run_id: string; status: string }> {
  return request<{ run_id: string; status: string }>(`/runs/${runId}/cancel`, {
    method: "POST",
  });
}

export function retryRun(runId: string): Promise<Run> {
  return request<Run>(`/runs/${runId}/retry`, { method: "POST" });
}

export interface ReconcileMetric {
  name: string;
  value: number | null;
  unit: string | null;
  split: string | null;
}

export interface ReconcileRunResult {
  kernel_status: string | null;
  run_status: string;
  message: string;
  metrics?: ReconcileMetric[];
  artifacts_imported?: number;
  warnings?: string[];
}

/** Reconcile a run with its Kaggle kernel: check status and import completed output. */
export function reconcileRun(runId: string): Promise<ReconcileRunResult> {
  return request<ReconcileRunResult>(`/runs/${encodeURIComponent(runId)}/reconcile`, {
    method: "POST",
  });
}

export function getRunLogs(runId: string): Promise<RunLogs> {
  return request<RunLogs>(`/runs/${runId}/logs`);
}

export function getRunArtifacts(runId: string): Promise<RunArtifacts> {
  return request<RunArtifacts>(`/runs/${runId}/artifacts`);
}

export function getRunMetrics(runId: string): Promise<RunMetrics> {
  return request<RunMetrics>(`/runs/${runId}/metrics`);
}

/**
 * Download an artifact's bytes from the run's result manifest.
 *
 * The backend serves only artifacts listed in the run's manifest
 * (`GET /runs/{run_id}/artifacts/{path}`), so a 404 means the path is not in the
 * manifest (or the file is missing on disk), not that the endpoint is absent.
 */
export async function downloadArtifact(runId: string, relativePath: string): Promise<ArrayBuffer> {
  let response: Response;
  try {
    response = await fetch(artifactDownloadUrl(runId, relativePath));
  } catch (error) {
    throw new ApiError(0, `Cannot reach the API at ${API_PREFIX}: ${errorMessage(error)}`);
  }
  if (response.ok) return response.arrayBuffer();
  const detail = await readDetail(response);
  if (response.status === 404) {
    throw new ApiError(
      404,
      `Artifact "${relativePath}" is not in this run's result manifest (${detail}).`,
    );
  }
  throw new ApiError(response.status, detail);
}

export interface ArtifactDownloadProgress {
  receivedBytes: number;
  /** Null when the response carried no (valid) Content-Length. */
  totalBytes: number | null;
}

/**
 * Stream an artifact's bytes, reporting progress as chunks arrive.
 *
 * `totalBytes` stays null when the server sends no Content-Length, so callers
 * must render an indeterminate state rather than invent a percentage.
 */
export async function downloadArtifactWithProgress(
  runId: string,
  relativePath: string,
  options: {
    signal?: AbortSignal;
    onProgress?: (progress: ArtifactDownloadProgress) => void;
  } = {},
): Promise<Blob> {
  const { signal, onProgress } = options;
  let response: Response;
  try {
    response = await fetch(artifactDownloadUrl(runId, relativePath), { signal });
  } catch (error) {
    if (signal?.aborted) throw new ApiError(0, "Download cancelled.");
    throw new ApiError(0, `Cannot reach the API at ${API_PREFIX}: ${errorMessage(error)}`);
  }
  if (!response.ok) {
    const detail = await readDetail(response);
    if (response.status === 404) {
      throw new ApiError(
        404,
        `Artifact "${relativePath}" is not in this run's result manifest (${detail}).`,
      );
    }
    throw new ApiError(response.status, detail);
  }

  const lengthHeader = response.headers.get("Content-Length");
  const declaredLength = lengthHeader === null ? NaN : Number(lengthHeader);
  const totalBytes =
    Number.isFinite(declaredLength) && declaredLength >= 0 ? declaredLength : null;
  const type = response.headers.get("Content-Type") ?? "";

  if (!response.body) {
    // No streaming support in this environment: one shot, still cancellable.
    const buffer = await response.arrayBuffer();
    onProgress?.({ receivedBytes: buffer.byteLength, totalBytes: totalBytes ?? buffer.byteLength });
    return new Blob([buffer], { type });
  }

  const reader = response.body.getReader();
  const chunks: BlobPart[] = [];
  let receivedBytes = 0;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      receivedBytes += value.byteLength;
      onProgress?.({ receivedBytes, totalBytes });
    }
  } catch (error) {
    await reader.cancel().catch(() => undefined);
    if (signal?.aborted) throw new ApiError(0, "Download cancelled.");
    throw new ApiError(0, `The download stream failed: ${errorMessage(error)}`);
  }
  return new Blob(chunks, { type });
}

export function createComparison(input: {
  project_id: string;
  title?: string;
  run_ids: string[];
}): Promise<Comparison> {
  return request<Comparison>("/comparisons", jsonRequest("POST", input));
}

export function getComparison(comparisonId: string): Promise<Comparison> {
  return request<Comparison>(`/comparisons/${encodeURIComponent(comparisonId)}`);
}

export function getKaggleStatus(): Promise<KaggleStatus> {
  return request<KaggleStatus>("/system/kaggle");
}
