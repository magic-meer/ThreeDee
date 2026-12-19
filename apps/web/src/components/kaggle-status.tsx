import type { KaggleStatus } from "../lib/api";

/** Compact GPU-time label: "1h", "18h 12m", "45m". */
export function formatGpuDuration(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds) || seconds < 0) {
    return "unknown";
  }
  const total = Math.floor(seconds);
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  if (hours > 0) return minutes > 0 ? `${hours}h ${minutes}m` : `${hours}h`;
  if (minutes > 0) return `${minutes}m`;
  return `${total}s`;
}

/**
 * Why a Kaggle run cannot be dispatched right now, or null when it can.
 * Older servers omit can_dispatch; there a configured Kaggle is assumed usable.
 */
export function kaggleDispatchBlockedReason(
  status: KaggleStatus | null,
  statusError: string | null,
): string | null {
  if (statusError) return `Kaggle status is unreachable (${statusError}).`;
  if (!status) return "Kaggle status is still loading.";
  if (!status.configured) {
    return status.missing.length > 0
      ? `Kaggle is not configured: the backend is missing ${status.missing.join(", ")}.`
      : "Kaggle is not configured on the backend.";
  }
  if (status.verified === false) {
    return status.verification_error
      ? `Kaggle is not verified: ${status.verification_error}`
      : "Kaggle credentials could not be verified.";
  }
  if (status.can_dispatch === false) {
    const remaining = status.gpu_quota?.remaining_seconds;
    const minimum = status.min_gpu_seconds;
    if (
      remaining !== null &&
      remaining !== undefined &&
      minimum !== undefined &&
      remaining < minimum
    ) {
      return `Less than ${formatGpuDuration(minimum)} of Kaggle GPU time left (${formatGpuDuration(remaining)} remaining).`;
    }
    return "Kaggle cannot dispatch a run right now.";
  }
  return null;
}

export default function KaggleStatusPanel({
  status,
  error,
}: {
  status: KaggleStatus | null;
  error: string | null;
}) {
  if (!status && !error) {
    return (
      <span className="mt-1 block text-xs text-gray-500 dark:text-gray-400">Checking Kaggle availability…</span>
    );
  }

  const connected = status !== null && status.configured && status.verified !== false;
  const reason = kaggleDispatchBlockedReason(status, error);
  const remaining = status?.gpu_quota?.remaining_seconds;
  const minimum = status?.min_gpu_seconds;

  return (
    <span className="mt-1 block text-xs">
      <span
        className={`inline-block rounded border px-1.5 py-0.5 font-medium ${
          connected
            ? "border-green-600 dark:border-green-500 bg-green-50 dark:bg-green-950/40 text-green-700 dark:text-green-300"
            : "border-red-600 dark:border-red-500 bg-red-50 dark:bg-red-950/40 text-red-700 dark:text-red-300"
        }`}
      >
        Kaggle: {connected ? "connected" : "not connected"}
      </span>
      {reason && <span className="mt-1 block text-gray-600 dark:text-gray-400">{reason}</span>}
      {status?.gpu_quota !== undefined && (
        <span className="mt-0.5 block text-gray-600 dark:text-gray-400">
          {remaining !== null && remaining !== undefined
            ? `${formatGpuDuration(remaining)} left`
            : "quota unknown"}
          {minimum !== undefined ? ` · ${formatGpuDuration(minimum)} required` : ""}
        </span>
      )}
    </span>
  );
}
