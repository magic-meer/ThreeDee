export function statusClasses(status: string): string {
  switch (status.toUpperCase()) {
    case "COMPLETED":
      return "border-green-600 dark:border-green-500 bg-green-50 dark:bg-green-950/40 text-green-700 dark:text-green-300";
    case "FAILED":
      return "border-red-600 dark:border-red-500 bg-red-50 dark:bg-red-950/40 text-red-700 dark:text-red-300";
    case "CANCELLED":
      return "border-gray-500 dark:border-gray-400 bg-gray-100 dark:bg-neutral-800 text-gray-700 dark:text-gray-300";
    case "PENDING_GPU_VALIDATION":
    case "CANCELLING":
      return "border-amber-600 dark:border-amber-500 bg-amber-50 dark:bg-amber-950/40 text-amber-800 dark:text-amber-200";
    default:
      return "border-blue-600 dark:border-blue-500 bg-blue-50 dark:bg-blue-950/40 text-blue-700 dark:text-blue-300";
  }
}

export default function StatusBadge({ status }: { status: string }) {
  return (
    <span
      className={`inline-block rounded border px-2 py-0.5 text-xs font-semibold uppercase tracking-wide ${statusClasses(status)}`}
    >
      {status}
    </span>
  );
}
