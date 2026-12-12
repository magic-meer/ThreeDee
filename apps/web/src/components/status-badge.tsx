export function statusClasses(status: string): string {
  switch (status.toUpperCase()) {
    case "COMPLETED":
      return "border-green-600 bg-green-50 text-green-700";
    case "FAILED":
      return "border-red-600 bg-red-50 text-red-700";
    case "CANCELLED":
      return "border-gray-500 bg-gray-100 text-gray-700";
    case "PENDING_GPU_VALIDATION":
    case "CANCELLING":
      return "border-amber-600 bg-amber-50 text-amber-800";
    default:
      return "border-blue-600 bg-blue-50 text-blue-700";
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
