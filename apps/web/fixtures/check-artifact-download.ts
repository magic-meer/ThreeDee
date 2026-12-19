/**
 * Streaming download check for src/lib/api.ts, run against a stubbed fetch.
 *
 *   bun fixtures/check-artifact-download.ts
 */
import { ApiError, downloadArtifactWithProgress } from "../src/lib/api";

const realFetch = globalThis.fetch;

let checks = 0;
function check(condition: boolean, message: string): void {
  checks += 1;
  if (!condition) throw new Error(`FAILED: ${message}`);
}

function stubFetch(handler: (url: string, init?: RequestInit) => Promise<Response>): void {
  globalThis.fetch = ((input: RequestInfo | URL, init?: RequestInit) =>
    handler(String(input), init)) as typeof fetch;
}

const CHUNKS = [new Uint8Array([1, 2, 3]), new Uint8Array([4, 5]), new Uint8Array([6])];

function streamedResponse(chunks: Uint8Array[], headers: Record<string, string> = {}): Response {
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(chunk);
      controller.close();
    },
  });
  return new Response(body, { status: 200, headers });
}

// --- 1. Content-Length present: every event reports the real total ----------
stubFetch(async () =>
  streamedResponse(CHUNKS, { "Content-Length": "6", "Content-Type": "application/octet-stream" }),
);
const events: Array<{ receivedBytes: number; totalBytes: number | null }> = [];
const blob = await downloadArtifactWithProgress("run-1", "exports/scene.ply", {
  onProgress: (progress) => events.push(progress),
});
check(events.length === CHUNKS.length, `progress fired ${events.length} times (expected 3)`);
check(
  events.map((event) => event.receivedBytes).join(",") === "3,5,6",
  "received bytes accumulate per chunk",
);
check(
  events.every((event) => event.totalBytes === 6),
  "every event carries the Content-Length total",
);
check(blob.size === 6, `blob size is ${blob.size}`);
check(
  new Uint8Array(await blob.arrayBuffer()).join(",") === "1,2,3,4,5,6",
  "blob contains the streamed bytes in order",
);

// --- 2. No Content-Length: total stays null, never invented -----------------
stubFetch(async () => streamedResponse(CHUNKS));
const unknownEvents: Array<{ receivedBytes: number; totalBytes: number | null }> = [];
const unknownBlob = await downloadArtifactWithProgress("run-1", "exports/scene.ply", {
  onProgress: (progress) => unknownEvents.push(progress),
});
check(
  unknownEvents.every((event) => event.totalBytes === null),
  "without Content-Length the total is null on every event",
);
check(unknownBlob.size === 6, "without Content-Length the bytes still arrive");

// --- 3. API error details surface inline ------------------------------------
stubFetch(
  async () =>
    new Response(JSON.stringify({ detail: "not in the manifest" }), {
      status: 404,
      headers: { "Content-Type": "application/json" },
    }),
);
let notFound: unknown = null;
try {
  await downloadArtifactWithProgress("run-1", "exports/missing.ply");
} catch (error) {
  notFound = error;
}
check(notFound instanceof ApiError, "404 rejects with an ApiError");
check((notFound as ApiError).status === 404, "404 keeps its status");
check(
  (notFound as Error).message.includes("result manifest") &&
    (notFound as Error).message.includes("not in the manifest"),
  `404 message names the manifest: ${(notFound as Error).message}`,
);

// --- 4. Abort mid-stream rejects as cancelled -------------------------------
const abortController = new AbortController();
stubFetch(async (_url, init) => {
  const signal = init?.signal;
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(new Uint8Array([1, 2]));
      signal?.addEventListener("abort", () =>
        controller.error(new DOMException("The operation was aborted.", "AbortError")),
      );
    },
  });
  return new Response(body, { status: 200 });
});
let aborted: unknown = null;
try {
  await downloadArtifactWithProgress("run-1", "exports/scene.ply", {
    signal: abortController.signal,
    onProgress: () => abortController.abort(),
  });
} catch (error) {
  aborted = error;
}
check(aborted instanceof ApiError, "abort rejects with an ApiError");
check(
  (aborted as Error).message.includes("cancelled"),
  `abort message says cancelled: ${(aborted as Error).message}`,
);

globalThis.fetch = realFetch;
console.log(`${checks} checks passed.`);
