import { useEffect, useState } from "react";
import type { ReactNode } from "react";
import { Link, Outlet, useLocation } from "react-router-dom";
import NavDrawer from "./nav-drawer";
import {
  errorMessage,
  getKaggleStatus,
  getProject,
  getRun,
  listDatasets,
  listProjects,
  listRuns,
} from "../../lib/api";
import type { Dataset, KaggleStatus, Project, Run } from "../../lib/api";
import { formatDate, shortId } from "../../lib/format";
import { displayStatus } from "../../pages/run-detail";
import { formatGpuDuration, kaggleDispatchBlockedReason } from "../kaggle-status";
import {
  applyTheme,
  nextTheme,
  readStoredTheme,
  storeTheme,
  watchSystemTheme,
} from "../../lib/theme";
import type { ThemeMode } from "../../lib/theme";

const DRAWER_KEY = "threedee:drawer";
const SIDE_PANEL_KEY = "threedee:side-panel";

// The shell's context (drawer + side panel) follows a live run at the same
// cadence as the run page, so a terminal transition is never missed.
const CONTEXT_POLL_MS = 5000;
const TERMINAL_RUN_STATUSES = new Set([
  "COMPLETED",
  "FAILED",
  "CANCELLED",
  "PENDING_GPU_VALIDATION",
]);

function isActiveRun(run: Run): boolean {
  return !TERMINAL_RUN_STATUSES.has(run.status.toUpperCase());
}

const THEME_LABELS: Record<ThemeMode, string> = {
  system: "system theme",
  light: "light theme",
  dark: "dark theme",
};

function ThemeIcon({ mode }: { mode: ThemeMode }) {
  return (
    <svg
      aria-hidden
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.6"
      strokeLinecap="round"
      strokeLinejoin="round"
      className="h-3.5 w-3.5"
    >
      {mode === "system" ? (
        <>
          <rect x="3" y="4" width="18" height="12" rx="1.5" />
          <path d="M8 20h8M12 16v4" />
        </>
      ) : mode === "light" ? (
        <>
          <circle cx="12" cy="12" r="4" />
          <path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" />
        </>
      ) : (
        <path d="M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5Z" />
      )}
    </svg>
  );
}

function readStoredFlag(key: string, fallback: boolean): boolean {
  try {
    const value = window.localStorage.getItem(key);
    return value === null ? fallback : value === "1";
  } catch {
    return fallback;
  }
}

function storeFlag(key: string, value: boolean) {
  try {
    window.localStorage.setItem(key, value ? "1" : "0");
  } catch {
    // Storage can be unavailable (private mode); the choice still applies this session.
  }
}

function MetaRow({ label, value, mono = true }: { label: string; value: ReactNode; mono?: boolean }) {
  return (
    <div className="flex items-baseline justify-between gap-2">
      <dt className="shrink-0 text-[11px] text-neutral-500 dark:text-neutral-400">{label}</dt>
      <dd className={`min-w-0 truncate text-right text-[11px] ${mono ? "font-mono" : ""}`}>
        {value}
      </dd>
    </div>
  );
}

function ContextPanel({
  project,
  datasets,
  run,
  contextError,
}: {
  project: Project | null;
  datasets: Dataset[];
  run: Run | null;
  contextError: string | null;
}) {
  return (
    <>
      <section className="p-3">
        <h2 className="panel-title">{run ? "Run" : project ? "Project" : "Context"}</h2>
        {run ? (
          <dl className="mt-2 space-y-1">
            <MetaRow label="id" value={<span title={run.id}>{shortId(run.id)}</span>} />
            <MetaRow label="method" value={run.method} />
            <MetaRow
              label="status"
              value={<span title={`API status: ${run.status}`}>{displayStatus(run)}</span>}
            />
            <MetaRow label="dataset" value={<span title={run.dataset_id}>{shortId(run.dataset_id)}</span>} />
            <MetaRow label="project" value={<Link to={`/projects/${run.project_id}`} className="underline">{shortId(run.project_id)}</Link>} />
            <MetaRow label="created" value={formatDate(run.created_at)} />
            <MetaRow label="started" value={formatDate(run.started_at)} />
            <MetaRow label="finished" value={formatDate(run.finished_at)} />
            {run.worker_id && <MetaRow label="worker" value={run.worker_id} />}
          </dl>
        ) : project ? (
          <div className="mt-1.5">
            <p className="truncate text-xs font-medium">{project.name}</p>
            <p className="mt-0.5 truncate font-mono text-[10px] text-neutral-500 dark:text-neutral-400" title={project.id}>
              {project.id}
            </p>
            {project.description && (
              <p className="mt-1.5 text-[11px] leading-snug text-neutral-600 dark:text-neutral-400">{project.description}</p>
            )}
            <p className="mt-1.5 font-mono text-[10px] text-neutral-400 dark:text-neutral-500">
              created {formatDate(project.created_at)}
            </p>
          </div>
        ) : (
          <p className="mt-2 text-[11px] leading-snug text-neutral-500 dark:text-neutral-400">
            Open a project or run to see its metadata here.
          </p>
        )}
        {contextError && (
          <p
            className="mt-2 flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-wider text-amber-600 dark:text-amber-400"
            title={contextError}
          >
            <span aria-hidden className="h-1.5 w-1.5 shrink-0 rounded-full bg-amber-400" />
            stale · retrying
          </p>
        )}
      </section>

      {project && (
        <section className="border-t border-neutral-200 dark:border-neutral-800 p-3">
          <div className="flex items-center justify-between">
            <h2 className="panel-title">Datasets</h2>
            <span className="font-mono text-[10px] text-neutral-400 dark:text-neutral-500">{datasets.length}</span>
          </div>
          {datasets.length === 0 ? (
            <p className="mt-2 text-[11px] text-neutral-500 dark:text-neutral-400">No datasets yet.</p>
          ) : (
            <ul className="mt-2 space-y-2">
              {datasets.map((dataset) => (
                <li key={dataset.id}>
                  <div className="flex items-center justify-between gap-2">
                    <span className="truncate font-mono text-[10px] text-neutral-500 dark:text-neutral-400" title={dataset.id}>
                      {shortId(dataset.id)}
                    </span>
                    <span className="shrink-0 font-mono text-[9px] uppercase text-neutral-400 dark:text-neutral-500">
                      {dataset.status}
                    </span>
                  </div>
                  <p className="truncate text-[11px] text-neutral-700 dark:text-neutral-300" title={dataset.name}>
                    {dataset.name}
                  </p>
                  <p className="font-mono text-[10px] text-neutral-400 dark:text-neutral-500">
                    {dataset.image_count} image{dataset.image_count === 1 ? "" : "s"}
                    {dataset.width && dataset.height ? ` · ${dataset.width}×${dataset.height}` : ""}
                  </p>
                </li>
              ))}
            </ul>
          )}
        </section>
      )}
    </>
  );
}

export default function AppShell() {
  const location = useLocation();
  const segments = location.pathname.split("/").filter(Boolean);
  const projectId = segments[0] === "projects" ? segments[1] : undefined;
  const runId = segments[0] === "runs" ? segments[1] : undefined;

  const [drawerOpen, setDrawerOpen] = useState(() => readStoredFlag(DRAWER_KEY, true));
  const [sideOpen, setSideOpen] = useState(() => readStoredFlag(SIDE_PANEL_KEY, true));
  const [filter, setFilter] = useState("");
  // The inline script in index.html already applied the stored theme before
  // first paint; this state keeps the toggle in sync and reacts to OS changes.
  const [theme, setTheme] = useState<ThemeMode>(readStoredTheme);

  const [projects, setProjects] = useState<Project[]>([]);
  const [runs, setRuns] = useState<Run[]>([]);
  const [project, setProject] = useState<Project | null>(null);
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [run, setRun] = useState<Run | null>(null);
  const [contextError, setContextError] = useState<string | null>(null);
  const [kaggle, setKaggle] = useState<KaggleStatus | null>(null);
  const [kaggleError, setKaggleError] = useState<string | null>(null);

  useEffect(() => {
    storeFlag(DRAWER_KEY, drawerOpen);
  }, [drawerOpen]);

  useEffect(() => {
    storeFlag(SIDE_PANEL_KEY, sideOpen);
  }, [sideOpen]);

  useEffect(() => {
    applyTheme(theme);
    storeTheme(theme);
    if (theme !== "system") return;
    return watchSystemTheme(() => applyTheme("system"));
  }, [theme]);

  // The project list feeds the drawer; refresh it on navigation so a just-created
  // project shows up without a reload.
  useEffect(() => {
    let cancelled = false;
    listProjects()
      .then((next) => {
        if (!cancelled) setProjects(next);
      })
      .catch(() => {
        // Drawer shows the empty state; pages surface their own project errors.
      });
    return () => {
      cancelled = true;
    };
  }, [location.pathname]);

  // Kaggle connection for the top bar and side panel; the GPU quota drains
  // slowly, so a minute of polling is plenty.
  useEffect(() => {
    let cancelled = false;
    function load() {
      getKaggleStatus()
        .then((status) => {
          if (cancelled) return;
          setKaggle(status);
          setKaggleError(null);
        })
        .catch((err) => {
          if (!cancelled) setKaggleError(errorMessage(err));
        });
    }
    load();
    const timer = window.setInterval(load, 60_000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, []);

  // Context for the drawer and side panel: the current project (with its runs
  // and datasets) or the current run (with its project's runs). One timer per
  // route, re-armed only after a tick completes (no overlapping requests), and
  // stopped once every run it watches is terminal.
  useEffect(() => {
    let cancelled = false;
    let timer: number | undefined;
    setProject(null);
    setDatasets([]);
    setRun(null);
    setRuns([]);
    setContextError(null);
    if (!projectId && !runId) return;

    async function tick() {
      let keepPolling = false;
      try {
        if (projectId) {
          const [nextProject, nextDatasets, nextRuns] = await Promise.all([
            getProject(projectId),
            listDatasets(projectId),
            listRuns(projectId),
          ]);
          if (cancelled) return;
          setProject(nextProject);
          setDatasets(nextDatasets);
          setRuns(nextRuns);
          setContextError(null);
          keepPolling = nextRuns.some(isActiveRun);
        } else if (runId) {
          const nextRun = await getRun(runId);
          if (cancelled) return;
          setRun(nextRun);
          setContextError(null);
          keepPolling = isActiveRun(nextRun);
          const nextRuns = await listRuns(nextRun.project_id);
          if (!cancelled) setRuns(nextRuns);
        }
      } catch (err) {
        if (cancelled) return;
        // Keep the last data on screen; the panel marks it stale and the next
        // tick retries.
        setContextError(errorMessage(err));
        keepPolling = true;
      }
      if (!cancelled && keepPolling) {
        timer = window.setTimeout(() => void tick(), CONTEXT_POLL_MS);
      }
    }

    void tick();
    return () => {
      cancelled = true;
      if (timer !== undefined) window.clearTimeout(timer);
    };
  }, [projectId, runId]);

  // [ toggles the drawer, ] toggles the side panel - except while typing in a field.
  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      if (event.metaKey || event.ctrlKey || event.altKey) return;
      const target = event.target as HTMLElement | null;
      if (
        target &&
        (target.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName))
      ) {
        return;
      }
      if (event.key === "[") {
        event.preventDefault();
        setDrawerOpen((open) => !open);
      } else if (event.key === "]") {
        event.preventDefault();
        setSideOpen((open) => !open);
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  const activeProjectId = projectId ?? run?.project_id ?? null;
  const projectName =
    project?.name ?? projects.find((item) => item.id === activeProjectId)?.name ?? null;

  const kaggleConnected = kaggle !== null && kaggle.configured && kaggle.verified !== false;
  // The dot carries the state; the visible label is always just "Kaggle".
  const kaggleState = kaggleError
    ? "unreachable"
    : kaggle === null
      ? "loading"
      : kaggleConnected
        ? "connected"
        : "not connected";
  const kaggleDot =
    kaggleError || (kaggle !== null && !kaggleConnected)
      ? "bg-red-500"
      : kaggleConnected
        ? "bg-green-500"
        : "bg-amber-400";
  const kaggleReason = kaggleDispatchBlockedReason(kaggle, kaggleError);
  const kaggleRemaining = kaggle?.gpu_quota?.remaining_seconds;
  const kaggleTitle =
    kaggleError ??
    kaggleReason ??
    (kaggleRemaining !== null && kaggleRemaining !== undefined
      ? `${formatGpuDuration(kaggleRemaining)} of GPU time left`
      : "Kaggle GPU status");

  return (
    <div className="flex h-dvh flex-col overflow-hidden">
      <header className="flex h-10 shrink-0 items-center gap-2 border-b border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 px-2">
        <button
          type="button"
          onClick={() => setDrawerOpen((open) => !open)}
          aria-expanded={drawerOpen}
          aria-label="Toggle navigation drawer"
          title="Toggle drawer (shortcut: [)"
          className="rounded-sm border border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-900 px-1.5 py-0.5 font-mono text-[10px] text-neutral-500 dark:text-neutral-400 hover:bg-neutral-100 dark:hover:bg-neutral-800 hover:text-neutral-900 dark:hover:text-neutral-100"
        >
          <span aria-hidden>[</span>
        </button>

        <Link to="/" className="flex shrink-0 items-baseline gap-1.5">
          <span className="wordmark-3d text-sm font-semibold tracking-tight">ThreeDee</span>
          <span className="hidden font-mono text-[9px] uppercase tracking-widest text-neutral-400 dark:text-neutral-500 lg:inline">
            console
          </span>
        </Link>

        <nav
          aria-label="Breadcrumb"
          className="hidden min-w-0 items-center gap-1.5 text-xs text-neutral-500 dark:text-neutral-400 sm:flex"
        >
          <Link to="/" className="shrink-0 hover:text-neutral-900 dark:hover:text-neutral-100">
            Projects
          </Link>
          {projectName && (
            <>
              <span className="text-neutral-300 dark:text-neutral-600">/</span>
              {projectId ? (
                <span className="truncate text-neutral-700 dark:text-neutral-300">{projectName}</span>
              ) : (
                <Link
                  to={`/projects/${activeProjectId ?? ""}`}
                  className="truncate hover:text-neutral-900 dark:hover:text-neutral-100"
                >
                  {projectName}
                </Link>
              )}
            </>
          )}
          {runId && (
            <>
              <span className="text-neutral-300 dark:text-neutral-600">/</span>
              <span className="shrink-0 font-mono text-[11px] text-neutral-700 dark:text-neutral-300">
                run {shortId(runId)}
              </span>
            </>
          )}
          {projectId && segments[2] === "upload" && (
            <>
              <span className="text-neutral-300 dark:text-neutral-600">/</span>
              <span className="shrink-0">upload</span>
            </>
          )}
          {location.pathname === "/comparison" && (
            <>
              <span className="text-neutral-300 dark:text-neutral-600">/</span>
              <span className="shrink-0">comparison</span>
            </>
          )}
        </nav>

        <div className="ml-auto flex shrink-0 items-center gap-2">
          <input
            value={filter}
            onChange={(event) => setFilter(event.target.value)}
            placeholder="Filter projects & runs…"
            aria-label="Filter projects and runs in the drawer"
            className="hidden w-52 rounded-sm border border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-900 px-2 py-0.5 font-mono text-[11px] placeholder:text-neutral-400 dark:placeholder:text-neutral-500 focus:border-neutral-400 dark:focus:border-neutral-600 focus:bg-white dark:focus:bg-neutral-800 focus:outline-none md:block"
          />
          <span
            className="hidden items-center gap-1.5 text-[11px] text-neutral-500 dark:text-neutral-400 sm:flex"
            title={kaggleTitle}
          >
            <span aria-hidden className={`h-1.5 w-1.5 shrink-0 rounded-full ${kaggleDot}`} />
            <span className="sr-only">Kaggle status: {kaggleState}</span>
            Kaggle
          </span>
          <button
            type="button"
            onClick={() => setTheme((mode) => nextTheme(mode))}
            aria-label={`Toggle theme (currently ${THEME_LABELS[theme]})`}
            title={`Theme: ${THEME_LABELS[theme]} (click to cycle system → light → dark)`}
            className="rounded-sm border border-neutral-200 bg-neutral-50 p-1 text-neutral-500 hover:bg-neutral-100 hover:text-neutral-900 dark:border-neutral-800 dark:bg-neutral-900 dark:text-neutral-400 dark:hover:bg-neutral-800 dark:hover:text-neutral-100"
          >
            <ThemeIcon mode={theme} />
          </button>
          <button
            type="button"
            onClick={() => setSideOpen((open) => !open)}
            aria-expanded={sideOpen}
            aria-label="Toggle side panel"
            title="Toggle side panel (shortcut: ])"
            className="rounded-sm border border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-900 px-1.5 py-0.5 font-mono text-[10px] text-neutral-500 dark:text-neutral-400 hover:bg-neutral-100 dark:hover:bg-neutral-800 hover:text-neutral-900 dark:hover:text-neutral-100"
          >
            <span aria-hidden>]</span>
          </button>
        </div>
      </header>

      <div className="flex min-h-0 flex-1">
        <NavDrawer
          open={drawerOpen}
          filter={filter}
          projects={projects}
          runs={runs}
          activeProjectId={activeProjectId}
          activeRunId={runId ?? null}
        />

        <main className="min-w-0 flex-1 overflow-y-auto">
          <Outlet />
        </main>

        {sideOpen && (
          <aside
            aria-label="Context panel"
            className="hidden w-64 shrink-0 overflow-y-auto border-l border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 lg:block xl:w-72"
          >
            <ContextPanel
              project={project}
              datasets={datasets}
              run={run}
              contextError={contextError}
            />
            <section className="border-t border-neutral-200 dark:border-neutral-800 p-3">
              <h2 className="panel-title">Kaggle</h2>
              <div className="mt-2 flex items-center gap-1.5 text-xs" title={kaggleTitle}>
                <span aria-hidden className={`h-1.5 w-1.5 shrink-0 rounded-full ${kaggleDot}`} />
                <span className="sr-only">Kaggle status: {kaggleState}</span>
                Kaggle
              </div>
              {kaggleReason && (
                <p className="mt-1 text-[11px] leading-snug text-neutral-500 dark:text-neutral-400">{kaggleReason}</p>
              )}
              {kaggleRemaining !== null && kaggleRemaining !== undefined && (
                <p className="mt-1 font-mono text-[11px] text-neutral-500 dark:text-neutral-400">
                  {formatGpuDuration(kaggleRemaining)} GPU left
                </p>
              )}
            </section>
          </aside>
        )}
      </div>
    </div>
  );
}
