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
import { formatGpuDuration, kaggleDispatchBlockedReason } from "../kaggle-status";

const DRAWER_KEY = "threedee:drawer";
const SIDE_PANEL_KEY = "threedee:side-panel";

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
      <dt className="shrink-0 text-[11px] text-neutral-500">{label}</dt>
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
            <MetaRow label="status" value={run.status} />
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
            <p className="mt-0.5 truncate font-mono text-[10px] text-neutral-500" title={project.id}>
              {project.id}
            </p>
            {project.description && (
              <p className="mt-1.5 text-[11px] leading-snug text-neutral-600">{project.description}</p>
            )}
            <p className="mt-1.5 font-mono text-[10px] text-neutral-400">
              created {formatDate(project.created_at)}
            </p>
          </div>
        ) : (
          <p className="mt-2 text-[11px] leading-snug text-neutral-500">
            Open a project or run to see its metadata here.
          </p>
        )}
        {contextError && (
          <p className="mt-2 rounded-sm border border-red-300 bg-red-50 p-1.5 text-[11px] text-red-700">
            {contextError}
          </p>
        )}
      </section>

      {project && (
        <section className="border-t border-neutral-200 p-3">
          <div className="flex items-center justify-between">
            <h2 className="panel-title">Datasets</h2>
            <span className="font-mono text-[10px] text-neutral-400">{datasets.length}</span>
          </div>
          {datasets.length === 0 ? (
            <p className="mt-2 text-[11px] text-neutral-500">No datasets yet.</p>
          ) : (
            <ul className="mt-2 space-y-2">
              {datasets.map((dataset) => (
                <li key={dataset.id}>
                  <div className="flex items-center justify-between gap-2">
                    <span className="truncate font-mono text-[10px] text-neutral-500" title={dataset.id}>
                      {shortId(dataset.id)}
                    </span>
                    <span className="shrink-0 font-mono text-[9px] uppercase text-neutral-400">
                      {dataset.status}
                    </span>
                  </div>
                  <p className="truncate text-[11px] text-neutral-700" title={dataset.name}>
                    {dataset.name}
                  </p>
                  <p className="font-mono text-[10px] text-neutral-400">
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

  // Context for the drawer and side panel: the current project (with its runs)
  // or the current run (with its project's runs).
  useEffect(() => {
    let cancelled = false;
    setProject(null);
    setDatasets([]);
    setRun(null);
    setRuns([]);
    setContextError(null);
    if (projectId) {
      Promise.all([getProject(projectId), listDatasets(projectId), listRuns(projectId)])
        .then(([nextProject, nextDatasets, nextRuns]) => {
          if (cancelled) return;
          setProject(nextProject);
          setDatasets(nextDatasets);
          setRuns(nextRuns);
        })
        .catch((err) => {
          if (!cancelled) setContextError(errorMessage(err));
        });
    } else if (runId) {
      getRun(runId)
        .then((nextRun) => {
          if (cancelled) return null;
          setRun(nextRun);
          return listRuns(nextRun.project_id);
        })
        .then((nextRuns) => {
          if (!cancelled && nextRuns) setRuns(nextRuns);
        })
        .catch((err) => {
          if (!cancelled) setContextError(errorMessage(err));
        });
    }
    return () => {
      cancelled = true;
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
  const kaggleLabel = kaggleError
    ? "Kaggle unreachable"
    : kaggle === null
      ? "Kaggle…"
      : kaggleConnected
        ? "Kaggle ready"
        : "Kaggle off";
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
      : "Kaggle is ready");

  return (
    <div className="flex h-dvh flex-col overflow-hidden">
      <header className="flex h-10 shrink-0 items-center gap-2 border-b border-neutral-200 bg-white px-2">
        <button
          type="button"
          onClick={() => setDrawerOpen((open) => !open)}
          aria-expanded={drawerOpen}
          aria-label="Toggle navigation drawer"
          title="Toggle drawer (shortcut: [)"
          className="rounded-sm border border-neutral-200 bg-neutral-50 px-1.5 py-0.5 font-mono text-[10px] text-neutral-500 hover:bg-neutral-100 hover:text-neutral-900"
        >
          <span aria-hidden>[</span>
        </button>

        <Link to="/" className="flex shrink-0 items-baseline gap-1.5">
          <span className="text-sm font-semibold tracking-tight">ThreeDee</span>
          <span className="hidden font-mono text-[9px] uppercase tracking-widest text-neutral-400 lg:inline">
            console
          </span>
        </Link>

        <nav
          aria-label="Breadcrumb"
          className="hidden min-w-0 items-center gap-1.5 text-xs text-neutral-500 sm:flex"
        >
          <Link to="/" className="shrink-0 hover:text-neutral-900">
            Projects
          </Link>
          {projectName && (
            <>
              <span className="text-neutral-300">/</span>
              {projectId ? (
                <span className="truncate text-neutral-700">{projectName}</span>
              ) : (
                <Link
                  to={`/projects/${activeProjectId ?? ""}`}
                  className="truncate hover:text-neutral-900"
                >
                  {projectName}
                </Link>
              )}
            </>
          )}
          {runId && (
            <>
              <span className="text-neutral-300">/</span>
              <span className="shrink-0 font-mono text-[11px] text-neutral-700">
                run {shortId(runId)}
              </span>
            </>
          )}
          {projectId && segments[2] === "upload" && (
            <>
              <span className="text-neutral-300">/</span>
              <span className="shrink-0">upload</span>
            </>
          )}
          {location.pathname === "/comparison" && (
            <>
              <span className="text-neutral-300">/</span>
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
            className="hidden w-52 rounded-sm border border-neutral-200 bg-neutral-50 px-2 py-0.5 font-mono text-[11px] placeholder:text-neutral-400 focus:border-neutral-400 focus:bg-white focus:outline-none md:block"
          />
          <span
            className="hidden items-center gap-1.5 text-[11px] text-neutral-500 sm:flex"
            title={kaggleTitle}
          >
            <span aria-hidden className={`h-1.5 w-1.5 shrink-0 rounded-full ${kaggleDot}`} />
            <span className="sr-only">Kaggle status: </span>
            {kaggleLabel}
          </span>
          <button
            type="button"
            onClick={() => setSideOpen((open) => !open)}
            aria-expanded={sideOpen}
            aria-label="Toggle side panel"
            title="Toggle side panel (shortcut: ])"
            className="rounded-sm border border-neutral-200 bg-neutral-50 px-1.5 py-0.5 font-mono text-[10px] text-neutral-500 hover:bg-neutral-100 hover:text-neutral-900"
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
            className="hidden w-64 shrink-0 overflow-y-auto border-l border-neutral-200 bg-white lg:block xl:w-72"
          >
            <ContextPanel
              project={project}
              datasets={datasets}
              run={run}
              contextError={contextError}
            />
            <section className="border-t border-neutral-200 p-3">
              <h2 className="panel-title">Kaggle</h2>
              <div className="mt-2 flex items-center gap-1.5 text-xs" title={kaggleTitle}>
                <span aria-hidden className={`h-1.5 w-1.5 shrink-0 rounded-full ${kaggleDot}`} />
                {kaggleLabel}
              </div>
              {kaggleReason && (
                <p className="mt-1 text-[11px] leading-snug text-neutral-500">{kaggleReason}</p>
              )}
              {kaggleRemaining !== null && kaggleRemaining !== undefined && (
                <p className="mt-1 font-mono text-[11px] text-neutral-500">
                  {formatGpuDuration(kaggleRemaining)} GPU left
                  {kaggle?.min_gpu_seconds !== undefined
                    ? ` · ${formatGpuDuration(kaggle.min_gpu_seconds)} required`
                    : ""}
                </p>
              )}
            </section>
          </aside>
        )}
      </div>
    </div>
  );
}
