import { Link } from "react-router-dom";
import type { Project, Run } from "../../lib/api";
import { shortId } from "../../lib/format";

interface NavDrawerProps {
  open: boolean;
  filter: string;
  projects: Project[];
  runs: Run[];
  activeProjectId: string | null;
  activeRunId: string | null;
}

function matches(values: Array<string | null | undefined>, filter: string): boolean {
  const needle = filter.trim().toLowerCase();
  if (!needle) return true;
  return values.some((value) => (value ?? "").toLowerCase().includes(needle));
}

function Initial({ name, active }: { name: string; active: boolean }) {
  return (
    <span
      aria-hidden
      className={`grid h-6 w-6 shrink-0 place-items-center rounded-sm border font-mono text-[10px] uppercase ${
        active
          ? "border-white/40 bg-white/10 text-white"
          : "border-neutral-200 bg-neutral-50 text-neutral-600"
      }`}
    >
      {name.slice(0, 1)}
    </span>
  );
}

function SectionHeader({ label, count }: { label: string; count: number }) {
  return (
    <div className="flex items-center justify-between border-b border-neutral-200 px-2 py-1.5">
      <span className="text-[11px] font-semibold uppercase tracking-wider text-neutral-500">
        {label}
      </span>
      <span className="font-mono text-[10px] text-neutral-400">{count}</span>
    </div>
  );
}

export default function NavDrawer({
  open,
  filter,
  projects,
  runs,
  activeProjectId,
  activeRunId,
}: NavDrawerProps) {
  const visibleProjects = projects.filter((project) => matches([project.name, project.id], filter));
  const visibleRuns = runs.filter((run) =>
    matches([run.id, run.method, run.status], filter),
  );

  const rail = (
    <div className="flex w-11 shrink-0 flex-col items-center gap-1 overflow-y-auto py-2">
      {visibleProjects.map((project) => {
        const active = project.id === activeProjectId;
        return (
          <Link
            key={project.id}
            to={`/projects/${project.id}`}
            title={project.name}
            aria-label={`Project ${project.name}`}
            className={`rounded-sm p-0.5 ${active ? "ring-1 ring-neutral-900" : ""}`}
          >
            <Initial name={project.name} active={active} />
          </Link>
        );
      })}
      {visibleRuns.length > 0 && <div className="my-1 h-px w-5 bg-neutral-200" />}
      {visibleRuns.map((run) => {
        const active = run.id === activeRunId;
        return (
          <Link
            key={run.id}
            to={`/runs/${run.id}`}
            title={`${shortId(run.id)} · ${run.method} · ${run.status}`}
            aria-label={`Run ${run.id}`}
            className={`grid h-6 w-6 place-items-center rounded-sm border font-mono text-[9px] ${
              active
                ? "border-neutral-900 bg-neutral-900 text-white"
                : "border-neutral-200 bg-neutral-50 text-neutral-600 hover:bg-neutral-100"
            }`}
          >
            {shortId(run.id, 2)}
          </Link>
        );
      })}
    </div>
  );

  const expanded = (
    <div className="flex w-60 shrink-0 flex-col">
      <div className="flex min-h-0 flex-1 flex-col">
        <SectionHeader label="Projects" count={visibleProjects.length} />
        <nav aria-label="Projects" className="max-h-[45%] min-h-0 flex-1 overflow-y-auto p-1">
          {visibleProjects.map((project) => {
            const active = project.id === activeProjectId;
            return (
              <Link
                key={project.id}
                to={`/projects/${project.id}`}
                title={project.name}
                className={`flex items-center gap-2 rounded-sm px-1.5 py-1 text-xs ${
                  active
                    ? "bg-neutral-900 text-white"
                    : "text-neutral-700 hover:bg-neutral-100"
                }`}
              >
                <Initial name={project.name} active={active} />
                <span className="truncate">{project.name}</span>
              </Link>
            );
          })}
          {visibleProjects.length === 0 && (
            <p className="px-2 py-1 text-xs text-neutral-500">No matching projects.</p>
          )}
        </nav>

        <SectionHeader label="Runs" count={visibleRuns.length} />
        <nav aria-label="Runs" className="min-h-0 flex-1 overflow-y-auto p-1">
          {visibleRuns.map((run) => {
            const active = run.id === activeRunId;
            return (
              <Link
                key={run.id}
                to={`/runs/${run.id}`}
                title={`${run.id} · ${run.method} · ${run.status}`}
                className={`flex items-center gap-2 rounded-sm px-1.5 py-1 text-xs ${
                  active
                    ? "bg-neutral-900 text-white"
                    : "text-neutral-700 hover:bg-neutral-100"
                }`}
              >
                <span className="shrink-0 font-mono text-[10px]">{shortId(run.id)}</span>
                <span className="truncate text-[10px] opacity-70">{run.method}</span>
                <span
                  className={`ml-auto max-w-[76px] shrink-0 truncate font-mono text-[9px] uppercase ${
                    active ? "text-white/70" : "text-neutral-400"
                  }`}
                >
                  {run.status}
                </span>
              </Link>
            );
          })}
          {visibleRuns.length === 0 && (
            <p className="px-2 py-1 text-xs text-neutral-500">
              {activeProjectId ? "No runs in this project." : "Open a project to list its runs."}
            </p>
          )}
        </nav>
      </div>
      <div className="border-t border-neutral-200 px-2 py-1 font-mono text-[10px] text-neutral-400">
        [ drawer · ] panel
      </div>
    </div>
  );

  return (
    <>
      <aside
        aria-label="Navigation"
        className="flex shrink-0 border-r border-neutral-200 bg-white md:hidden"
      >
        {rail}
      </aside>
      <aside
        aria-label="Navigation"
        className={`hidden shrink-0 border-r border-neutral-200 bg-white md:flex ${
          open ? "" : "w-11"
        }`}
      >
        {open ? expanded : rail}
      </aside>
    </>
  );
}
