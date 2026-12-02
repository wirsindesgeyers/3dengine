import { create } from "zustand";
import type { Backdrop, Job, Progress, Project, Settings, SetupStatus, Telemetry, ViewMode } from "./types";

function load<T>(key: string, fallback: T): T {
  try {
    const v = localStorage.getItem(key);
    return v === null ? fallback : (JSON.parse(v) as T);
  } catch {
    return fallback;
  }
}
function save(key: string, value: unknown) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch {
    /* private mode */
  }
}

/** The project dialog: making a new project, or the settings of one. */
export type ProjectDialogState = { mode: "new" } | { mode: "edit"; id: string } | null;

export interface Toast {
  msg: string;
  kind: "err" | "ok";
}

interface State {
  jobs: Record<string, Job>;
  projects: Record<string, Project>;
  loaded: boolean; // first "hello" from the server arrived
  projectId: string | null; // null = projects home
  selectedId: string | null; // null inside a project = "new model" in the chat
  telemetry: Telemetry | null;
  connected: boolean;
  viewMode: ViewMode;
  backdrop: Backdrop;
  showGrid: boolean;
  showSkeleton: boolean;
  clip: string | null; // animation playing in the viewer
  pauseDuringJobs: boolean;
  railOpen: boolean;
  detailsOpen: boolean;
  settingsOpen: boolean;
  setupOpen: boolean;
  setup: SetupStatus | null;
  projectDialog: ProjectDialogState;
  settings: Settings | null;
  toast: Toast | null;
  modelLoading: boolean;
  setModelLoading: (v: boolean) => void;

  hello: (jobs: Job[], projects: Project[]) => void;
  upsert: (job: Job) => void;
  remove: (jobId: string) => void;
  progress: (jobId: string, p: Progress) => void;
  upsertProject: (p: Project) => void;
  removeProject: (id: string) => void;
  openProject: (id: string | null) => void;
  select: (id: string | null) => void;
  setTelemetry: (t: Telemetry) => void;
  setConnected: (c: boolean) => void;
  setViewMode: (m: ViewMode) => void;
  setBackdrop: (b: Backdrop) => void;
  toggleGrid: () => void;
  toggleSkeleton: () => void;
  setClip: (c: string | null) => void;
  setPauseDuringJobs: (v: boolean) => void;
  toggleRail: () => void;
  setDetailsOpen: (v: boolean) => void;
  setSettingsOpen: (v: boolean) => void;
  setSetupOpen: (v: boolean) => void;
  setSetup: (s: SetupStatus) => void;
  setProjectDialog: (v: ProjectDialogState) => void;
  setSettings: (s: Settings) => void;
  showToast: (msg: string | null, kind?: Toast["kind"]) => void;
}

export const useStore = create<State>((set, get) => ({
  jobs: {},
  projects: {},
  loaded: false,
  projectId: load<string | null>("projectId", null),
  selectedId: load<string | null>("selectedId", null),
  telemetry: null,
  connected: false,
  viewMode: load<ViewMode>("viewMode", "shaded"),
  backdrop: load<Backdrop>("backdrop", "dark"),
  showGrid: load("showGrid", true),
  showSkeleton: false,
  clip: null,
  pauseDuringJobs: load("pauseDuringJobs", true),
  railOpen: load("railOpen", true),
  detailsOpen: false,
  settingsOpen: false,
  setupOpen: false,
  setup: null,
  projectDialog: null,
  settings: null,
  toast: null,
  modelLoading: false,
  setModelLoading: (v) => set({ modelLoading: v }),

  hello: (jobs, projects) => {
    const map: Record<string, Job> = {};
    for (const j of jobs) map[j.id] = j;
    const pmap: Record<string, Project> = {};
    for (const p of projects) pmap[p.id] = p;
    const s = get();
    const projectId = s.projectId && pmap[s.projectId] ? s.projectId : null;
    const sel = s.selectedId && map[s.selectedId]?.project_id === projectId ? s.selectedId : null;
    const fallback = projectId ? sortedJobs(map, projectId).find((j) => j.status === "done")?.id ?? null : null;
    set({ jobs: map, projects: pmap, loaded: true, projectId, selectedId: sel ?? fallback });
  },
  upsert: (job) =>
    set((s) => {
      const prev = s.jobs[job.id];
      // follow a job of the open project the moment it finishes, unless another finished one is on screen
      const justFinished = job.status === "done" && prev?.status !== "done" && job.project_id === s.projectId;
      const current = s.selectedId ? s.jobs[s.selectedId] : null;
      const follow = justFinished && (!current || current.status !== "done" || current.id === job.id || job.params.parent_job === current.id);
      // a new job of the open project, made while "new model" is selected, becomes the selection
      const adopt = !prev && !s.selectedId && job.project_id === s.projectId;
      const select = follow || adopt;
      if (select) save("selectedId", job.id);
      return { jobs: { ...s.jobs, [job.id]: job }, selectedId: select ? job.id : s.selectedId, clip: select ? null : s.clip };
    }),
  remove: (jobId) =>
    set((s) => {
      if (!s.jobs[jobId]) return s;
      const { [jobId]: _gone, ...jobs } = s.jobs;
      if (s.selectedId !== jobId) return { jobs };
      const next = s.projectId ? sortedJobs(jobs, s.projectId).find((j) => j.status === "done")?.id ?? null : null;
      save("selectedId", next);
      return { jobs, selectedId: next, clip: null };
    }),
  progress: (jobId, p) =>
    set((s) => {
      const job = s.jobs[jobId];
      if (!job) return s;
      return { jobs: { ...s.jobs, [jobId]: { ...job, progress: p, stage_index: p.stage_index } } };
    }),
  upsertProject: (p) => set((s) => ({ projects: { ...s.projects, [p.id]: p } })),
  removeProject: (id) =>
    set((s) => {
      const { [id]: _gone, ...projects } = s.projects;
      const jobs = Object.fromEntries(Object.entries(s.jobs).filter(([, j]) => j.project_id !== id));
      if (s.projectId !== id) return { projects, jobs };
      save("projectId", null);
      return { projects, jobs, projectId: null, selectedId: null };
    }),
  openProject: (id) => {
    save("projectId", id);
    const s = get();
    const first = id ? sortedJobs(s.jobs, id).find((j) => j.status === "done")?.id ?? null : null;
    save("selectedId", first);
    set({ projectId: id, selectedId: first, clip: null, detailsOpen: false });
  },
  select: (id) => {
    save("selectedId", id);
    set({ selectedId: id, clip: null });
  },
  setTelemetry: (t) => set({ telemetry: t }),
  setConnected: (c) => set({ connected: c }),
  setViewMode: (m) => {
    save("viewMode", m);
    set({ viewMode: m });
  },
  setBackdrop: (b) => {
    save("backdrop", b);
    set({ backdrop: b });
  },
  toggleGrid: () => {
    const v = !get().showGrid;
    save("showGrid", v);
    set({ showGrid: v });
  },
  toggleSkeleton: () => set({ showSkeleton: !get().showSkeleton }),
  setClip: (c) => set({ clip: c }),
  setPauseDuringJobs: (v) => {
    save("pauseDuringJobs", v);
    set({ pauseDuringJobs: v });
  },
  toggleRail: () => {
    const v = !get().railOpen;
    save("railOpen", v);
    set({ railOpen: v });
  },
  setDetailsOpen: (v) => set({ detailsOpen: v }),
  setSettingsOpen: (v) => set({ settingsOpen: v }),
  setSetupOpen: (v) => set({ setupOpen: v }),
  setSetup: (s) => set({ setup: s }),
  setProjectDialog: (v) => set({ projectDialog: v }),
  setSettings: (s) => set({ settings: s }),
  showToast: (msg, kind = "err") => set({ toast: msg ? { msg, kind } : null }),
}));

/** Newest first; only the jobs of one project when `projectId` is given. */
export const sortedJobs = (jobs: Record<string, Job>, projectId?: string | null) =>
  Object.values(jobs)
    .filter((j) => projectId === undefined || j.project_id === projectId)
    .sort((a, b) => b.created_at - a.created_at);

/** Jobs of the same conversation thread (the first job and everything derived from it). */
export const threadOf = (job: Job) => (job.params.thread as string | undefined) || job.id;

/** A model and its versions: the root of each thread, newest version first. */
export function lineages(jobs: Record<string, Job>, projectId: string) {
  const groups = new Map<string, Job[]>();
  for (const j of sortedJobs(jobs, projectId)) {
    const t = threadOf(j);
    if (!groups.has(t)) groups.set(t, []);
    groups.get(t)!.push(j);
  }
  return [...groups.entries()].map(([thread, versions]) => ({ thread, versions, latest: versions[0] }));
}
