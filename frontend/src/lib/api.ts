import type {
  ChatEntry,
  ChatReply,
  DiffReport,
  DownloadState,
  ExportPackResult,
  Job,
  PackAuditReport,
  Project,
  ProjectSettings,
  Settings,
  SetupStatus,
  UpdateInfo,
  VerifyReport,
} from "./types";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, init);
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail ?? body);
    } catch {
      /* not json */
    }
    throw new Error(detail || `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

const json = (method: string, body: unknown): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export interface CreateJobOptions {
  prompt?: string;
  description?: string;
  preset?: string;
  focus_box?: string | null;
  reference_colors?: "original" | "delit" | null;
  octree_resolution: number;
  target_tris: number;
  remove_bg: "auto" | "always" | "never";
  seed: number;
  candidates?: number;
  silhouette_refine?: boolean;
  height_m: number | null;
  flat: boolean;
  texture: boolean;
  texture_size: number;
  rig: boolean;
  rig_type?: string;
  ai_rig?: boolean;
  ai_back?: boolean;
  sheet_paint?: boolean;
  guide?: boolean;
  batch: boolean;
  style?: string;
  project_id?: string;
  note?: string;
  title?: string;
  texture_style?: string;
  paint?: string;
  engine?: string;
  metallic_max?: number | null;
  face_closeup?: boolean;
  symmetry_x?: boolean;
  style_from?: string | null;
  style_strength?: number | null;
  anim_intensity?: number | null;
}

export function createJob(
  file: File | null,
  opts: CreateJobOptions,
  refs?: File[],
  views?: File[],
  turnaround?: File | null,
): Promise<Job> {
  const form = new FormData();
  if (file) form.append("file", file);
  for (const r of refs ?? []) form.append("refs", r);
  for (const v of views ?? []) form.append("views", v);
  if (turnaround) form.append("turnaround", turnaround);
  for (const [k, v] of Object.entries(opts)) {
    if (v !== null && v !== undefined && v !== "") form.append(k, String(v));
  }
  return request<Job>("/api/jobs", { method: "POST", body: form });
}

export const runJobAction = (jobId: string, action: string, body: Record<string, unknown> = {}) =>
  request<Job>(`/api/jobs/${jobId}/actions/${action}`, json("POST", body));

export const sendChat = (projectId: string, jobId: string | null, message: string, region?: number[] | null) =>
  request<ChatReply>(`/api/projects/${projectId}/chat`, json("POST", { message, job_id: jobId, region: region ?? null }));

export const createProject = (name: string, settings: Partial<ProjectSettings>) =>
  request<Project>("/api/projects", json("POST", { name, settings }));
export const updateProject = (id: string, patch: { name?: string; settings?: Partial<ProjectSettings> }) =>
  request<Project>(`/api/projects/${id}`, json("PATCH", patch));
export const deleteProject = (id: string) => request<{ deleted: string; jobs: number }>(`/api/projects/${id}`, { method: "DELETE" });
export const getChat = (thread: string) => request<ChatEntry[]>(`/api/chats/${thread}`);

export const getSettings = () => request<Settings>("/api/settings");
export const putSettings = (patch: Record<string, unknown>) => request<Settings>("/api/settings", json("PUT", patch));
export const testSettings = (what: "llm" | "vision" | "image" | "blender" | "provider", provider?: string) =>
  request<{ ok: boolean; msg: string }>("/api/settings/test", json("POST", provider ? { what, provider } : { what }));
export const listProviderModels = (provider: string) =>
  request<{ provider: string; models: string[]; text_models: string[]; image_models: string[] }>(
    `/api/settings/models?provider=${encodeURIComponent(provider)}`,
  );

export const getSetup = () => request<SetupStatus>("/api/setup");
export const getUpdate = (refresh = false) => request<UpdateInfo>(`/api/update${refresh ? "?refresh=1" : ""}`);
export const applyUpdate = () => request<{ started: boolean }>("/api/update/apply", { method: "POST" });
export const putSetup = (patch: { pack?: string; done?: boolean }) => request<SetupStatus>("/api/setup", json("PUT", patch));
export const startDownload = (pack: string) => request<DownloadState>("/api/setup/download", json("POST", { pack }));
export const cancelDownload = () => request<DownloadState>("/api/setup/download/cancel", { method: "POST" });

export const cancelJob = (id: string) => request<Job>(`/api/jobs/${id}/cancel`, { method: "POST" });
export const retryJob = (id: string) => request<Job>(`/api/jobs/${id}/retry`, { method: "POST" });
export const deleteJob = (id: string) => request<{ deleted: string }>(`/api/jobs/${id}`, { method: "DELETE" });
/** A model = the first job of a conversation thread and every version made from it. */
export const renameModel = (thread: string, title: string) =>
  request<{ thread: string; title: string }>(`/api/threads/${thread}`, json("PATCH", { title }));
export const deleteModel = (thread: string) => request<{ deleted: string[] }>(`/api/threads/${thread}`, { method: "DELETE" });

export interface StorageUsage {
  models_bytes: number;
  jobs_bytes: number;
  cache_bytes: number;
  free_bytes: number;
  freed_bytes?: number;
  failed?: number;
}
export const getStorage = () => request<StorageUsage>("/api/storage");
export const cleanStorage = () => request<StorageUsage>("/api/storage/clean", { method: "POST" });

export const exportUrl = (id: string, fmt: string, clips?: string[]) => {
  const base = `/api/jobs/${id}/export/${fmt}`;
  const clean = (clips ?? []).map((c) => c.trim()).filter(Boolean);
  return clean.length ? `${base}?clips=${encodeURIComponent(clean.join(","))}` : base;
};

export const iconUrl = (id: string, size = 256) => `/api/jobs/${id}/icon?size=${size}`;

export const verifyJob = (jobId: string, target = "roblox") =>
  request<VerifyReport>(`/api/jobs/${jobId}/verify?target=${encodeURIComponent(target)}`);

export const diffModels = (a: string, b: string) =>
  request<DiffReport>(`/api/diff?a=${encodeURIComponent(a)}&b=${encodeURIComponent(b)}`);

export const auditProject = (projectId: string, target = "roblox") =>
  request<PackAuditReport>(`/api/projects/${projectId}/audit?target=${encodeURIComponent(target)}`);

export const exportPack = (
  projectId: string,
  body: { fmt: string; target?: string; with_icons?: boolean; icon_size?: number; clips?: string[]; out_dir?: string },
) => request<ExportPackResult>(`/api/projects/${projectId}/export-pack`, json("POST", body));

export function retargetAnimation(jobId: string, file: File, name = ""): Promise<{ clip: string; frames: number; model_url: string; bytes: number }> {
  const form = new FormData();
  form.append("file", file);
  if (name.trim()) form.append("name", name.trim());
  return request(`/api/jobs/${jobId}/retarget`, { method: "POST", body: form });
}

export function uploadThumb(id: string, blob: Blob): Promise<{ thumb_url: string }> {
  const form = new FormData();
  form.append("file", blob, "thumb.jpg");
  return request(`/api/jobs/${id}/thumb`, { method: "POST", body: form });
}

/** Gallery picture: a render of the model once the viewer has shown it, else the source image. */
export const thumbUrl = (job: Job) => job.result?.thumb_url ?? inputUrl(job);

const IMG = /\.(png|jpe?g|webp)$/i;
/** The rig's front picture of the model (rest pose) used to mark body regions, if any. */
export const bodyMapUrl = (job: Job) => {
  for (const s of job.result?.stages ?? []) {
    if (s.worker !== "rig_blender") continue;
    const a = s.artifacts.find((x) => x.role === "body_map");
    if (a?.url) return a.url;
  }
  return job.result?.rig_views?.body_map ?? null; // kept from the source (texture style, cleanup)
};

/** The model has a skeleton: built by this job, or kept from its source (texture style, cleanup). */
export const isRigged = (job: Job) =>
  /\+rig(\+|$)/.test(job.pipeline) || job.pipeline === "rig_existing" || job.params.rigged === true;

/** The picture a job came from: the upload, or the image the AI generated. */
export const inputUrl = (job: Job) => {
  if (job.input_name && IMG.test(job.input_name)) return `/files/${job.id}/${job.input_name}`;
  return job.result?.image_url ?? null;
};
