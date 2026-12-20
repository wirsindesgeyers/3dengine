export type JobStatus = "queued" | "running" | "done" | "failed" | "cancelled";

export interface Progress {
  stage_index: number;
  stage_count: number;
  stage_label: string;
  label: string;
  msg?: string | null;
  pct: number;
  overall: number;
}

export interface StageResult {
  worker: string;
  label: string;
  outcome: string;
  duration_s: number;
  peak_ram_mb: number;
  data: Record<string, unknown>;
  artifacts: { url: string | null; kind: string; [k: string]: unknown }[];
}

export interface MeshMetrics {
  tris: number;
  verts: number;
  tris_in: number;
  quads?: number;
  quad_pct?: number;
  non_manifold_edges?: number;
  ao_mean?: number;
  metallic_mean?: number;
  roughness_mean?: number;
  sockets?: { name: string; bone: string; pos?: number[] }[];
  foot_contact?: { floor_penetration_h?: number; foot_slide_h?: number; ok?: boolean };
  watertight: boolean;
  size_bytes: number;
  dimensions_m: [number, number, number];
  texture_size?: number;
  maps?: string[];
  texture_seen?: number;
  animations?: string[];
  /** Newer rigs: each clip with its group, whether it loops and its length (30 fps frames). */
  clips?: { name: string; group: string; loop: boolean; frames: number }[];
  bones?: number;
  rig_type?: string;
  rig_quality?: {
    stretch_max?: number;
    torn_pct?: number;
    bleed_pct?: number;
    worst_clip?: string;
    ok?: boolean;
    retried?: boolean;
    retry_improved?: boolean;
    retry_reason?: string;
  };
  detected?: boolean;
  notes?: string[];
  plan?: { source?: string; note?: string; focus_box?: number[] };
  reference?: {
    coverage?: number;
    iou?: number;
    skipped?: string;
    camera?: { elev: number; azim: number };
    fidelity?: { silhouette: number; detail?: number; region?: "rosto" | "frente"; score?: number };
    back?: { applied?: boolean; iou?: number; coverage?: number; error?: string };
  };
  prompt_used?: string;
  texture_style?: string | null;
  shape_selection?: {
    candidates?: number;
    selected_seed?: number;
    best_score?: number;
    silhouette_iou?: number | null;
    consensus_chamfer?: number | null;
  };
  silhouette?: {
    applied?: boolean;
    iou_before?: number;
    iou_after?: number;
    iou_gain?: number;
    azim?: number;
    elev?: number;
  };
}

export interface JobParams {
  preset?: string;
  description?: string;
  prompt?: string;
  thread?: string;
  parent_job?: string;
  source_job?: string;
  flat?: boolean;
  target_tris?: number;
  [k: string]: unknown;
}

export type Target = "roblox" | "godot" | "unity" | "unreal" | "print3d" | "free";
/** Retro look applied on top of the paint: "" = none. */
export type TextureStyle = "" | "psx" | "pixel" | "lowres";

/** GET /api/update: this copy vs the GitHub branch it was cloned from. */
export interface UpdateInfo {
  supported: boolean;
  reason?: string;
  current?: string;
  latest?: string;
  behind: number;
  commits: { id: string; date: string; title: string }[];
  dirty?: string[];
  blockers: string[];
  error?: string | null;
  last_update?: string | null;
}
/** "" = multiview diffusion + projected picture; "faces" = each side painted by the image AI. */
export type Paint = "" | "faces";
/** Which model turns the picture into 3D; "auto" = Pixal3D for characters/creatures when installed. */
export type Engine = "auto" | "hunyuan" | "pixal3d";

export interface ProjectSettings {
  target: Target;
  style: string;
  kind: string;
  texture_size: 0 | 1024 | 2048;
  target_tris: number;
  rig: boolean;
  flat: boolean;
  octree_resolution: number;
  height_m: number | null;
  ai_back: boolean;
  faithful: boolean;
  texture_style: TextureStyle;
  paint: Paint;
  candidates?: number;
  silhouette_refine?: boolean;
  engine?: Engine;
  rules?: string[];
  export: string;
}

export interface VerifyAxis {
  status: "pass" | "warn" | "fail" | "skip";
  notes: string[];
  [k: string]: unknown;
}

export interface VerifyReport {
  job_id: string;
  title: string;
  target: string;
  verdict: "pass" | "warn" | "fail";
  score: number;
  axes: Record<string, VerifyAxis>;
  suggested_calls: { tool: string; args: Record<string, unknown>; why: string }[];
  project_rules: string[];
}

export interface DiffReport {
  before: { id: string; title: string };
  after: { id: string; title: string };
  deltas: Record<string, { before: number; after: number; delta: number }>;
  clips_added: string[];
  clips_removed: string[];
  improved: string[];
  regressed: string[];
}

export interface PackAuditReport {
  target: string;
  asset_count: number;
  rigged_count: number;
  retopo_count: number;
  sockets_total: number;
  total_tris: number;
  estimated_tex_vram_mb: number;
  pbr_ready_pct: number;
  foot_contact_issues: number;
  score: number;
  grade: "A" | "B" | "C" | "D";
  warnings: { job_id: string; title: string; severity: string; msg: string }[];
}

export interface ExportPackResult {
  path: string;
  manifest: string;
  asset_count: number;
  audit: { score: number; grade: string; total_tris: number; estimated_tex_vram_mb: number; pbr_ready_pct: number };
}

export interface Project {
  id: string;
  name: string;
  created_at: number;
  updated_at: number;
  settings: ProjectSettings;
  count: number;
  covers: string[];
}

export interface Job {
  id: string;
  project_id?: string | null;
  created_at: number;
  status: JobStatus;
  priority: number;
  pipeline: string;
  title: string | null;
  input_name: string | null;
  params: JobParams;
  stage_index: number | null;
  stage_count: number;
  progress: Progress | null;
  error: string | null;
  result: {
    stages: StageResult[];
    total_s: number;
    model_url?: string;
    image_url?: string;
    thumb_url?: string;
    metrics?: MeshMetrics;
    maps?: Record<string, string>;
    rig_views?: { body_map?: string; poses?: string };
  } | null;
  started_at: number | null;
  finished_at: number | null;
}

export interface Telemetry {
  ram_used_mb: number;
  ram_total_mb: number;
  ram_available_mb: number;
  cpu_pct: number;
  gpu: string | null;
  vram_used_mb?: number;
  vram_total_mb?: number;
  gpu_temp_c?: number;
  gpu_util_pct?: number;
  worker: string | null;
  running_job: string | null;
  queued: number;
}

export type ServerEvent =
  | { type: "hello"; jobs: Job[]; projects: Project[]; system: Telemetry }
  | { type: "project"; project: Project }
  | { type: "project_deleted"; project_id: string }
  | { type: "job"; job: Job }
  | { type: "deleted"; job_id: string }
  | { type: "chat"; thread: string }
  | ({ type: "progress"; job_id: string } & Progress)
  | ({ type: "telemetry" } & Telemetry);

export type ViewMode = "shaded" | "albedo" | "ao" | "roughness" | "metallic" | "clay" | "wireframe" | "normals";
export type Backdrop = "dark" | "neutral" | "light";

export interface ProviderKeyEntry {
  api_key: string;
  base_url: string;
  has_key?: boolean;
}

export interface ProviderSettings {
  provider: string;
  api_key: string;
  has_key?: boolean;
  model: string;
  base_url: string;
  use_llm_key?: boolean;
  /** image generator only (OpenAI): what each picture costs */
  quality?: "low" | "medium" | "high";
}

export interface Settings {
  providers?: Record<string, ProviderKeyEntry>;
  llm: ProviderSettings;
  vision?: ProviderSettings;
  image: ProviderSettings;
  blender_path: string;
  pixal3d_path?: string;
  pack: string;
  setup_done: boolean;
  defaults: Record<string, unknown>;
  status: {
    llm: boolean; vision?: boolean; image: boolean; blender: string | null;
    pixal3d?: { available: boolean; path: string; missing: string[] };
  };
  catalog: {
    key_providers?: string[];
    llm_providers: string[];
    vision_providers?: string[];
    image_providers: string[];
    llm_models: Record<string, string>;
    vision_models?: Record<string, string>;
    image_models: Record<string, string>;
    base_urls: Record<string, string>;
  };
}

export interface ChatEntry {
  role: "user" | "assistant";
  text: string;
  job_id?: string | null;
  action?: string;
  via?: string;
  region?: number[];
  download?: { url: string; fmt: string } | null;
  ts: number;
}

export interface ChatReply {
  thread: string;
  reply: string;
  action: string;
  job: Job | null;
  via: string;
  history: ChatEntry[];
  download?: { url: string; fmt: string } | null;
}

/** What each worker does, in plain words (shown while it runs). */
export const WORKER_LABELS: Record<string, string> = {
  ai_image: "Imagem por IA",
  bg_remove: "Recorte do fundo",
  shape_hy3d: "Forma 3D",
  postprocess: "Ajuste da malha",
  texture_hy3d: "Pintura (textura)",
  texture_pbr: "Textura PBR 3D",
  texture_faces: "Pintura por face",
  rig_blender: "Esqueleto",
  retopo_blender: "Retopologia quad",
  pixal3d_gen: "Forma e cor",
  pixal3d_export: "Malha e textura",
};

/** The models behind each step, for the technical details. */
export const WORKER_ENGINES: Record<string, string> = {
  ai_image: "API de imagem",
  bg_remove: "BiRefNet",
  shape_hy3d: "Hunyuan3D-2mini",
  postprocess: "trimesh + pymeshlab",
  texture_hy3d: "Hunyuan3D-Paint + projeção da imagem",
  texture_pbr: "TRELLIS.2 / Pixal3D PBR",
  texture_faces: "API de imagem, um lado por vez",
  rig_blender: "Blender",
  retopo_blender: "Blender (QuadriFlow + Cycles)",
  pixal3d_gen: "Pixal3D",
  pixal3d_export: "Pixal3D (o-voxel)",
};

/** First-run setup (backend/app/setup.py). */
export interface SetupCheck {
  id: string;
  label: string;
  ok: boolean;
  required: boolean;
  detail: string;
  fix: string;
}

export interface PackModel {
  id: string;
  label: string;
  role: string;
  size_gb: number;
  license: string;
  installed: boolean;
}

export interface ModelPack {
  id: "lite" | "standard" | "high";
  label: string;
  summary: string;
  hardware: string;
  tested: boolean;
  min_vram_mb: number;
  min_ram_mb: number;
  notes: string[];
  models: PackModel[];
  size_gb: number;
  missing_gb: number;
  installed: boolean;
}

export interface DownloadState {
  status: "idle" | "running" | "done" | "error" | "cancelled";
  pack?: string;
  done_bytes?: number;
  total_bytes?: number;
  file?: string | null;
  index?: number;
  count?: number;
  msg?: string | null;
}

export interface SetupStatus {
  done: boolean;
  ready: boolean;
  pack: string;
  pack_chosen: boolean;
  recommended: string;
  hardware: {
    gpu: string | null;
    vram_total_mb: number | null;
    ram_total_mb: number;
    disk_free_gb: number;
    cpu: string;
  };
  checks: SetupCheck[];
  packs: ModelPack[];
  download: DownloadState;
}
