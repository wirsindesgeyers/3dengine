import { Bounds, Center, Environment, Grid, Lightformer, OrbitControls, useBounds, useGLTF } from "@react-three/drei";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { Suspense, useEffect, useMemo, useRef, useState, type MutableRefObject } from "react";
import * as THREE from "three";
import { clone as cloneSkinned } from "three/examples/jsm/utils/SkeletonUtils.js";
import { cancelJob, diffModels, inputUrl, isRigged, retryJob, runJobAction, uploadThumb } from "../../lib/api";
import { estimates, fmtEta } from "../../lib/eta";
import { useStore } from "../../lib/store";
import { WORKER_LABELS, type Backdrop, type DiffReport, type Job, type ViewMode } from "../../lib/types";
import { clipsOf } from "../../lib/clips";
import { IconBone, IconBrush, IconCube, IconFrame, IconImage, IconSliders, IconSpark } from "../../ui/icons";
import { useDismiss } from "../../ui/useDismiss";
import { Seg, Toggle } from "../projects/ProjectDialog";
import AnimBar from "./AnimBar";
import { playhead, useAnim } from "./anim";
import { DetailsButton, ExportMenu } from "./Details";
import JointInspector from "./JointInspector";
import { buildPbrInspectorMaterial, type PbrChannel } from "./pbrInspector";

const MODES: { value: ViewMode; label: string; title: string }[] = [
  { value: "shaded", label: "Textura", title: "Cores e iluminação PBR do modelo" },
  { value: "clay", label: "Clay", title: "Só a forma, em argila" },
  { value: "wireframe", label: "Wire", title: "Malha de triângulos / quads" },
  { value: "normals", label: "Normais", title: "Direção das superfícies" },
];

const PBR_CHANNELS: { value: PbrChannel; label: string; title: string }[] = [
  { value: "albedo", label: "Albedo", title: "Cor base pura (sem luz/sombra)" },
  { value: "ao", label: "AO", title: "Oclusão ambiente (canal R do ORM)" },
  { value: "roughness", label: "Roughness", title: "Rugosidade (canal G do ORM)" },
  { value: "metallic", label: "Metallic", title: "Metalicidade (canal B do ORM)" },
];

const BACKDROPS: Record<Backdrop, { bg: string; cell: string; section: string; label: string }> = {
  dark: { bg: "#111112", cell: "#1f1f21", section: "#2e2e31", label: "Escuro" },
  neutral: { bg: "#3a3a3c", cell: "#4a4a4d", section: "#5c5c60", label: "Cinza" },
  light: { bg: "#ebebe8", cell: "#d7d7d3", section: "#bdbdb8", label: "Claro" },
};

type LightPreset = "studio" | "warm" | "cool" | "drama";
const LIGHT_PRESETS: Record<LightPreset, { label: string; hemi: [string, string, number]; key: [string, number, [number, number, number]]; rim: [string, number] }> = {
  studio: { label: "Estúdio", hemi: ["#e4e9ff", "#1a1b1f", 0.5], key: ["#ffffff", 1.4, [3, 5, 4]], rim: ["#ffffff", 0.45] },
  warm: { label: "Quente", hemi: ["#ffe6c2", "#2b1d12", 0.6], key: ["#ffd9a3", 1.8, [4, 4, 3]], rim: ["#9bc1ff", 0.5] },
  cool: { label: "Frio", hemi: ["#b7d0ff", "#101420", 0.45], key: ["#cfe2ff", 1.5, [-3, 5, 4]], rim: ["#ffd2a6", 0.35] },
  drama: { label: "Contraste", hemi: ["#7c86a1", "#0c0c0f", 0.2], key: ["#fff4e0", 2.4, [4, 3.5, 2]], rim: ["#6ea8ff", 0.9] },
};
const LIGHT_ORDER: LightPreset[] = ["studio", "warm", "cool", "drama"];

type Capture = MutableRefObject<(() => string | null) | null>;

const thumbsSent = new Set<string>();

/** First time a finished model is shown as itself (texture view, rest pose), its picture becomes
 *  the gallery thumbnail: center square of the canvas, 256 px JPEG. */
function sendThumb(capture: Capture) {
  const s = useStore.getState();
  const job = s.selectedId ? s.jobs[s.selectedId] : null;
  if (!job || job.status !== "done" || job.result?.thumb_url || thumbsSent.has(job.id)) return;
  if (s.viewMode !== "shaded" || s.clip || s.showSkeleton) return;
  const data = capture.current?.();
  if (!data) return;
  thumbsSent.add(job.id);
  const img = new Image();
  img.onload = () => {
    const side = Math.min(img.width, img.height) * 0.92;
    const c = document.createElement("canvas");
    c.width = c.height = 256;
    c.getContext("2d")?.drawImage(img, (img.width - side) / 2, (img.height - side) / 2, side, side, 0, 0, 256, 256);
    c.toBlob((b) => b && uploadThumb(job.id, b).catch(() => thumbsSent.delete(job.id)), "image/jpeg", 0.85);
  };
  img.src = data;
}

export default function Viewport() {
  const job = useStore((s) => (s.selectedId ? s.jobs[s.selectedId] : null));
  const allJobs = useStore((s) => s.jobs);
  const viewMode = useStore((s) => s.viewMode);
  const setViewMode = useStore((s) => s.setViewMode);
  const backdrop = useStore((s) => s.backdrop);
  const setBackdrop = useStore((s) => s.setBackdrop);
  const showGrid = useStore((s) => s.showGrid);
  const toggleGrid = useStore((s) => s.toggleGrid);
  const showSkeleton = useStore((s) => s.showSkeleton);
  const clip = useStore((s) => s.clip);
  const pauseDuringJobs = useStore((s) => s.pauseDuringJobs);
  const modelLoading = useStore((s) => s.modelLoading);
  const gpuBusy = useStore((s) => !!s.telemetry?.worker || Object.values(s.jobs).some((j) => j.status === "running"));

  const url = job?.status === "done" ? job.result?.model_url ?? null : null;
  const source = job && inputUrl(job);
  const clips = useMemo(() => clipsOf(job?.result?.metrics), [job?.result?.metrics]);
  const rigged = !!job && isRigged(job);
  const [fitKey, setFitKey] = useState(0);
  const [showSource, setShowSource] = useState(true);
  const [viewMenuOpen, setViewMenuOpen] = useState(false);
  const [compareId, setCompareId] = useState<string | null>(null);
  const [compareOpen, setCompareOpen] = useState(false);
  const [diff, setDiff] = useState<DiffReport | null>(null);
  const [jointsOpen, setJointsOpen] = useState(false);
  const [showScale, setShowScale] = useState(false);
  const [showSockets, setShowSockets] = useState(false);
  const [light, setLight] = useState<LightPreset>("studio");
  const viewMenuRef = useRef<HTMLDivElement>(null);
  const cmpRef = useRef<HTMLDivElement>(null);
  useDismiss(viewMenuRef, viewMenuOpen, () => setViewMenuOpen(false));
  useDismiss(cmpRef, compareOpen, () => setCompareOpen(false));
  const activePbr = PBR_CHANNELS.find((c) => c.value === viewMode) ?? null;
  const viewCustomized = !!activePbr || light !== "studio" || showScale || showSockets || jointsOpen;
  const comparable = useMemo(
    () =>
      Object.values(allJobs)
        .filter((j) => j.status === "done" && j.id !== job?.id && j.result?.model_url)
        .sort((a, b) => (b.created_at ?? 0) - (a.created_at ?? 0))
        .slice(0, 20),
    [allJobs, job?.id],
  );
  const compareJob = compareId && allJobs[compareId]?.status === "done" && compareId !== job?.id ? allJobs[compareId] : null;
  const compareUrl = compareJob?.result?.model_url ?? null;
  useEffect(() => {
    if (compareId && compareId === job?.id) setCompareId(null);
  }, [compareId, job?.id]);
  useEffect(() => {
    if (!job?.id || !compareJob?.id) {
      setDiff(null);
      return;
    }
    let alive = true;
    diffModels(compareJob.id, job.id)
      .then((d) => alive && setDiff(d))
      .catch(() => alive && setDiff(null));
    return () => {
      alive = false;
    };
  }, [job?.id, compareJob?.id]);
  const hasSockets = Array.isArray(job?.result?.metrics?.sockets) && (job?.result?.metrics?.sockets?.length ?? 0) > 0;

  // --- GPU yield: snapshot the canvas, then unmount it (frees the WebGL context + its VRAM) ---
  const [override, setOverride] = useState(false);
  const [paused, setPaused] = useState(false);
  const [snapshot, setSnapshot] = useState<string | null>(null);
  const capture: Capture = useRef(null);
  const wantPause = !!url && pauseDuringJobs && gpuBusy && !override;

  useEffect(() => {
    if (wantPause && !paused) {
      setSnapshot(capture.current?.() ?? null);
      setPaused(true);
    } else if (!wantPause && paused) {
      setPaused(false);
    }
  }, [wantPause, paused]);
  useEffect(() => {
    if (!gpuBusy) setOverride(false);
  }, [gpuBusy]);

  // F frames the model, Esc closes open viewport popovers
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).closest("input, textarea, select")) return;
      if (e.key === "f" || e.key === "F") setFitKey((k) => k + 1);
      else if (e.key === "Escape") {
        setViewMenuOpen(false);
        setCompareOpen(false);
        setJointsOpen(false);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const bd = BACKDROPS[backdrop];

  return (
    <div className={`viewport bd-${backdrop}`}>
      <div className="vp-toolbar">
        {url && <div className="seg glass" role="group" aria-label="Como mostrar o modelo">
          {MODES.map((m) => (
            <button key={m.value} aria-pressed={viewMode === m.value} onClick={() => setViewMode(m.value)} disabled={!url} title={m.title}>
              {m.label}
            </button>
          ))}
        </div>}
        {url && (
          <div className="pbr-wrap" ref={viewMenuRef}>
            <button
              className="btn sm glass vp-view-btn"
              aria-pressed={viewCustomized}
              aria-expanded={viewMenuOpen}
              onClick={() => setViewMenuOpen((o) => !o)}
              title="Canais PBR, ambiente, luz e guias 3D"
            >
              <span>{activePbr ? activePbr.label : "Vista"}</span>
              {viewCustomized && <i className="vp-dot" aria-hidden />}
            </button>
            {viewMenuOpen && (
              <div className="menu vp-view-pop" role="dialog" aria-label="Opções de visualização">
                <div className="vp-sec">
                  <span className="vp-sec-title">Canal PBR</span>
                  <div className="vp-chip-row">
                    <button
                      type="button"
                      className={`chip-btn${viewMode === "shaded" ? " on" : ""}`}
                      onClick={() => setViewMode("shaded")}
                    >
                      Completo
                    </button>
                    {PBR_CHANNELS.map((ch) => (
                      <button
                        key={ch.value}
                        type="button"
                        className={`chip-btn${viewMode === ch.value ? " on" : ""}`}
                        title={ch.title}
                        onClick={() => setViewMode(ch.value)}
                      >
                        {ch.label}
                      </button>
                    ))}
                  </div>
                </div>
                <div className="vp-sec">
                  <span className="vp-sec-title">Ambiente</span>
                  <div className="vp-env-row">
                    <div className="seg" role="group" aria-label="Fundo">
                      {(Object.keys(BACKDROPS) as Backdrop[]).map((b) => (
                        <button key={b} aria-pressed={backdrop === b} onClick={() => setBackdrop(b)} title={`Fundo ${BACKDROPS[b].label.toLowerCase()}`}>
                          <span className={`swatch sw-${b}`} />
                        </button>
                      ))}
                    </div>
                    <div className="vp-chip-row">
                      {LIGHT_ORDER.map((lk) => (
                        <button
                          key={lk}
                          type="button"
                          className={`chip-btn${light === lk ? " on" : ""}`}
                          onClick={() => setLight(lk)}
                        >
                          {LIGHT_PRESETS[lk].label}
                        </button>
                      ))}
                    </div>
                  </div>
                </div>
                <div className="vp-sec">
                  <span className="vp-sec-title">Guias</span>
                  <div className="vp-chip-row">
                    <button type="button" className={`chip-btn${showGrid ? " on" : ""}`} onClick={toggleGrid}>Chão</button>
                    <button type="button" className={`chip-btn${showScale ? " on" : ""}`} onClick={() => setShowScale((v) => !v)} title="Referência de altura humana (1,75 m)">Escala 1,75m</button>
                    {hasSockets && (
                      <button type="button" className={`chip-btn${showSockets ? " on" : ""}`} onClick={() => setShowSockets((v) => !v)}>Sockets</button>
                    )}
                    {rigged && (
                      <button
                        type="button"
                        className={`chip-btn${jointsOpen ? " on" : ""}`}
                        onClick={() => {
                          setJointsOpen((v) => !v);
                          setViewMenuOpen(false);
                        }}
                      >
                        Juntas (u,v,uy)
                      </button>
                    )}
                  </div>
                </div>
              </div>
            )}
          </div>
        )}
        <div className="spacer" />
        {url && comparable.length > 0 && (
          <div className="cmp-wrap" ref={cmpRef}>
            <button
              className="btn sm glass"
              aria-pressed={!!compareUrl}
              aria-expanded={compareOpen}
              onClick={() => (compareUrl ? setCompareId(null) : setCompareOpen((o) => !o))}
              title={compareUrl ? "Sair da comparação lado a lado" : "Comparar lado a lado com outro modelo"}
            >
              {compareUrl ? "Fechar comparação" : "Comparar"}
            </button>
            {compareOpen && !compareUrl && (
              <div className="menu cmp-menu" role="menu" aria-label="Escolher modelo para comparar">
                {comparable.map((c) => (
                  <button
                    key={c.id}
                    role="menuitem"
                    onClick={() => {
                      setCompareId(c.id);
                      setCompareOpen(false);
                      setFitKey((k) => k + 1);
                    }}
                  >
                    <b>{c.title || c.id}</b>
                    <span className="hint num">{c.id.slice(0, 8)}</span>
                  </button>
                ))}
              </div>
            )}
          </div>
        )}
        {url && (
          <button className="icon-btn glass" onClick={() => setFitKey((k) => k + 1)} disabled={paused} title="Enquadrar  F" aria-label="Enquadrar o modelo">
            <IconFrame />
          </button>
        )}
        {url && job && <DetailsButton job={job} />}
        {url && job && <ExportMenu job={job} />}
      </div>

      {!url ? (
        <EmptyOrProgress job={job} />
      ) : paused ? (
        <>
          {snapshot && <img className="vp-snapshot" src={snapshot} alt="Última imagem do modelo" />}
          <div className="vp-paused glass" role="status">
            <span>3D pausado para liberar a placa de vídeo</span>
            <button className="btn sm" onClick={() => setOverride(true)}>Mostrar mesmo assim</button>
          </div>
        </>
      ) : (
        <Canvas
          frameloop="demand"
          dpr={[1, 2]}
          camera={{ position: [1.1, 1.3, 3.6], fov: 35, near: 0.01, far: 200 }}
          gl={{ antialias: true, powerPreference: "default", toneMapping: THREE.NeutralToneMapping, toneMappingExposure: 1.15 }}
        >
          <CaptureBridge target={capture} />
          <color attach="background" args={[bd.bg]} />
          <hemisphereLight args={LIGHT_PRESETS[light].hemi} />
          <directionalLight position={LIGHT_PRESETS[light].key[2]} color={LIGHT_PRESETS[light].key[0]} intensity={LIGHT_PRESETS[light].key[1]} />
          <directionalLight position={[-4, 2.5, -3]} color={LIGHT_PRESETS[light].rim[0]} intensity={LIGHT_PRESETS[light].rim[1]} />
          <Environment resolution={128}>
            <Lightformer form="rect" intensity={2} position={[2, 3, 3]} scale={[4, 2, 1]} />
            <Lightformer form="rect" intensity={0.8} position={[-3, 1, -2]} scale={[3, 3, 1]} />
            <Lightformer form="ring" intensity={0.6} position={[0, 4, -4]} scale={2} />
          </Environment>
          <Suspense fallback={<LoadingSignal />}>
            <Bounds key={`${url}-${compareUrl ?? ""}-${fitKey}`} fit clip observe margin={1.25}>
              {compareUrl ? (
                <group>
                  <group position={[-0.95, 0, 0]}>
                    <Center top>
                      <Model url={url} mode={viewMode} clip={clip} skeleton={showSkeleton} sockets={showSockets ? job?.result?.metrics?.sockets : undefined} onReady={() => sendThumb(capture)} />
                    </Center>
                  </group>
                  <group position={[0.95, 0, 0]}>
                    <Center top>
                      <Model url={compareUrl} mode={viewMode} clip={clip} skeleton={showSkeleton} />
                    </Center>
                  </group>
                </group>
              ) : (
                <Center top>
                  <Model url={url} mode={viewMode} clip={clip} skeleton={showSkeleton} sockets={showSockets ? job?.result?.metrics?.sockets : undefined} onReady={() => sendThumb(capture)} />
                </Center>
              )}
            </Bounds>
          </Suspense>
          {showScale && <HumanScaleRef />}
          {showGrid && (
            <Grid infiniteGrid cellSize={0.1} sectionSize={0.5} cellColor={bd.cell} sectionColor={bd.section} fadeDistance={12} fadeStrength={1.5} />
          )}
          <OrbitControls makeDefault enableDamping dampingFactor={0.12} />
        </Canvas>
      )}

      {url && !paused && modelLoading && <div className="vp-empty"><span className="vp-loading-text">Carregando modelo…</span></div>}

      {url && compareJob && job && !paused && (
        <div className="cmp-dock" aria-live="polite">
          {diff && <DiffHud diff={diff} />}
          <div className="cmp-labels" aria-hidden>
            <span className="glass">Esq. {job.title || job.id.slice(0, 8)}</span>
            <span className="glass">Dir. {compareJob.title || compareJob.id.slice(0, 8)}</span>
          </div>
        </div>
      )}

      {url && !paused && job && rigged && jointsOpen && (
        <JointInspector jobId={job.id} onClose={() => setJointsOpen(false)} />
      )}

      {url && !paused && (rigged || clips.length > 0) && <AnimBar clips={clips} jobId={job?.id} />}

      {url && !paused && job && <ActionDock job={job} />}

      {url && source && (
        <button className={`vp-source glass${showSource ? "" : " mini"}`} onClick={() => setShowSource((v) => !v)} title={showSource ? "Esconder imagem de referência" : "Mostrar imagem de referência"}>
          <img src={source} alt="Imagem de referência" />
        </button>
      )}

    </div>
  );
}

function EmptyOrProgress({ job }: { job: Job | null }) {
  const jobs = useStore((s) => s.jobs);
  const showToast = useStore((s) => s.showToast);
  const act = (fn: (id: string) => Promise<unknown>) => job && fn(job.id).catch((e) => showToast((e as Error).message));
  if (!job) {
    return (
      <div className="vp-empty">
        <div className="vp-welcome">
          <div className="vp-start-grid">
            <button className="vp-start" onClick={() => window.dispatchEvent(new Event("pick-files"))}>
              <IconImage size={22} />
              <b>Subir imagem ou malha</b>
              <span>PNG, JPG, WebP ou GLB/OBJ/STL (ou arraste aqui)</span>
            </button>
            <button className="vp-start" onClick={() => document.getElementById("composer-input")?.focus()}>
              <IconBrush size={22} />
              <b>Descrever em texto</b>
              <span>Peça no chat ao lado: personagem, prop ou galinha low-poly</span>
            </button>
          </div>
          <p className="hint">Depois de gerar, gire em 3D, anime e exporte pronto para Roblox, Godot, Unity ou Unreal.</p>
        </div>
      </div>
    );
  }
  const p = job.progress;
  const src = inputUrl(job);
  if (job.status === "running" || job.status === "queued") {
    const e = fmtEta(estimates(jobs)[job.id]);
    return (
      <div className="vp-empty">
        <div className="vp-progress">
          {src && <img src={src} alt="" />}
          <b>{job.status === "queued" ? "Na fila" : p ? p.label : "Começando…"}</b>
          <span className="hint">
            {job.status === "running" && p ? `Etapa ${p.stage_index + 1} de ${p.stage_count}` : "Começa assim que a anterior terminar"}
            {e ? ` · ${job.status === "queued" ? "pronto em" : "faltam"} ${e}` : ""}
          </span>
          <div className="progress" aria-label="Progresso" role="progressbar" aria-valuenow={Math.round(p?.overall ?? 0)} aria-valuemin={0} aria-valuemax={100}>
            <i style={{ transform: `scaleX(${(p?.overall ?? 0) / 100})` }} />
          </div>
          <button className="btn ghost sm" onClick={() => act(cancelJob)}>Cancelar</button>
        </div>
      </div>
    );
  }
  return (
    <div className="vp-empty">
      <div className="vp-progress">
        <b>{job.status === "failed" ? "Não deu certo" : "Cancelado"}</b>
        {job.error && <span className="err">{humanError(job.error)}</span>}
        {job.error?.startsWith("Faltam modelos") && (
          <button className="btn accent sm" onClick={() => useStore.getState().setSetupOpen(true)}>Baixar modelos</button>
        )}
        <button className="btn sm" onClick={() => act(retryJob)}>Tentar de novo</button>
      </div>
    </div>
  );
}

function humanError(e: string) {
  for (const [k, v] of Object.entries(WORKER_LABELS)) e = e.replaceAll(k, v);
  return e;
}

/** Inside the canvas Suspense: flags the DOM overlay while the GLB downloads (no DOM nodes here). */
function LoadingSignal() {
  const setLoading = useStore((s) => s.setModelLoading);
  useEffect(() => {
    setLoading(true);
    return () => setLoading(false);
  }, [setLoading]);
  return null;
}

function CaptureBridge({ target }: { target: Capture }) {
  const { gl, scene, camera } = useThree();
  useEffect(() => {
    target.current = () => {
      gl.render(scene, camera); // render + read in the same tick: no preserveDrawingBuffer needed
      return gl.domElement.toDataURL("image/png");
    };
    return () => {
      target.current = null;
    };
  }, [gl, scene, camera, target]);
  return null;
}

function Model({
  url,
  mode,
  clip,
  skeleton,
  sockets,
  onReady,
}: {
  url: string;
  mode: ViewMode;
  clip: string | null;
  skeleton: boolean;
  sockets?: { name: string; bone: string; pos?: number[] }[];
  onReady?: () => void;
}) {
  const { scene, animations } = useGLTF(url);
  // SkeletonUtils.clone keeps skinned meshes bound to their own bones
  const root = useMemo(() => cloneSkinned(scene), [scene]);
  const invalidate = useThree((s) => s.invalidate);
  const mixer = useMemo(() => new THREE.AnimationMixer(root), [root]);
  const materials = useMemo(
    () => ({
      clay: new THREE.MeshStandardMaterial({ color: "#c9c2b6", roughness: 0.85, metalness: 0 }),
      wireframe: new THREE.MeshBasicMaterial({ color: "#b9b9b3", wireframe: true }),
      normals: new THREE.MeshNormalMaterial(),
      fallback: new THREE.MeshStandardMaterial({ color: "#b8bcc6", roughness: 0.5, metalness: 0.05 }),
    }),
    [],
  );
  useEffect(() => () => Object.values(materials).forEach((m) => m.dispose()), [materials]);

  // fit again once the model is really in the scene (Center may move it after the first fit)
  const bounds = useBounds();
  const ready = useRef(onReady);
  ready.current = onReady;
  useEffect(() => {
    const t = window.setTimeout(() => bounds.refresh().clip().fit(), 60);
    const shot = window.setTimeout(() => ready.current?.(), 1500); // after the fit animation settles
    return () => {
      window.clearTimeout(t);
      window.clearTimeout(shot);
    };
  }, [root, bounds]);

  useEffect(() => {
    const disposables: { mats: THREE.Material[]; texs: THREE.Texture[] } = { mats: [], texs: [] };
    const isPbr = mode === "albedo" || mode === "ao" || mode === "roughness" || mode === "metallic";
    root.traverse((o) => {
      const mesh = o as THREE.Mesh;
      if (!mesh.isMesh) return;
      if (!mesh.userData.original) mesh.userData.original = mesh.material;
      const original = mesh.userData.original as THREE.Material;
      if (mode === "shaded") {
        mesh.material = hasLook(original) ? original : materials.fallback;
      } else if (isPbr) {
        const built = buildPbrInspectorMaterial(original, mode);
        mesh.material = built.material;
        disposables.mats.push(built.material);
        disposables.texs.push(...built.extraTextures);
      } else {
        mesh.material = materials[mode];
      }
    });
    invalidate();
    return () => {
      disposables.mats.forEach((m) => m.dispose());
      disposables.texs.forEach((t) => t.dispose());
    };
  }, [root, mode, materials, invalidate]);

  // animation: play the chosen clip, rest pose otherwise. Pause, speed, loop and seeking come
  // from the player bar (useAnim); the playhead is shared outside React.
  const playing = useAnim((s) => s.playing);
  const speed = useAnim((s) => s.speed);
  const loop = useAnim((s) => s.loop);
  const action = useRef<THREE.AnimationAction | null>(null);
  useEffect(() => {
    mixer.stopAllAction();
    action.current = null;
    const a = clip ? animations.find((x) => x.name === clip) : null;
    if (a) {
      const act = mixer.clipAction(a);
      act.reset();
      act.clampWhenFinished = true;
      act.setLoop(useAnim.getState().loop ? THREE.LoopRepeat : THREE.LoopOnce, Infinity);
      act.play();
      mixer.update(0);
      action.current = act;
      playhead.duration = a.duration;
    } else {
      root.traverse((o) => (o as THREE.SkinnedMesh).isSkinnedMesh && (o as THREE.SkinnedMesh).skeleton.pose());
      playhead.duration = 0;
    }
    playhead.time = 0;
    playhead.seek = (t) => {
      const act = action.current;
      if (!act) return;
      act.enabled = true;
      act.paused = false;
      act.time = Math.min(Math.max(t, 0), act.getClip().duration);
      mixer.update(0);
      playhead.time = act.time;
      invalidate();
    };
    invalidate();
    return () => {
      playhead.seek = null;
    };
  }, [clip, animations, mixer, root, invalidate]);
  useEffect(() => {
    action.current?.setLoop(loop ? THREE.LoopRepeat : THREE.LoopOnce, Infinity);
  }, [loop]);
  useEffect(() => {
    const act = action.current;
    if (playing && act && (act.paused || !act.enabled)) {
      act.enabled = true; // a one-shot that ended: play it again from the top
      act.paused = false;
      if (act.time >= act.getClip().duration - 1e-3) act.time = 0;
    }
    invalidate();
  }, [playing, invalidate]);
  useFrame((_, dt) => {
    const act = action.current;
    if (!act || !playing) return;
    mixer.update(Math.min(dt, 0.1) * speed);
    playhead.time = act.time;
    if (act.paused) useAnim.getState().setPlaying(false); // a one-shot reached its end pose
    invalidate(); // frameloop="demand": keep frames coming only while a clip plays
  });

  // the helper draws in world space (it copies root.matrixWorld), so it lives at the scene root
  const sceneRoot = useThree((s) => s.scene);
  useEffect(() => {
    if (!skeleton) return;
    const h = new THREE.SkeletonHelper(root);
    const mat = h.material as THREE.LineBasicMaterial;
    mat.depthTest = false;
    mat.color = new THREE.Color("#ffb454");
    h.renderOrder = 10;
    sceneRoot.add(h);
    invalidate();
    return () => {
      sceneRoot.remove(h);
      h.dispose();
      invalidate();
    };
  }, [skeleton, root, sceneRoot, invalidate]);

  // socket gizmos: bright colored spheres attached to the corresponding bone so attachment points are visible
  useEffect(() => {
    if (!sockets || sockets.length === 0) return;
    const markers: THREE.Mesh[] = [];
    const geo = new THREE.SphereGeometry(0.035, 12, 12);
    const mat = new THREE.MeshBasicMaterial({ color: "#34d399", depthTest: false, transparent: true, opacity: 0.9 });
    root.traverse((o) => {
      const hit = sockets.find((s) => s.bone === o.name || s.name === o.name);
      if (!hit) return;
      const m = new THREE.Mesh(geo, mat);
      m.renderOrder = 15;
      o.add(m);
      markers.push(m);
    });
    invalidate();
    return () => {
      markers.forEach((m) => m.parent?.remove(m));
      geo.dispose();
      mat.dispose();
      invalidate();
    };
  }, [sockets, root, invalidate]);

  return <primitive object={root} />;
}

/** Translucent 1.75 m human silhouette placed beside the model for instant scale checking. */
function HumanScaleRef() {
  return (
    <group position={[1.15, 0, 0]} aria-hidden>
      <mesh position={[0, 0.8, 0]}>
        <capsuleGeometry args={[0.19, 1.0, 6, 12]} />
        <meshBasicMaterial color="#60a5fa" transparent opacity={0.18} depthWrite={false} />
      </mesh>
      <mesh position={[0, 1.62, 0]}>
        <sphereGeometry args={[0.13, 12, 12]} />
        <meshBasicMaterial color="#60a5fa" transparent opacity={0.24} depthWrite={false} />
      </mesh>
    </group>
  );
}

const DIFF_LABELS: [string, string, boolean][] = [
  ["tris", "Tris", true],
  ["vram_est_mb", "VRAM MB", true],
  ["metallic_mean", "Met.", false],
  ["roughness_mean", "Rgh.", false],
  ["ao_mean", "AO", false],
  ["stretch_max", "Stretch", true],
  ["torn_pct", "Rasgo%", true],
  ["foot_slide_h", "Slide", true],
];

function DiffHud({ diff }: { diff: DiffReport }) {
  const rows = DIFF_LABELS.filter(([k]) => diff.deltas[k] && Math.abs(diff.deltas[k].delta) > 1e-4);
  if (!rows.length && !diff.clips_added.length && !diff.clips_removed.length) return null;
  return (
    <div className="diff-hud glass" role="status" aria-label="Diferenças entre modelos">
      {rows.map(([key, label, lowerGood]) => {
        const d = diff.deltas[key];
        const cls = Math.abs(d.delta) < 1e-3 ? "" : (lowerGood ? d.delta < 0 : d.delta > 0) ? "good" : "bad";
        const sign = d.delta > 0 ? "+" : "";
        const val = Number.isInteger(d.delta) ? d.delta : d.delta.toFixed(2);
        return (
          <span key={key} className={`diff-pill ${cls}`} title={`${d.before} → ${d.after}`}>
            {label} <b className="num">{sign}{val}</b>
          </span>
        );
      })}
      {diff.clips_added.length > 0 && (
        <span className="diff-pill good" title={diff.clips_added.join(", ")}>+{diff.clips_added.length} clips</span>
      )}
      {diff.clips_removed.length > 0 && (
        <span className="diff-pill bad" title={diff.clips_removed.join(", ")}>-{diff.clips_removed.length} clips</span>
      )}
    </div>
  );
}

/** Untextured glTF exports come with a flat white default; prefer our neutral PBR then. */
function hasLook(m: THREE.Material): boolean {
  const s = m as THREE.MeshStandardMaterial;
  if (s.map || s.vertexColors) return true;
  return !!s.color && s.color.getHex() !== 0xffffff;
}

/** Contextual left-edge action dock on finished 3D models for fast, discoverable edits. */
function ActionDock({ job }: { job: Job }) {
  const select = useStore((s) => s.select);
  const showToast = useStore((s) => s.showToast);
  const rigged = isRigged(job);
  const [pop, setPop] = useState<null | "rig" | "tex" | "style" | "mesh">(null);
  const [busy, setBusy] = useState(false);
  const [rigType, setRigType] = useState<string>(String(job.params.rig_type ?? "auto"));
  const [aiRig, setAiRig] = useState(true);
  const [texDesc, setTexDesc] = useState("");
  const [tris, setTris] = useState<number>(Number(job.params.target_tris ?? 5000) || 5000);
  const [flat, setFlat] = useState<boolean>(!!job.params.flat);
  const ref = useRef<HTMLDivElement>(null);
  useDismiss(ref, pop !== null, () => setPop(null));
  const p3d = job.params.engine === "pixal3d"; // shape and colour come out together: no repaint
  const pixal3d = useStore((s) => !!s.settings?.status.pixal3d?.available);

  useEffect(() => {
    setRigType(String(job.params.rig_type ?? "auto"));
    setTris(Number(job.params.target_tris ?? 5000) || 5000);
    setFlat(!!job.params.flat);
    setPop(null);
  }, [job.id, job.params.rig_type, job.params.target_tris, job.params.flat]);

  const fire = async (action: string, body: Record<string, unknown> = {}) => {
    setBusy(true);
    setPop(null);
    try {
      const next = await runJobAction(job.id, action, body);
      select(next.id);
    } catch (e) {
      showToast((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="vp-dock" ref={ref}>
      <div className="dock-bar glass" role="toolbar" aria-label="Ações rápidas do modelo">
        <button className="dock-btn" disabled={busy} onClick={() => fire("clean")} title="Apagar pedaços soltos flutuando">
          <IconSpark size={15} />
          <span>Limpar</span>
        </button>
        <button className="dock-btn" disabled={busy} aria-expanded={pop === "rig"} onClick={() => setPop(pop === "rig" ? null : "rig")} title={rigged ? "Refazer esqueleto e animações" : "Criar esqueleto automático"}>
          <IconBone size={15} />
          <span>{rigged ? "Refazer rig" : "Esqueleto"}</span>
        </button>
        <button className="dock-btn" disabled={busy} aria-expanded={pop === "tex"} onClick={() => setPop(pop === "tex" ? null : "tex")} title={p3d ? "Gerar outra versão" : "Repintar textura na mesma malha"}>
          <IconBrush size={15} />
          <span>{p3d ? "Versões" : "Repintar"}</span>
        </button>
        <button className="dock-btn" disabled={busy} aria-expanded={pop === "style"} onClick={() => setPop(pop === "style" ? null : "style")} title="Aplicar visual retrô PSX ou Pixel">
          <IconCube size={15} />
          <span>Retrô</span>
        </button>
        <button className="dock-btn" disabled={busy} aria-expanded={pop === "mesh"} onClick={() => setPop(pop === "mesh" ? null : "mesh")} title="Ajustar triângulos e facetamento">
          <IconSliders size={15} />
          <span>Malha</span>
        </button>
      </div>

      {pop === "rig" && (
        <div className="menu dock-pop" role="dialog" aria-label="Esqueleto automático">
          <b className="dock-title">{rigged ? "Refazer esqueleto" : "Criar esqueleto"}</b>
          <span className="hint">Escolha o formato do corpo ou deixe no Auto.</span>
          <Seg
            value={rigType}
            options={[
              { value: "auto", label: "Auto" },
              { value: "humanoid", label: "Humanoide" },
              { value: "bird", label: "Ave" },
              { value: "quadruped", label: "4 patas" },
              { value: "serpent", label: "Sem patas (cobra)" },
              { value: "floating", label: "Flutuante" },
              { value: "winged_humanoid", label: "Alado" },
              { value: "arachnid", label: "Aracnídeo" },
            ]}
            onChange={(v) => setRigType(v)}
          />
          <Toggle checked={aiRig} onChange={setAiRig} label="Usar IA de Visão" hint="Refina asas, ombros e bonés" />
          <button className="btn accent sm" disabled={busy} onClick={() => fire("rig", { rig_type: rigType, ai_rig: aiRig, animations: true })}>
            {rigged ? "Refazer agora" : "Gerar esqueleto"}
          </button>
        </div>
      )}

      {pop === "tex" && p3d && (
        <div className="menu dock-pop" role="dialog" aria-label="Outra versão">
          <b className="dock-title">Outra versão</b>
          <span className="hint">O Pixal3D gera forma e cor juntas, sem repintura.</span>
          <div className="dock-row">
            <button className="btn accent sm" disabled={busy} onClick={() => fire("variation")}>Nova semente</button>
            <button className="btn sm" disabled={busy} onClick={() => fire("variation", { engine: "hunyuan" })}>No motor padrão</button>
          </div>
        </div>
      )}

      {pop === "tex" && !p3d && (
        <div className="menu dock-pop" role="dialog" aria-label="Repintar textura">
          <b className="dock-title">Repintar textura</b>
          <input className="input" placeholder="ex.: cores mais vivas, rosto nítido" value={texDesc} onChange={(e) => setTexDesc(e.target.value)} />
          <div className="dock-row">
            <button className="btn accent sm" disabled={busy} onClick={() => fire("retexture", texDesc.trim() ? { description: texDesc.trim() } : {})}>
              Repintar agora
            </button>
            <button className="btn sm" disabled={busy} onClick={() => fire("retexture", job.params?.paint === "faces" ? { sheet_paint: true } : { ai_back: true })}>
              {job.params?.paint === "faces" ? "Pintar por folha (1x)" : "Com costas IA"}
            </button>
          </div>
          {pixal3d && job.params?.paint !== "faces" && (
            <button className="btn sm ghost" disabled={busy} onClick={() => fire("variation", { engine: "pixal3d" })}
              title="Refaz forma e cor a partir da mesma imagem (3–8 min)">
              Gerar de novo com Pixal3D
            </button>
          )}
        </div>
      )}

      {pop === "style" && (
        <div className="menu dock-pop" role="dialog" aria-label="Estilo retrô">
          <b className="dock-title">Estilo retrô da textura</b>
          <div className="dock-grid">
            <button className="btn sm" onClick={() => fire("stylize", { preset: "psx" })}>PSX (PS1)</button>
            <button className="btn sm" onClick={() => fire("stylize", { preset: "pixel" })}>Pixel art</button>
            <button className="btn sm" onClick={() => fire("stylize", { preset: "lowres" })}>Baixa res</button>
            <button className="btn sm ghost" onClick={() => fire("stylize", { preset: "none" })}>Original</button>
          </div>
        </div>
      )}

      {pop === "mesh" && (
        <div className="menu dock-pop" role="dialog" aria-label="Malha e triângulos">
          <b className="dock-title">Otimizar malha</b>
          <Seg
            value={tris}
            options={[
              { value: 3000, label: "3k" },
              { value: 5000, label: "5k" },
              { value: 10000, label: "10k" },
              { value: 20000, label: "20k" },
            ]}
            onChange={setTris}
          />
          <Toggle checked={flat} onChange={setFlat} label="Visual facetado (low poly)" />
          <button className="btn accent sm" disabled={busy} onClick={() => fire("reprocess", { target_tris: tris, flat })}>
            Aplicar na malha
          </button>
        </div>
      )}
    </div>
  );
}
