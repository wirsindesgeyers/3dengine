import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import type { CreateJobOptions } from "../../lib/api";
import { bodyMapUrl } from "../../lib/api";
import { ENGINES, ENGINE_HINT, WEIGHTS, fmtTris, lookLabel } from "../../lib/presets";
import { useStore } from "../../lib/store";
import type { Engine, Job, Paint, Project, TextureStyle } from "../../lib/types";
import BoxPicker, { type Box } from "../../ui/BoxPicker";
import { Disclosure } from "../../ui/Controls";
import { IconArrowUp, IconImage, IconPaperclip, IconSliders, IconTarget, IconX } from "../../ui/icons";
import { useDismiss } from "../../ui/useDismiss";
import { KindPicker, LookPicker, Seg, Toggle } from "../projects/ProjectDialog";

const IMAGE = /\.(png|jpe?g|webp)$/i;
const MESH = /\.(glb|gltf|obj|ply|stl)$/i;
const ACCEPT = ".png,.jpg,.jpeg,.webp,.glb,.gltf,.obj,.ply,.stl";

export interface Attachment {
  file: File;
  url: string | null; // object URL for images
}

/** Per-creation options; they start from the project's defaults. */
export interface CreateOpts {
  kind: string;
  texture_size: 0 | 1024 | 2048;
  target_tris: number;
  octree_resolution: number;
  rig: boolean;
  rig_type: string;
  ai_rig: boolean;
  flat: boolean;
  ai_back: boolean;
  sheet_paint: boolean;
  faithful: boolean;
  remove_bg: "auto" | "always" | "never";
  batch: boolean;
  texture_style: TextureStyle;
  paint: Paint;
  candidates: number;
  silhouette_refine: boolean;
  engine: Engine;
  metallic_max: number | null;
  face_closeup: boolean;
  symmetry_x: boolean;
  style_from: string;
  style_strength: number;
  anim_intensity: number;
}

export const optsOf = (p: Project): CreateOpts => ({
  kind: p.settings.kind,
  texture_size: p.settings.texture_size,
  target_tris: p.settings.target_tris,
  octree_resolution: p.settings.octree_resolution,
  rig: p.settings.rig,
  rig_type: "auto",
  ai_rig: true,
  flat: p.settings.flat,
  ai_back: p.settings.ai_back,
  sheet_paint: true,
  faithful: p.settings.faithful,
  remove_bg: "auto",
  batch: false,
  texture_style: p.settings.texture_style ?? "",
  paint: p.settings.paint ?? "",
  candidates: p.settings.candidates ?? 1,
  silhouette_refine: p.settings.silhouette_refine ?? true,
  engine: p.settings.engine ?? "auto",
  metallic_max: null,
  face_closeup: false,
  symmetry_x: false,
  style_from: "",
  style_strength: 0.75,
  anim_intensity: 1,
});

/** The form fields of POST /api/jobs for one file (or a text prompt when `file` is null). */
export function createOptions(o: CreateOpts, p: Project, file: File | null, extra: Partial<CreateJobOptions>): CreateJobOptions {
  const textured = !(file && MESH.test(file.name)) && o.texture_size > 0;
  return {
    preset: o.kind,
    octree_resolution: o.octree_resolution,
    target_tris: o.target_tris,
    remove_bg: o.remove_bg,
    seed: 1234,
    candidates: !(file && MESH.test(file.name)) ? o.candidates : undefined,
    silhouette_refine: !(file && MESH.test(file.name)) ? o.silhouette_refine : undefined,
    height_m: p.settings.height_m,
    flat: o.flat,
    texture: textured,
    texture_size: o.texture_size || 2048,
    rig: o.rig,
    rig_type: o.rig ? o.rig_type : undefined,
    ai_rig: o.rig ? o.ai_rig : undefined,
    ai_back: textured && o.ai_back,
    sheet_paint: textured && o.paint === "faces" ? o.sheet_paint : undefined,
    reference_colors: textured && !o.faithful ? "delit" : null,
    batch: o.batch,
    style: p.settings.style || undefined,
    texture_style: textured && o.texture_style ? o.texture_style : undefined,
    paint: o.paint || undefined,
    // Pixal3D always paints from one picture: a mesh, an untextured or a per-face creation cannot use it
    engine: o.engine === "pixal3d" && (!textured || o.paint) ? "auto" : o.engine,
    metallic_max: textured && o.metallic_max !== null ? o.metallic_max : undefined,
    face_closeup: textured && o.face_closeup ? true : undefined,
    symmetry_x: textured && o.symmetry_x ? true : undefined,
    style_from: textured && o.style_from ? o.style_from : undefined,
    style_strength: textured && o.style_from ? o.style_strength : undefined,
    anim_intensity: o.rig && Math.abs(o.anim_intensity - 1) > 0.05 ? o.anim_intensity : undefined,
    project_id: p.id,
    ...extra,
  };
}

export interface Outgoing {
  text: string;
  files: Attachment[];
  turnaround?: File | null;
  multiRef?: boolean;
  multiViews?: boolean;
  make34?: boolean;
  focus: Box | null;
  opts: CreateOpts;
  custom: boolean; // options differ from the project's defaults
  region: Box | null;
}

export default function Composer({ project, job, sending, onSend }: {
  project: Project;
  job: Job | null;
  sending: boolean;
  onSend: (m: Outgoing) => Promise<boolean>;
}) {
  const select = useStore((s) => s.select);
  const showToast = useStore((s) => s.showToast);
  const allJobs = useStore((s) => s.jobs);
  const imageAI = useStore((s) => !!s.settings?.status.image);
  const pixal3d = useStore((s) => !!s.settings?.status.pixal3d?.available);
  const styleAnchors = Object.values(allJobs)
    .filter((j) => j.project_id === project.id && j.status === "done" && !!j.result?.maps?.baseColor)
    .sort((a, b) => (b.created_at ?? 0) - (a.created_at ?? 0))
    .slice(0, 20);
  const [text, setText] = useState("");
  const [files, setFiles] = useState<Attachment[]>([]);
  const [multiMode, setMultiMode] = useState<"views" | "refs" | "batch">("views");
  const [make34, setMake34] = useState(false);
  const [turnaround, setTurnaround] = useState<File | null>(null);
  const turnInputRef = useRef<HTMLInputElement>(null);
  const [focus, setFocus] = useState<Box | null>(null);
  const [opts, setOpts] = useState<CreateOpts>(() => optsOf(project));
  const [region, setRegion] = useState<Box | null>(null);
  const [pop, setPop] = useState<null | "opts" | "region" | "focus">(null);
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);
  const areaRef = useRef<HTMLTextAreaElement>(null);
  const popRef = useRef<HTMLDivElement>(null);
  const closePop = useCallback(() => setPop(null), []);
  useDismiss(popRef, pop !== null, closePop);

  // the project's defaults change -> start from them again
  const defaults = optsOf(project);
  const defaultsKey = JSON.stringify(defaults);
  useEffect(() => setOpts(JSON.parse(defaultsKey)), [defaultsKey]);
  const custom = JSON.stringify(opts) !== defaultsKey;

  // a marked body region belongs to the model it was drawn on
  useEffect(() => setRegion(null), [job?.id]);

  const creating = files.length > 0 || !job;
  const map = job && job.status === "done" ? bodyMapUrl(job) : null;

  const attach = useCallback(
    (list: FileList | File[] | null | undefined) => {
      const all = Array.from(list ?? []);
      const ok = all.filter((f) => IMAGE.test(f.name) || MESH.test(f.name));
      if (all.length && !ok.length) return showToast("Formato não suportado. Use PNG, JPG, WebP ou GLB, OBJ, PLY, STL.");
      if (!ok.length) return;
      select(null); // an attachment always starts a new model
      setFiles((prev) => {
        const next = [...prev, ...ok.map((file) => ({ file, url: IMAGE.test(file.name) ? URL.createObjectURL(file) : null }))];
        return next.slice(0, 50);
      });
      areaRef.current?.focus();
    },
    [select, showToast],
  );
  const dropFile = (i: number) =>
    setFiles((prev) => {
      const f = prev[i];
      if (f?.url) URL.revokeObjectURL(f.url);
      if (i === 0) setFocus(null);
      if (prev.length <= 1) setMake34(false);
      return prev.filter((_, k) => k !== i);
    });

  // drop or paste a file anywhere in the workspace
  useEffect(() => {
    const hasFiles = (e: DragEvent) => Array.from(e.dataTransfer?.types ?? []).includes("Files");
    let depth = 0;
    const enter = (e: DragEvent) => hasFiles(e) && (depth++, setDragging(true));
    const over = (e: DragEvent) => hasFiles(e) && e.preventDefault();
    const leave = (e: DragEvent) => {
      if (!hasFiles(e)) return;
      depth = Math.max(0, depth - 1);
      if (!depth) setDragging(false);
    };
    const drop = (e: DragEvent) => {
      depth = 0;
      setDragging(false);
      if (!hasFiles(e)) return;
      e.preventDefault();
      attach(e.dataTransfer?.files);
    };
    const paste = (e: ClipboardEvent) => {
      const fl = e.clipboardData?.files;
      if (!fl?.length) return;
      e.preventDefault();
      attach(fl);
    };
    const external = (e: Event) => attach((e as CustomEvent<File[]>).detail);
    const pick = () => inputRef.current?.click();
    window.addEventListener("dragenter", enter);
    window.addEventListener("dragover", over);
    window.addEventListener("dragleave", leave);
    window.addEventListener("drop", drop);
    window.addEventListener("paste", paste);
    window.addEventListener("attach-files", external);
    window.addEventListener("pick-files", pick);
    return () => {
      window.removeEventListener("dragenter", enter);
      window.removeEventListener("dragover", over);
      window.removeEventListener("dragleave", leave);
      window.removeEventListener("drop", drop);
      window.removeEventListener("paste", paste);
      window.removeEventListener("attach-files", external);
      window.removeEventListener("pick-files", pick);
    };
  }, [attach]);

  // grow with the text, up to a limit
  useLayoutEffect(() => {
    const el = areaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 180)}px`;
  }, [text]);

  const canSend = !sending && (files.length > 0 || text.trim().length > 1);
  const send = async () => {
    if (!canSend) return;
    const sent = text;
    const allImages = files.length > 1 && files.every((f) => !!f.url);
    const multiViews = allImages && files.length <= 16 && (multiMode === "views" || (multiMode === "refs" && (!imageAI || files.length > 4)));
    const multiRef = allImages && files.length <= 4 && multiMode === "refs" && imageAI && sent.trim().length > 0;
    const singleImage34 = files.length === 1 && !!files[0]?.url && !opts.rig && opts.kind !== "character" && opts.paint !== "faces";
    setText(""); // the message shows in the list right away; it comes back here if sending fails
    setPop(null);
    const ok = await onSend({
      text: sent.trim(),
      files,
      turnaround: files.length === 1 ? turnaround : null,
      multiRef,
      multiViews,
      make34: singleImage34 && imageAI && make34,
      focus,
      opts,
      custom,
      region,
    });
    if (!ok) return setText((t) => t || sent);
    files.forEach((f) => f.url && URL.revokeObjectURL(f.url));
    setFiles([]);
    setMake34(false);
    setTurnaround(null);
    setFocus(null);
    setRegion(null);
    setPop(null);
  };

  const placeholder = files.length
    ? "Algo a caprichar? ex.: foca no rosto, quero igual ao desenho"
    : !job
      ? imageAI
        ? "Descreva um modelo, ou anexe uma imagem"
        : "Anexe ou arraste uma imagem para criar um modelo"
      : job.status === "done"
        ? "Peça uma mudança: deixa mais leve, a capa estica quando ele mexe o braço…"
        : "Dá para pedir mudanças quando ficar pronto";

  const summary = [lookLabel(opts), fmtTris(opts.target_tris), opts.rig && "esqueleto", opts.engine === "pixal3d" && "Pixal3D"]
    .filter(Boolean).join(" · ");
  const textured = opts.texture_size > 0;

  return (
    <div className="composer-wrap" ref={popRef}>
      {dragging && (
        <div className="drop-veil" aria-hidden>
          <div>
            <IconImage size={22} />
            <b>Solte para criar um modelo</b>
            <span>Imagem (PNG, JPG, WebP) ou malha (GLB, OBJ, PLY, STL)</span>
          </div>
        </div>
      )}

      {pop === "opts" && (
        <div className="pop opts-pop from-bottom-left" role="dialog" aria-label="Ajustes desta criação">
          <div className="pop-head">
            <b>Ajustes desta criação</b>
            {custom && <button className="link-btn" onClick={() => setOpts(defaults)}>Voltar ao padrão do projeto</button>}
          </div>
          <LookPicker value={opts} onPick={(f) => setOpts({ ...opts, ...f })} />
          <Row label="Tipo">
            <KindPicker value={opts.kind} onPick={(kind, rig) => setOpts({ ...opts, kind, ...(rig === null ? {} : { rig }) })} />
          </Row>
          {pixal3d && textured && opts.paint !== "faces" && (
            <>
              <Row label="Motor">
                <Seg value={opts.engine} options={ENGINES} onChange={(v) => setOpts({ ...opts, engine: v })} />
              </Row>
              <p className="hint">{ENGINE_HINT[opts.engine]}</p>
            </>
          )}
          <div className="toggles">
            <Toggle checked={opts.rig} onChange={(v) => setOpts({ ...opts, rig: v })} label="Esqueleto para animar" />
          </div>
          {opts.rig && (
            <>
              <Row label="Corpo">
                <Seg
                  value={opts.rig_type}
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
                  onChange={(v) => setOpts({ ...opts, rig_type: v })}
                />
              </Row>
              <Row label="Energia">
                <Seg
                  value={opts.anim_intensity}
                  options={[
                    { value: 0.7, label: "Pesado" },
                    { value: 1, label: "Normal" },
                    { value: 1.4, label: "Energético" },
                  ]}
                  onChange={(v) => setOpts({ ...opts, anim_intensity: v })}
                />
              </Row>
              <div className="toggles">
                <Toggle checked={opts.ai_rig} onChange={(v) => setOpts({ ...opts, ai_rig: v })} label="IA de Visão no esqueleto" hint="Ajuda em asas, bonés e proporções" />
              </div>
            </>
          )}
          <Disclosure label="Mais opções">
            <Row label="Peso">
              <Seg value={opts.target_tris} options={WEIGHTS} onChange={(v) => setOpts({ ...opts, target_tris: v })} />
            </Row>
            <Row label="Forma 3D">
              <Seg
                value={opts.candidates}
                options={[
                  { value: 1, label: "1x rápida" },
                  { value: 3, label: "3x melhor" },
                  { value: 4, label: "4x segura" },
                ]}
                onChange={(v) => setOpts({ ...opts, candidates: v })}
              />
            </Row>
            <Row label="Fundo">
              <Seg value={opts.remove_bg} options={[{ value: "auto", label: "Auto" }, { value: "always", label: "Remover" }, { value: "never", label: "Manter" }] as const}
                onChange={(v) => setOpts({ ...opts, remove_bg: v })} />
            </Row>
            <div className="toggles">
              {textured && <Toggle checked={opts.faithful} onChange={(v) => setOpts({ ...opts, faithful: v })} label="Manter as cores da imagem" />}
              {textured && opts.paint === "faces" && (
                <Toggle checked={opts.sheet_paint && imageAI} disabled={!imageAI} onChange={(v) => setOpts({ ...opts, sheet_paint: v })}
                  label="Folha única dos lados (1 chamada)" hint="Gera todos os lados numa folha só e encaixa direto na malha" />
              )}
              {textured && opts.paint !== "faces" && (
                <Toggle checked={opts.ai_back && imageAI} disabled={!imageAI} onChange={(v) => setOpts({ ...opts, ai_back: v })}
                  label="Desenhar as costas com IA" />
              )}
              {textured && opts.paint !== "faces" && files.length === 1 && (
                <div className="opt-row">
                  <span className="opt-label">Turnaround (4 vistas, grátis)</span>
                  <div className="opt-ctl" style={{ display: "flex", gap: 6, alignItems: "center" }}>
                    <button type="button" className="chip-btn" onClick={() => turnInputRef.current?.click()}
                      title="Anexar folha com frente/direita/costas/esquerda para projetar sobre o PBR híbrido sem custo de API">
                      {turnaround ? `✓ ${turnaround.name.slice(0, 14)}` : "Anexar folha"}
                    </button>
                    {turnaround && (
                      <button type="button" className="icon-btn sm" onClick={() => setTurnaround(null)} aria-label="Remover turnaround">
                        <IconX size={11} />
                      </button>
                    )}
                    <input ref={turnInputRef} type="file" hidden accept=".png,.jpg,.jpeg,.webp"
                      onChange={(e) => { setTurnaround(e.target.files?.[0] ?? null); e.target.value = ""; }} />
                  </div>
                </div>
              )}
              <Toggle checked={opts.silhouette_refine} onChange={(v) => setOpts({ ...opts, silhouette_refine: v })}
                label="Ajustar bordas à imagem" hint="Alinha o contorno da malha com a silhueta de entrada" />
              {textured && opts.paint !== "faces" && (
                <Disclosure label="PBR e Style DNA">
                  <Row label="Metálico máx">
                    <Seg
                      value={opts.metallic_max === null ? "auto" : String(opts.metallic_max)}
                      options={[
                        { value: "auto", label: "Auto" },
                        { value: "0.25", label: "0,25" },
                        { value: "0.1", label: "0,10" },
                      ]}
                      onChange={(v) => setOpts({ ...opts, metallic_max: v === "auto" ? null : Number(v) })}
                    />
                  </Row>
                  <Toggle checked={opts.symmetry_x} onChange={(v) => setOpts({ ...opts, symmetry_x: v })}
                    label="Simetria L↔R" hint="Espelha cor entre esquerda e direita na difusão" />
                  <Toggle checked={opts.face_closeup} onChange={(v) => setOpts({ ...opts, face_closeup: v })}
                    label="Close de rosto" hint="Reforça nitidez no terço superior / cabeça" />
                  {styleAnchors.length > 0 && (
                    <Row label="Style DNA">
                      <select
                        className="input narrow"
                        value={opts.style_from}
                        onChange={(e) => setOpts({ ...opts, style_from: e.target.value })}
                        aria-label="Âncora de paleta Style DNA"
                      >
                        <option value="">Nenhum</option>
                        {styleAnchors.map((a) => (
                          <option key={a.id} value={a.id}>{(a.title || a.id).slice(0, 22)}</option>
                        ))}
                      </select>
                    </Row>
                  )}
                  {opts.style_from && (
                    <Row label={`Força DNA ${Math.round(opts.style_strength * 100)}%`}>
                      <input
                        type="range"
                        min={0.25}
                        max={1}
                        step={0.05}
                        value={opts.style_strength}
                        onChange={(e) => setOpts({ ...opts, style_strength: Number(e.target.value) })}
                      />
                    </Row>
                  )}
                </Disclosure>
              )}
              <Toggle checked={opts.batch} onChange={(v) => setOpts({ ...opts, batch: v })} label="Sem pressa" hint="Roda depois das outras criações" />
            </div>
          </Disclosure>
        </div>
      )}

      {pop === "region" && map && (
        <div className="pop region-pop from-bottom-left" role="dialog" aria-label="Marcar no corpo">
          <div className="pop-head">
            <b>Marque a parte com problema</b>
            <span className="hint">Arraste um retângulo sobre o modelo</span>
          </div>
          <BoxPicker src={map} box={region} drawing label="aqui" alt="Frente do modelo"
            onBox={(b) => { setRegion(b); if (b) { setPop(null); areaRef.current?.focus(); } }} />
        </div>
      )}

      {pop === "focus" && files[0]?.url && (
        <div className="pop region-pop from-bottom-left" role="dialog" aria-label="Área importante">
          <div className="pop-head">
            <b>Área mais importante</b>
            <span className="hint">Ganha mais resolução de textura</span>
          </div>
          <BoxPicker src={files[0].url} box={focus} drawing label="foco" alt="Imagem anexada"
            onBox={(b) => { setFocus(b); if (b) setPop(null); }} />
        </div>
      )}

      <form className={`composer${creating ? " creating" : ""}`} onSubmit={(e) => { e.preventDefault(); send(); }}>
        {(files.length > 0 || region) && (
          <div className="attachments">
            {files.map((f, i) => (
              <div key={f.file.name + i} className="attachment">
                {f.url ? (
                  <button type="button" className="att-thumb" onClick={() => i === 0 && opts.texture_size > 0 && setPop(pop === "focus" ? null : "focus")}
                    title={i === 0 && opts.texture_size > 0 ? "Marcar a área mais importante" : f.file.name}>
                    <img src={f.url} alt={f.file.name} />
                    {i === 0 && focus && <span className="att-flag">foco</span>}
                  </button>
                ) : (
                  <span className="att-file">{f.file.name.split(".").pop()?.toUpperCase()}</span>
                )}
                <button type="button" className="att-x" onClick={() => dropFile(i)} aria-label={`Remover ${f.file.name}`}>
                  <IconX size={11} />
                </button>
              </div>
            ))}
            {region && (
              <span className="tag">
                <IconTarget size={13} /> região marcada
                <button type="button" onClick={() => setRegion(null)} aria-label="Limpar a região"><IconX size={11} /></button>
              </span>
            )}
          </div>
        )}
        {files.length === 1 && !!files[0]?.url && !opts.rig && opts.kind !== "character" && opts.paint !== "faces" && (
          <div className="composer-tip">
            <span className="hint">Uma foto em ângulo 3/4 (de lado e acima) dá uma forma 3D bem melhor que frente reta.</span>
            {imageAI && (
              <button
                type="button"
                className={`chip-btn${make34 ? " on" : ""}`}
                onClick={() => setMake34((v) => !v)}
                title="Pede para a IA de imagem gerar uma vista 3/4 a partir da foto antes do 3D"
              >
                {make34 ? "✓ Vista 3/4 por IA" : "Gerar vista 3/4 por IA"}
              </button>
            )}
          </div>
        )}
        <textarea
          id="composer-input"
          ref={areaRef}
          className="composer-input"
          rows={1}
          placeholder={placeholder}
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault();
              send();
            }
          }}
          aria-label="Mensagem"
        />
        <div className="composer-bar">
          <button type="button" className="icon-btn sm" onClick={() => inputRef.current?.click()} title="Anexar imagem ou malha" aria-label="Anexar arquivo">
            <IconPaperclip />
          </button>
          {creating && (
            <button type="button" className={`opt-chip${custom ? " custom" : ""}`} aria-expanded={pop === "opts"} onClick={() => setPop(pop === "opts" ? null : "opts")}
              title="Ajustes desta criação">
              <IconSliders size={14} />
              <span>{summary}</span>
            </button>
          )}
          {!creating && map && (
            <button type="button" className={`opt-chip${region ? " custom" : ""}`} aria-expanded={pop === "region"} onClick={() => setPop(pop === "region" ? null : "region")}
              title="Marcar uma parte do corpo para a IA">
              <IconTarget size={14} />
              <span>Marcar no corpo</span>
            </button>
          )}
          <div className="spacer" />
          {files.length > 1 && files.length <= 16 && files.every((f) => !!f.url) && (
            <Seg
              value={multiMode === "refs" && (!imageAI || files.length > 4) ? "views" : multiMode}
              options={[
                { value: "views", label: "Vistas" },
                ...(files.length <= 4 && imageAI ? [{ value: "refs" as const, label: "Ref+IA" }] : []),
                { value: "batch", label: `${files.length} em lote` },
              ]}
              onChange={(v) => setMultiMode(v)}
            />
          )}
          {files.length > 1 && (files.length > 16 || !files.every((f) => !!f.url)) && (
            <span className="att-count">{files.length} modelos</span>
          )}
          <button type="submit" className="send" disabled={!canSend} aria-label="Enviar">
            <IconArrowUp size={16} />
          </button>
        </div>
        <input ref={inputRef} type="file" hidden multiple accept={ACCEPT} onChange={(e) => { attach(e.target.files); e.target.value = ""; }} />
      </form>
    </div>
  );
}

function Row({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="opt-row">
      <span className="opt-label">{label}</span>
      <div className="opt-ctl">{children}</div>
    </div>
  );
}
