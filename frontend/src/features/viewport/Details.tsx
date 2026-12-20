import { useEffect, useRef, useState } from "react";
import { bodyMapUrl, iconUrl, runJobAction, verifyJob } from "../../lib/api";
import { downloadExport } from "../../lib/download";
import { EXPORTS, TARGET_LABEL } from "../../lib/presets";
import { useStore } from "../../lib/store";
import { WORKER_ENGINES, WORKER_LABELS, type Job, type MeshMetrics, type VerifyReport } from "../../lib/types";
import { Disclosure } from "../../ui/Controls";
import { IconChevron, IconDownload, IconInfo } from "../../ui/icons";
import { useDismiss } from "../../ui/useDismiss";

const fmtN = (n: number) => n.toLocaleString("pt-BR");
const MAP_LABELS: Record<string, string> = { baseColor: "Cores", metallicRoughness: "ORM (AO/Rgh/Met)", normal: "Relevo" };
const RIG_TYPE_LABEL: Record<string, string> = {
  humanoid: "Humanoide",
  bird: "Ave",
  quadruped: "4 patas",
  serpent: "Sem patas",
  floating: "Flutuante",
  winged_humanoid: "Alado",
  arachnid: "Aracnídeo",
};

/** Export button: the project's destination first, every other format in the menu. */
export function ExportMenu({ job }: { job: Job }) {
  // the server derives the format from the project's destination (settings.export)
  const settings = useStore((s) => (job.project_id ? s.projects[job.project_id]?.settings : undefined));
  const target = settings?.target ?? "free";
  const [open, setOpen] = useState(false);
  const [pending, setPending] = useState<string | null>(null);
  const [pickedClips, setPickedClips] = useState<string[]>([]);
  const ref = useRef<HTMLDivElement>(null);
  useDismiss(ref, open, () => setOpen(false));
  const main = settings?.export ?? "glb";
  const allClips = (job.result?.metrics?.clips ?? []).map((c) => c.name).filter(Boolean);

  useEffect(() => {
    setPickedClips([]);
  }, [job.id]);

  const toggleClip = (name: string) =>
    setPickedClips((prev) => (prev.includes(name) ? prev.filter((c) => c !== name) : [...prev, name]));

  const go = async (fmt: string) => {
    setOpen(false);
    setPending(fmt);
    await downloadExport(job, fmt, pickedClips.length ? pickedClips : undefined);
    setPending(null);
  };

  return (
    <div className="export" ref={ref}>
      <button className="btn accent sm" onClick={() => go(main)} disabled={!!pending} title={`Baixar no formato de ${TARGET_LABEL[target] ?? "GLB"}`}>
        <IconDownload size={14} /> {pending ? "Convertendo…" : `Exportar${main === "glb" ? "" : ` · ${TARGET_LABEL[target]}`}`}
      </button>
      <button className="btn accent sm split" aria-label="Outros formatos" aria-expanded={open} onClick={() => setOpen((o) => !o)} disabled={!!pending}>
        <IconChevron size={13} />
      </button>
      {open && (
        <div className="menu from-top-right wide" role="menu">
          {allClips.length > 0 && (
            <div className="exp-clips">
              <div className="exp-clips-head">
                <span className="hint">Clips ({pickedClips.length || "todos"})</span>
                {pickedClips.length > 0 && (
                  <button type="button" className="link-btn" onClick={() => setPickedClips([])}>todos</button>
                )}
              </div>
              <div className="exp-clip-list">
                {allClips.slice(0, 18).map((c) => (
                  <button
                    key={c}
                    type="button"
                    className={`chip-btn${pickedClips.includes(c) ? " on" : ""}`}
                    onClick={() => toggleClip(c)}
                  >
                    {c}
                  </button>
                ))}
              </div>
            </div>
          )}
          {EXPORTS.map((e) => (
            <button key={e.fmt} role="menuitem" onClick={() => go(e.fmt)}>
              <b>{e.label}</b>
              <span>{e.hint}</span>
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

/** Numbers and technical notes about the model, in a popover so the stage stays clean. */
export function DetailsButton({ job }: { job: Job }) {
  const open = useStore((s) => s.detailsOpen);
  const setOpen = useStore((s) => s.setDetailsOpen);
  const ref = useRef<HTMLDivElement>(null);
  useDismiss(ref, open, () => setOpen(false));
  return (
    <div className="details" ref={ref}>
      <button className="icon-btn glass" aria-expanded={open} onClick={() => setOpen(!open)} title="Sobre o modelo" aria-label="Sobre o modelo">
        <IconInfo />
      </button>
      {open && (
        <div className="menu details-pop from-top-right" role="dialog" aria-label="Sobre o modelo">
          <Details job={job} />
        </div>
      )}
    </div>
  );
}

function Details({ job }: { job: Job }) {
  const m = job.result?.metrics;
  const select = useStore((s) => s.select);
  const showToast = useStore((s) => s.showToast);
  const setOpen = useStore((s) => s.setDetailsOpen);
  const target = useStore((s) => (job.project_id ? s.projects[job.project_id]?.settings.target : undefined)) ?? "roblox";
  const [retopoBusy, setRetopoBusy] = useState(false);
  const [qa, setQa] = useState<VerifyReport | null>(null);
  const [qaBusy, setQaBusy] = useState(false);
  useEffect(() => {
    let alive = true;
    setQa(null);
    verifyJob(job.id, target)
      .then((r) => alive && setQa(r))
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, [job.id, target]);
  if (!m) return <p className="hint">Sem dados deste modelo.</p>;
  const map = bodyMapUrl(job);

  const runSuggested = async (tool: string, args: Record<string, unknown>) => {
    setQaBusy(true);
    try {
      let next: Job | null = null;
      if (tool === "reprocess_model") next = await runJobAction(job.id, "reprocess", { target_tris: args.target_tris });
      else if (tool === "retopo_model") next = await runJobAction(job.id, "retopo", { target_faces: args.target_faces ?? 4000 });
      else if (tool === "rig_model") next = await runJobAction(job.id, "rig", { animations: true });
      if (next) {
        setOpen(false);
        select(next.id);
        showToast("Correção adicionada na fila.", "ok");
      } else {
        showToast("Use o botão Juntas ou recrie com metallic_max=0.25.");
      }
    } catch (e) {
      showToast((e as Error).message);
    } finally {
      setQaBusy(false);
    }
  };

  const startRetopo = async (targetFaces: number) => {
    setRetopoBusy(true);
    try {
      const next = await runJobAction(job.id, "retopo", { target_faces: targetFaces });
      setOpen(false);
      select(next.id);
      showToast(`Retopologia quad (${targetFaces / 1000}k) na fila.`, "ok");
    } catch (e) {
      showToast((e as Error).message);
    } finally {
      setRetopoBusy(false);
    }
  };
  return (
    <>
      {qa && <QaSummary qa={qa} busy={qaBusy} onFix={runSuggested} />}
      <dl className="facts">
        {m.tris !== undefined && <Fact k="Triângulos" v={fmtN(m.tris)} />}
        {m.quads !== undefined && m.quad_pct !== undefined && (
          <Fact k="Quads" v={`${fmtN(m.quads)} (${m.quad_pct.toFixed(0)}%)`} />
        )}
        {m.ao_mean !== undefined && <Fact k="AO médio" v={`${Math.round(m.ao_mean * 100)}%`} />}
        {m.metallic_mean !== undefined && <Fact k="Metálico médio" v={`${Math.round(m.metallic_mean * 100)}%`} />}
        {m.roughness_mean !== undefined && <Fact k="Rugosidade" v={`${Math.round(m.roughness_mean * 100)}%`} />}
        {Array.isArray(m.sockets) && m.sockets.length > 0 && (
          <Fact k="Sockets" v={m.sockets.map((s) => s.name).join(", ")} />
        )}
        {m.size_bytes !== undefined && <Fact k="Arquivo" v={`${(m.size_bytes / 1024 / 1024).toFixed(1)} MB`} />}
        {m.dimensions_m && <Fact k="Tamanho" v={`${m.dimensions_m.map((d) => d.toFixed(2)).join(" × ")} m`} />}
        <Fact k="Tempo" v={`${Math.round(job.result!.total_s)} s`} />
        {job.params.engine === "pixal3d" && <Fact k="Motor" v="Pixal3D" />}
        {m.texture_style ? <Fact k="Estilo" v={m.texture_style} /> : m.texture_size && <Fact k="Textura" v={`${m.texture_size} px`} />}
        {m.shape_selection && (m.shape_selection.candidates ?? 1) > 1 && (
          <Fact k="Forma best-of-N" v={`${m.shape_selection.candidates} candidatas (seed ${m.shape_selection.selected_seed})`} />
        )}
        {m.silhouette?.applied && (
          <Fact k="Silhueta" v={`IoU ${m.silhouette.iou_before?.toFixed(3)} → ${m.silhouette.iou_after?.toFixed(3)}`} />
        )}
        {m.bones ? <Fact k="Ossos" v={m.rig_type ? `${m.bones} (${RIG_TYPE_LABEL[m.rig_type] ?? m.rig_type})` : String(m.bones)} /> : m.watertight !== undefined && <Fact k="Fechado (impressão)" v={m.watertight ? "sim" : "não"} />}
        {m.rig_quality?.stretch_max !== undefined && (
          <Fact
            k="Deformação máx"
            v={`${m.rig_quality.stretch_max.toFixed(2)}× · ${m.rig_quality.torn_pct ?? 0}% rasgo${m.rig_quality.bleed_pct !== undefined ? ` · ${m.rig_quality.bleed_pct}% vaz.` : ""}`}
          />
        )}
      </dl>
      {m.reference?.fidelity?.score !== undefined && <Fidelity f={m.reference.fidelity} />}
      {m.reference?.back && (
        <p className="note">
          {m.reference.back.applied
            ? "Costas pintadas a partir de um desenho da IA de imagem."
            : m.reference.back.error
              ? "A IA de imagem não respondeu para as costas; ficaram as do pintor."
              : "O desenho das costas não encaixou no modelo; ficaram as do pintor."}
        </p>
      )}
      {m.reference?.camera && m.reference.camera.elev === 0 && m.reference.camera.azim === 0 && !m.bones && job.params.preset !== "character" && (
        <p className="hint">Dica: foto frontal reta (0°, 0°); imagens em 3/4 costumam dar melhor profundidade 3D.</p>
      )}
      {m.plan?.note && <p className="note">{m.plan.note}</p>}
      {m.notes && m.notes.length > 0 && <p className="note">{m.notes.join(" · ")}</p>}
      {m.detected === false && (
        <p className="note warn">
          {m.rig_type === "serpent"
            ? "Não reconheci um tubo contínuo com segurança: apliquei cadeia reta ao longo do eixo maior."
            : "Não reconheci membros com segurança: usei proporções padrão do arquétipo."}
        </p>
      )}
      {(map || (job.result?.maps && Object.keys(job.result.maps).length > 0)) && (
        <Disclosure label="Texturas e mapa do corpo">
          <div className="maps">
            {job.result?.maps && Object.entries(job.result.maps).map(([name, url]) => (
              <a key={name} className="map" href={url} download={`${job.title || job.id}_${name}.png`} title="Baixar a imagem">
                <img src={url} alt="" loading="lazy" />
                <span>{MAP_LABELS[name] ?? name}</span>
              </a>
            ))}
            {map && (
              <a className="map" href={map} target="_blank" rel="noreferrer" title="Frente do modelo usada para marcar partes do corpo">
                <img src={map} alt="" loading="lazy" />
                <span>Corpo</span>
              </a>
            )}
          </div>
        </Disclosure>
      )}
      <Disclosure label="Malha quad e ícone RGBA">
        <div className="opt-row">
          <span className="opt-label">Retopologia quad</span>
          <div className="opt-ctl" style={{ display: "flex", gap: 4 }}>
            {[2000, 4000, 8000].map((faces) => (
              <button
                key={faces}
                type="button"
                className="chip-btn"
                disabled={retopoBusy || job.status !== "done"}
                onClick={() => startRetopo(faces)}
                title="Converter em malha quad (Blender QuadriFlow) + rebake PBR automático"
              >
                {faces / 1000}k
              </button>
            ))}
          </div>
        </div>
        <div className="opt-row">
          <span className="opt-label">Ícone transparente</span>
          <div className="opt-ctl" style={{ display: "flex", gap: 4 }}>
            {[256, 512].map((sz) => (
              <a
                key={sz}
                className="chip-btn"
                href={iconUrl(job.id, sz)}
                download={`${job.title || job.id}_icon_${sz}.png`}
                title={`Baixar ícone PNG transparente ${sz}×${sz}`}
              >
                {sz}px
              </a>
            ))}
          </div>
        </div>
      </Disclosure>
      <Disclosure label="Etapas">
        {job.result!.stages.map((s, i) => (
          <div className="stage-row" key={`${s.worker}-${i}`}>
            <span>{WORKER_LABELS[s.worker] ?? s.label} <span className="muted">· {WORKER_ENGINES[s.worker] ?? s.worker}</span></span>
            <span className="num">{s.duration_s.toFixed(1)} s</span>
          </div>
        ))}
        {m.prompt_used && <p className="hint">Prompt da imagem: {m.prompt_used}</p>}
        <p className="hint mono">{job.id} · {job.pipeline}</p>
      </Disclosure>
    </>
  );
}

function Fidelity({ f }: { f: NonNullable<NonNullable<MeshMetrics["reference"]>["fidelity"]> }) {
  const score = f.score ?? 0;
  const level = score >= 70 ? "ok" : score >= 50 ? "mid" : "low";
  return (
    <div className={`fidelity ${level}`} title="Comparação automática entre a frente do modelo e a imagem">
      <div className="fidelity-head">
        <span>Parecido com a imagem</span>
        <b className="num">{score}%</b>
      </div>
      <div className="meter"><i style={{ transform: `scaleX(${score / 100})` }} /></div>
      <p className="hint">
        {f.region === "rosto" ? "Rosto" : "Frente"} · detalhes {Math.round((f.detail ?? 0) * 100)}% · contorno {Math.round(f.silhouette * 100)}%
      </p>
    </div>
  );
}

function Fact({ k, v }: { k: string; v: string }) {
  return (
    <div>
      <dt>{k}</dt>
      <dd className="num">{v}</dd>
    </div>
  );
}

const AXIS_LABEL: Record<string, string> = {
  shape_scale: "Escala",
  pbr: "PBR",
  topology: "Malha",
  rig: "Rig/Pés",
  sockets: "Sockets",
};

const FIX_LABEL: Record<string, string> = {
  reprocess_model: "Reduzir tris",
  retopo_model: "Retopologizar",
  rig_model: "Refazer rig",
};

function QaSummary({
  qa,
  busy,
  onFix,
}: {
  qa: VerifyReport;
  busy: boolean;
  onFix: (tool: string, args: Record<string, unknown>) => void;
}) {
  const actionable = qa.suggested_calls.filter((c) => c.tool in FIX_LABEL);
  return (
    <div className={`qa-box qa-${qa.verdict}`}>
      <div className="qa-head">
        <span className={`qa-badge qa-${qa.verdict}`}>{qa.verdict.toUpperCase()}</span>
        <b className="num">{qa.score}/100</b>
        <span className="hint">{TARGET_LABEL[qa.target as keyof typeof TARGET_LABEL] ?? qa.target}</span>
      </div>
      <div className="qa-axes">
        {Object.entries(qa.axes).map(([k, v]) => (
          <span key={k} className={`qa-axis st-${v.status}`} title={v.notes.join(" · ") || "OK"}>
            {AXIS_LABEL[k] ?? k}
          </span>
        ))}
      </div>
      {actionable.length > 0 && (
        <div className="qa-fixes">
          {actionable.slice(0, 2).map((c, i) => (
            <button key={`${c.tool}-${i}`} type="button" className="chip-btn" disabled={busy} title={c.why} onClick={() => onFix(c.tool, c.args)}>
              {FIX_LABEL[c.tool]}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
