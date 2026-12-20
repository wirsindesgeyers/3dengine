import { useRef, useState } from "react";
import { bodyMapUrl, runJobAction } from "../../lib/api";
import { downloadExport } from "../../lib/download";
import { EXPORTS, TARGET_LABEL } from "../../lib/presets";
import { useStore } from "../../lib/store";
import { WORKER_ENGINES, WORKER_LABELS, type Job, type MeshMetrics } from "../../lib/types";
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
  const ref = useRef<HTMLDivElement>(null);
  useDismiss(ref, open, () => setOpen(false));
  const main = settings?.export ?? "glb";

  const go = async (fmt: string) => {
    setOpen(false);
    setPending(fmt);
    await downloadExport(job, fmt);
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
  const [retopoBusy, setRetopoBusy] = useState(false);
  if (!m) return <p className="hint">Sem dados deste modelo.</p>;
  const map = bodyMapUrl(job);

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
      )}
      <div className="opt-row" style={{ marginTop: 8 }}>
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
