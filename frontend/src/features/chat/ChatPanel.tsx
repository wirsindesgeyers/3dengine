import { useEffect, useRef, useState } from "react";
import { bodyMapUrl, createJob, isRigged, getChat, sendChat, thumbUrl } from "../../lib/api";
import { downloadExport } from "../../lib/download";
import { estimates, fmtEta } from "../../lib/eta";
import { TARGET_LABEL } from "../../lib/presets";
import { threadOf, useStore } from "../../lib/store";
import type { ChatEntry, Job, Project } from "../../lib/types";
import { IconDownload, IconUndo } from "../../ui/icons";
import { StatusDot } from "../rail/Rail";
import Composer, { createOptions, optsOf, type Outgoing } from "./Composer";

const ACTION_LABEL: Record<string, string> = {
  create: "Novo modelo",
  clean: "Limpeza de malha",
  retexture: "Nova pintura",
  texture: "Nova pintura",
  edit_image: "Imagem editada e modelo refeito",
  variation: "Outra versão",
  reprocess: "Malha refeita",
  quality: "Mais detalhe",
  rig: "Esqueleto",
  retopo: "Retopologia quad",
  stylize: "Estilo da textura",
};

const EXPORT_NAME: Record<string, string> = {
  roblox: "Roblox",
  godot: "Godot",
  fbx_lod: "Unity",
  unreal: "Unreal Engine",
  stl: "impressão 3D",
  glb: "GLB",
};

export default function ChatPanel({ project }: { project: Project }) {
  const job = useStore((s) => (s.selectedId ? s.jobs[s.selectedId] : null));
  const jobs = useStore((s) => s.jobs);
  const select = useStore((s) => s.select);
  const llm = useStore((s) => !!s.settings?.status.llm);
  const imageAI = useStore((s) => !!s.settings?.status.image);
  const setSettingsOpen = useStore((s) => s.setSettingsOpen);
  const showToast = useStore((s) => s.showToast);
  const [history, setHistory] = useState<ChatEntry[]>([]);
  const [fresh, setFresh] = useState(0); // entries from this index on arrived while the panel was open
  const [sending, setSending] = useState(false);
  const listRef = useRef<HTMLDivElement>(null);
  const thread = job ? threadOf(job) : project.id;

  useEffect(() => {
    let alive = true;
    const load = () => {
      getChat(thread)
        .then((h) => {
          if (!alive) return;
          setHistory(h);
          setFresh(h.length);
        })
        .catch(() => alive && (setHistory([]), setFresh(0)));
    };
    load();
    const onUpdated = (e: Event) => {
      if ((e as CustomEvent<string>).detail === thread) load();
    };
    window.addEventListener("chat-updated", onUpdated);
    return () => {
      alive = false;
      window.removeEventListener("chat-updated", onUpdated);
    };
  }, [thread]);

  useEffect(() => {
    const el = listRef.current;
    if (!el) return;
    const smooth = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    el.scrollTo({ top: el.scrollHeight, behavior: history.length > fresh && smooth ? "smooth" : "auto" });
  }, [history, sending, fresh]);

  const send = async (m: Outgoing): Promise<boolean> => {
    setSending(true);
    try {
      if (m.files.length) {
        if (m.multiViews && m.files.length > 1) {
          const j = await createJob(
            null,
            createOptions(m.opts, project, m.files[0].file, {
              description: m.text || undefined,
              note: `${m.text ? `${m.text} · ` : ""}${m.files.length} vistas`,
              engine: "auto", // several views stay on the default engine
            }),
            undefined,
            m.files.map((x) => x.file),
          );
          select(j.id);
          return true;
        }
        if (m.multiRef && m.files.length > 1) {
          const j = await createJob(
            m.files[0].file,
            createOptions(m.opts, project, m.files[0].file, {
              guide: true,
              prompt: m.text,
              description: m.text,
              note: `${m.text} (${m.files.length} referências)`,
              focus_box: m.focus ? m.focus.map((v) => v.toFixed(4)).join(",") : null,
            }),
            m.files.slice(1, 4).map((x) => x.file),
          );
          select(j.id);
          return true;
        }
        if (m.make34 && m.files.length === 1) {
          const prompt = m.text || "same subject shown cleanly in a three-quarter view from slightly above (~20 degrees elevation)";
          const j = await createJob(
            m.files[0].file,
            createOptions(m.opts, project, m.files[0].file, {
              guide: true,
              prompt,
              description: m.text || undefined,
              note: m.text ? `${m.text} · vista 3/4 por IA` : "vista 3/4 por IA",
              focus_box: m.focus ? m.focus.map((v) => v.toFixed(4)).join(",") : null,
            }),
          );
          select(j.id);
          return true;
        }
        // one model per attachment; the message becomes the instructions of the first one
        let first: Job | null = null;
        for (let i = 0; i < m.files.length; i++) {
          const f = m.files[i].file;
          const j = await createJob(
            f,
            createOptions(m.opts, project, f, {
              description: m.text || undefined,
              note: i === 0 && m.text ? m.text : undefined,
              focus_box: i === 0 && m.focus ? m.focus.map((v) => v.toFixed(4)).join(",") : null,
              batch: m.opts.batch || i > 0,
            }),
            undefined,
            undefined,
            i === 0 ? m.turnaround : null,
          );
          first ??= j;
        }
        if (first) select(first.id);
        if (m.files.length > 1) showToast(`${m.files.length} modelos na fila.`, "ok");
        return true;
      }
      if (!job && m.custom && imageAI) {
        // a text model with options of its own: straight to the queue
        const j = await createJob(null, createOptions(m.opts, project, null, { prompt: m.text, note: m.text }));
        select(j.id);
        return true;
      }
      setHistory((h) => [...h, { role: "user", text: m.text, region: m.region ?? undefined, ts: Date.now() / 1000 }]);
      const r = await sendChat(project.id, job?.id ?? null, m.text, m.region);
      setHistory(r.history);
      if (r.job) select(r.job.id);
      if (r.download && job) downloadExport(job, r.download.fmt);
      return true;
    } catch (e) {
      showToast((e as Error).message);
      setHistory((h) => (h.at(-1)?.role === "user" && h.at(-1)?.text === m.text ? h.slice(0, -1) : h));
      return false;
    } finally {
      setSending(false);
    }
  };

  const parent = job?.params.parent_job ? jobs[job.params.parent_job] : undefined;

  return (
    <div className="chat">
      <header className="chat-head">
        {job ? (
          <>
            <span className="chat-thumb">{thumbUrl(job) && <img src={thumbUrl(job)!} alt="" />}</span>
            <div className="chat-title">
              <b title={job.title ?? ""}>{job.title || "Sem nome"}</b>
              <span>{llm ? "A IA vê o modelo, a imagem e esta conversa" : "Sem IA: entendo pedidos simples"}</span>
            </div>
            {parent && (
              <button className="icon-btn sm" onClick={() => select(parent.id)} title={`Voltar para a versão anterior: ${parent.title || parent.id}`} aria-label="Versão anterior">
                <IconUndo />
              </button>
            )}
          </>
        ) : (
          <div className="chat-title">
            <b>Novo modelo</b>
            <span>em {project.name}</span>
          </div>
        )}
      </header>

      <div className="chat-list" ref={listRef} aria-live="polite">
        {history.length === 0 && !sending && (
          <Intro job={job} project={project} llm={llm} imageAI={imageAI} onPick={(t) => send({ text: t, files: [], focus: null, opts: optsOf(project), custom: false, region: null })}
            onSettings={() => setSettingsOpen(true)} />
        )}
        {history.map((h, i) => (
          <Message key={i} entry={h} current={job} enter={i >= fresh} />
        ))}
        {sending && (
          <div className="msg assistant enter">
            <div className="thinking" aria-label="Pensando"><i /><i /><i /></div>
          </div>
        )}
      </div>

      <Composer project={project} job={job} sending={sending} onSend={send} />
    </div>
  );
}

function Message({ entry: h, current, enter }: { entry: ChatEntry; current: Job | null; enter: boolean }) {
  const jobs = useStore((s) => s.jobs);
  const select = useStore((s) => s.select);
  const made = h.job_id ? jobs[h.job_id] : undefined;
  if (h.role === "user") {
    return (
      <div className={`msg user${enter ? " enter" : ""}`}>
        <div className="bubble">
          {h.text}
          {h.region && <span className="bubble-tag">região marcada</span>}
        </div>
      </div>
    );
  }
  return (
    <div className={`msg assistant${enter ? " enter" : ""}`}>
      <p>{h.text}</p>
      {made && <JobCard job={made} label={ACTION_LABEL[h.action ?? ""] ?? "Nova versão"} here={made.id === current?.id} onOpen={() => select(made.id)} />}
      {h.download && current && (
        <button className="dl" onClick={() => downloadExport(current, h.download!.fmt)}>
          <IconDownload size={14} /> Baixar para {EXPORT_NAME[h.download.fmt] ?? h.download.fmt.toUpperCase()}
        </button>
      )}
    </div>
  );
}

function JobCard({ job, label, here, onOpen }: { job: Job; label: string; here: boolean; onOpen: () => void }) {
  const jobs = useStore((s) => s.jobs);
  const p = job.progress;
  const active = job.status === "running" || job.status === "queued";
  const eta = active ? fmtEta(estimates(jobs)[job.id]) : null;
  const sub =
    job.status === "running" ? `${p?.label ?? "Começando"} · ${Math.round(p?.overall ?? 0)}%${eta ? ` · faltam ${eta}` : ""}`
    : job.status === "queued" ? `Na fila${eta ? ` · pronto em ${eta}` : ""}`
    : job.status === "failed" ? "Não deu certo"
    : job.status === "cancelled" ? "Cancelado"
    : here ? "Na tela agora" : "Pronto";
  return (
    <button className={`job-card${here ? " here" : ""}`} onClick={onOpen} disabled={here}>
      <span className="jc-thumb">{thumbUrl(job) && <img src={thumbUrl(job)!} alt="" />}</span>
      <span className="jc-text">
        <b>{label}</b>
        <span>{sub}</span>
      </span>
      <StatusDot job={job} />
      {active && <span className="jc-bar" style={{ transform: `scaleX(${(p?.overall ?? 0) / 100})` }} />}
    </button>
  );
}

/** The empty conversation: what can be asked here, as tappable examples. */
function Intro({ job, project, llm, imageAI, onPick, onSettings }: {
  job: Job | null; project: Project; llm: boolean; imageAI: boolean; onPick: (t: string) => void; onSettings: () => void;
}) {
  const target = TARGET_LABEL[project.settings.target] ?? "GLB";
  let title: string;
  let body: string;
  let ideas: string[] = [];
  if (!job) {
    title = "Comece um modelo";
    body = imageAI
      ? "Anexe uma imagem, arraste na tela ou descreva o que quer. Os ajustes do projeto já vêm aplicados."
      : "Anexe uma imagem ou arraste na tela. Os ajustes do projeto já vêm aplicados.";
    if (imageAI) ideas = ["Um baú de madeira com reforços de ferro", "Uma lanterna antiga enferrujada"];
  } else if (job.status !== "done") {
    title = job.status === "failed" ? "Esta criação falhou" : "Criando o modelo";
    body = job.status === "failed" ? "Tente de novo pela tela ao lado, ou anexe outra imagem." : "Quando ficar pronto, peça mudanças por aqui com suas palavras.";
  } else {
    const rigged = isRigged(job);
    title = "Converse como um copiloto 3D";
    body = rigged && bodyMapUrl(job)
      ? "Peça ajustes combinados (ex.: “limpa os soltos, usa rig de ave e exporta pro Roblox”) ou marque uma parte no corpo."
      : "Você pode combinar pedidos na mesma frase (ex.: “deixa com 5 mil triângulos e estilo PSX”).";
    ideas = rigged
      ? [
          "Limpa pedaços soltos e refaz o esqueleto",
          "O boné ou asa está esticando, conserta com Visão",
          `Exporta para ${target}`,
        ]
      : [
          "Limpa pedaços soltos e cria esqueleto",
          "Cria esqueleto de ave/galinha",
          "Deixa low poly com cara de PSX",
          `Exporta para ${target}`,
        ];
  }
  return (
    <div className="intro">
      <b>{title}</b>
      <p>{body}</p>
      {ideas.length > 0 && (
        <div className="ideas">
          {ideas.map((t) => (
            <button key={t} onClick={() => onPick(t)}>{t}</button>
          ))}
        </div>
      )}
      {!llm && (
        <p className="intro-note">
          Sem um assistente de IA eu entendo pedidos diretos. <button className="link-btn" onClick={onSettings}>Conectar IA</button>
        </p>
      )}
    </div>
  );
}
