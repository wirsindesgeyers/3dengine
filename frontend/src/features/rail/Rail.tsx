import { memo, useEffect, useRef, useState } from "react";
import { deleteJob, deleteModel, renameModel, thumbUrl } from "../../lib/api";
import { lineages, threadOf, useStore } from "../../lib/store";
import type { Job, Project } from "../../lib/types";
import { IconMore, IconPlus, IconTrash } from "../../ui/icons";
import { useDismiss } from "../../ui/useDismiss";

/** The models of the project, one row per model; the open one lists its versions. */
export default function Rail({ project }: { project: Project }) {
  const jobs = useStore((s) => s.jobs);
  const selected = useStore((s) => (s.selectedId ? s.jobs[s.selectedId] : null));
  const select = useStore((s) => s.select);
  const groups = lineages(jobs, project.id);
  const openThread = selected ? threadOf(selected) : null;

  return (
    <div className="rail">
      <button className={`rail-new${selected ? "" : " on"}`} onClick={() => select(null)} aria-pressed={!selected}>
        <IconPlus size={15} /> Novo modelo
      </button>
      <div className="rail-head">
        <span>Modelos</span>
        <span className="num">{groups.length}</span>
      </div>
      {groups.length === 0 ? (
        <p className="rail-empty">Os modelos deste projeto aparecem aqui.</p>
      ) : (
        <ul className="rail-list" role="list">
          {groups.map((g) => (
            <Lineage key={g.thread} thread={g.thread} versions={g.versions} open={g.thread === openThread} onOpen={select} />
          ))}
        </ul>
      )}
    </div>
  );
}

/** One model: its row (open, rename, delete with every version) and, when open, its versions. */
function Lineage({ thread, versions, open, onOpen }: { thread: string; versions: Job[]; open: boolean; onOpen: (id: string) => void }) {
  const remove = useStore((s) => s.remove);
  const showToast = useStore((s) => s.showToast);
  const [menu, setMenu] = useState(false);
  const [armed, setArmed] = useState(false);
  const [editing, setEditing] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useDismiss(ref, menu, () => {
    setMenu(false);
    setArmed(false);
  });
  const root = versions[versions.length - 1];
  const latest = versions[0];
  const best = versions.find((v) => v.status === "done") ?? latest;
  const running = versions.some((v) => v.status === "running");
  const name = baseTitle(root);

  const rename = (title: string) => {
    setEditing(false);
    const t = title.trim();
    if (!t || t === name) return;
    renameModel(thread, t).catch((e) => showToast((e as Error).message));
  };
  const destroy = () => {
    if (!armed) return setArmed(true);
    setMenu(false);
    setArmed(false);
    deleteModel(thread)
      .then((r) => {
        r.deleted.forEach(remove);
        showToast(`“${name}” apagado.`, "ok");
      })
      .catch((e) => showToast((e as Error).message));
  };

  return (
    <li className={`lineage${open ? " open" : ""}`}>
      <div className="lineage-head">
        {editing ? (
          <RenameField initial={name} onDone={rename} />
        ) : (
          <button className="lineage-row" onClick={() => onOpen(best.id)} onDoubleClick={() => setEditing(true)} aria-current={open}>
            <Thumb job={best} active={versions.find((v) => v.status === "running" || v.status === "queued")} />
            <span className="lineage-text">
              <b>{name}</b>
              <span>{versions.length > 1 ? `${versions.length} versões` : statusText(latest)}</span>
            </span>
          </button>
        )}
        {!editing && (
          <div className="lineage-more" ref={ref}>
            <button className="icon-btn sm" aria-label={`Opções de ${name}`} aria-expanded={menu} onClick={() => setMenu((m) => !m)}>
              <IconMore />
            </button>
            {menu && (
              <div className="menu from-top-right" role="menu">
                <button role="menuitem" onClick={() => { setMenu(false); setEditing(true); }}>Renomear</button>
                <button role="menuitem" className={`danger${armed ? " armed" : ""}`} disabled={running} onClick={destroy}
                  title={running ? "Espere a versão em andamento terminar ou cancele" : undefined}>
                  {armed ? <b>Confirmar: apagar {versions.length > 1 ? `as ${versions.length} versões` : "o modelo"}</b> : "Apagar modelo"}
                </button>
              </div>
            )}
          </div>
        )}
      </div>
      {open && (
        <ol className="versions" reversed>
          {versions.map((v, i) => (
            <VersionRow key={v.id} job={v} n={versions.length - i} />
          ))}
        </ol>
      )}
    </li>
  );
}

function RenameField({ initial, onDone }: { initial: string; onDone: (title: string) => void }) {
  const [value, setValue] = useState(initial);
  const done = useRef(false);
  const finish = (v: string) => {
    if (done.current) return; // Enter, then the blur that follows it
    done.current = true;
    onDone(v);
  };
  return (
    <input
      className="input lineage-rename"
      aria-label="Nome do modelo"
      value={value}
      maxLength={100}
      autoFocus
      onFocus={(e) => e.currentTarget.select()}
      onChange={(e) => setValue(e.target.value)}
      onKeyDown={(e) => {
        if (e.key === "Enter") finish(value);
        if (e.key === "Escape") finish(initial);
      }}
      onBlur={() => finish(value)}
    />
  );
}

function Thumb({ job, active }: { job: Job; active?: Job }) {
  const src = thumbUrl(job);
  const pct = active?.status === "running" ? active.progress?.overall ?? 0 : null;
  return (
    <span className="thumb">
      {src ? <img src={src} alt="" loading="lazy" /> : null}
      {active && <span className="thumb-progress" style={{ transform: `scaleX(${(pct ?? 0) / 100})` }} />}
    </span>
  );
}

const VersionRow = memo(function VersionRow({ job, n }: { job: Job; n: number }) {
  const selected = useStore((s) => s.selectedId === job.id);
  const select = useStore((s) => s.select);
  const remove = useStore((s) => s.remove);
  const showToast = useStore((s) => s.showToast);
  // two-step delete: the first click arms the button, a second click within 3 s deletes
  const [armed, setArmed] = useState(false);
  useEffect(() => {
    if (!armed) return;
    const t = window.setTimeout(() => setArmed(false), 3000);
    return () => window.clearTimeout(t);
  }, [armed]);

  const onDelete = (e: React.MouseEvent) => {
    e.stopPropagation();
    if (!armed) return setArmed(true);
    setArmed(false);
    deleteJob(job.id)
      .then(() => remove(job.id))
      .catch((err) => showToast((err as Error).message));
  };

  return (
    <li className="version" aria-current={selected}>
      <button className="version-row" onClick={() => select(job.id)}>
        <span className="vn">v{n}</span>
        <span className="vlabel">{versionLabel(job)}</span>
        <StatusDot job={job} />
      </button>
      {job.status !== "running" && (
        <button
          className={`version-del${armed ? " armed" : ""}`}
          onClick={onDelete}
          onBlur={() => setArmed(false)}
          aria-label={armed ? "Confirmar: apagar esta versão" : `Apagar v${n}`}
          title={armed ? "Clique de novo para apagar" : "Apagar"}
        >
          {armed ? "Apagar?" : <IconTrash size={13} />}
        </button>
      )}
    </li>
  );
});

export function StatusDot({ job }: { job: Job }) {
  const cls = { done: "", running: "busy", queued: "wait", failed: "err", cancelled: "off" }[job.status];
  if (!cls) return null;
  return <span className={`sdot ${cls}`} title={statusText(job)} />;
}

const baseTitle = (j: Job) => (j.title || "Sem nome").split(" · ")[0];

function versionLabel(j: Job): string {
  if (!j.params.parent_job) return "original";
  const t = j.title || "";
  const i = t.lastIndexOf(" · ");
  return i >= 0 ? t.slice(i + 3) : t || "versão";
}

function statusText(j: Job): string {
  if (j.status === "running") return j.progress ? `${j.progress.label} · ${Math.round(j.progress.overall)}%` : "começando…";
  if (j.status === "queued") return "na fila";
  if (j.status === "failed") return "falhou";
  if (j.status === "cancelled") return "cancelado";
  const tris = j.result?.metrics?.tris;
  return tris ? `${tris.toLocaleString("pt-BR")} triângulos` : "pronto";
}
