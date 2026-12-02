import { useCallback, useEffect, useState } from "react";
import { applyUpdate, getUpdate } from "../../lib/api";
import { useStore } from "../../lib/store";
import type { UpdateInfo } from "../../lib/types";
import { IconDownload, IconX } from "../../ui/icons";

const CHECK_EVERY_MS = 30 * 60 * 1000;
const date = (iso: string) => new Date(iso).toLocaleDateString("pt-BR", { day: "2-digit", month: "short" });

/** Shows up only when GitHub has a newer version: the list of changes and one button to update.
 * The server hands over to update.ps1 and stops; this page waits for it to come back and reloads. */
export default function UpdateButton() {
  const showToast = useStore((s) => s.showToast);
  const [info, setInfo] = useState<UpdateInfo | null>(null);
  const [open, setOpen] = useState(false);
  const [phase, setPhase] = useState<"idle" | "updating" | "slow">("idle");

  const check = useCallback((refresh = false) => getUpdate(refresh).then(setInfo).catch(() => undefined), []);

  useEffect(() => {
    check();
    const t = window.setInterval(() => check(), CHECK_EVERY_MS);
    return () => window.clearInterval(t);
  }, [check]);

  // after an update the server comes back with a new version: say how it went, once
  useEffect(() => {
    const last = info?.last_update;
    if (!last) return;
    let seen: string | null = null;
    try { seen = localStorage.getItem("3de-last-update"); } catch { /* private mode */ }
    if (seen === last) return;
    try { localStorage.setItem("3de-last-update", last); } catch { /* ignore */ }
    if (seen !== null) showToast(last.replace(/^\S+ \S+ /, "").replace(/^ok: /, "Atualização: "), last.includes(" erro:") ? "err" : "ok");
  }, [info?.last_update, showToast]);

  useEffect(() => {
    if (!open || phase !== "idle") return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, phase]);

  useEffect(() => {
    if (phase === "idle" || !info) return;
    const from = info.current;
    const started = Date.now();
    const t = window.setInterval(async () => {
      try {
        const now = await getUpdate();
        if (now.current && now.current !== from) window.location.reload();
        else if (Date.now() - started > 90_000 && now.current === from) window.location.reload(); // came back unchanged: show why
      } catch {
        if (Date.now() - started > 10 * 60_000) setPhase("slow");
      }
    }, 2000);
    return () => window.clearInterval(t);
  }, [phase, info]);

  if (!info?.supported || !info.behind) return null;
  const blocked = info.blockers.length > 0;

  const update = async () => {
    try {
      await applyUpdate();
      setPhase("updating");
    } catch (e) {
      showToast((e as Error).message);
      check(true);
    }
  };

  return (
    <>
      <button className="update-pill" onClick={() => setOpen(true)} title="Há uma versão mais nova no GitHub">
        <IconDownload size={13} />
        <span>Atualização disponível</span>
      </button>
      {open && (
        <div className="modal-backdrop" onMouseDown={(e) => e.target === e.currentTarget && phase === "idle" && setOpen(false)}>
          <div className="modal" role="dialog" aria-modal="true" aria-labelledby="upd-title">
            <header>
              <h2 id="upd-title">{phase === "idle" ? "Nova versão do 3dengine" : "Atualizando…"}</h2>
              {phase === "idle" && (
                <button className="icon-btn" onClick={() => setOpen(false)} aria-label="Fechar"><IconX /></button>
              )}
            </header>
            <div className="modal-body">
              {phase === "idle" ? (
                <section>
                  <p className="hint">
                    {info.behind === 1 ? "1 mudança nova" : `${info.behind} mudanças novas`} desde a sua versão
                    (<span className="mono">{info.current}</span> → <span className="mono">{info.latest}</span>). Seus modelos,
                    projetos e chaves ficam onde estão.
                  </p>
                  <ul className="update-list" role="list">
                    {info.commits.map((c) => (
                      <li key={c.id}><span className="muted num">{date(c.date)}</span><span>{c.title}</span></li>
                    ))}
                  </ul>
                  {blocked && <p className="err">Agora não dá: {info.blockers.join("; ")}.</p>}
                </section>
              ) : (
                <section>
                  <p>
                    O app fecha, baixa a versão nova, reinstala só o que mudou e abre de novo. Uma janela do PowerShell mostra o
                    andamento. Esta página recarrega sozinha.
                  </p>
                  {phase === "slow" && (
                    <p className="err">Está demorando. Veja a janela do PowerShell ou o arquivo storage/update.log.</p>
                  )}
                  <div className="meter big indeterminate" aria-hidden><i /></div>
                </section>
              )}
            </div>
            {phase === "idle" && (
              <footer>
                <span className="hint">Leva de segundos a alguns minutos, conforme o que mudou.</span>
                <button className="btn" onClick={() => setOpen(false)}>Depois</button>
                <button className="btn accent" onClick={update} disabled={blocked}>Atualizar agora</button>
              </footer>
            )}
          </div>
        </div>
      )}
    </>
  );
}
