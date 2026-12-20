import { useEffect, useState } from "react";
import { auditProject, exportPack } from "../../lib/api";
import { EXPORTS, TARGET_LABEL } from "../../lib/presets";
import { useStore } from "../../lib/store";
import type { ExportPackResult, PackAuditReport, Project } from "../../lib/types";
import { IconDownload, IconX } from "../../ui/icons";

const fmtN = (n: number) => n.toLocaleString("pt-BR");

export default function PackModal({ project, onClose }: { project: Project; onClose: () => void }) {
  const select = useStore((s) => s.select);
  const showToast = useStore((s) => s.showToast);
  const [audit, setAudit] = useState<PackAuditReport | null>(null);
  const [loading, setLoading] = useState(true);
  const [fmt, setFmt] = useState(project.settings.export || "glb");
  const [withIcons, setWithIcons] = useState(true);
  const [clipsCsv, setClipsCsv] = useState("");
  const [exporting, setExporting] = useState(false);
  const [result, setResult] = useState<ExportPackResult | null>(null);
  const target = project.settings.target || "roblox";
  const rules = project.settings.rules ?? [];

  useEffect(() => {
    let alive = true;
    setLoading(true);
    auditProject(project.id, target)
      .then((r) => alive && setAudit(r))
      .catch((e) => alive && showToast((e as Error).message))
      .finally(() => alive && setLoading(false));
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => {
      alive = false;
      window.removeEventListener("keydown", onKey);
    };
  }, [project.id, target, onClose, showToast]);

  const runExport = async () => {
    setExporting(true);
    setResult(null);
    try {
      const clips = clipsCsv.split(",").map((c) => c.trim()).filter(Boolean);
      const res = await exportPack(project.id, { fmt, target, with_icons: withIcons, clips });
      setResult(res);
      showToast(`Pacote exportado (${res.asset_count} assets).`, "ok");
    } catch (e) {
      showToast((e as Error).message);
    } finally {
      setExporting(false);
    }
  };

  return (
    <div className="modal-backdrop" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="modal pack-modal" role="dialog" aria-modal="true" aria-labelledby="pack-title">
        <header>
          <h2 id="pack-title">Pacote · {project.name}</h2>
          <button type="button" className="icon-btn" onClick={onClose} aria-label="Fechar">
            <IconX />
          </button>
        </header>
        <div className="modal-body">
          {loading ? (
            <p className="hint">Auditando assets do projeto…</p>
          ) : audit ? (
            <>
              <div className="pack-kpis">
                <div className={`pack-grade grade-${audit.grade.toLowerCase()}`}>
                  <b>{audit.grade}</b>
                  <span className="num">{audit.score}/100</span>
                </div>
                <div className="pack-stat"><span className="hint">Assets</span><b className="num">{audit.asset_count}</b></div>
                <div className="pack-stat"><span className="hint">Triângulos</span><b className="num">{fmtN(audit.total_tris)}</b></div>
                <div className="pack-stat"><span className="hint">VRAM est.</span><b className="num">{audit.estimated_tex_vram_mb.toFixed(1)} MB</b></div>
                <div className="pack-stat"><span className="hint">PBR</span><b className="num">{Math.round(audit.pbr_ready_pct)}%</b></div>
                <div className="pack-stat"><span className="hint">Sockets</span><b className="num">{audit.sockets_total}</b></div>
              </div>
              {rules.length > 0 && (
                <div className="pack-rules">
                  <span className="opt-label">Regras do projeto ({rules.length})</span>
                  <ul>{rules.map((r, i) => <li key={i}>{r}</li>)}</ul>
                </div>
              )}
              {audit.warnings.length > 0 ? (
                <div className="pack-warnings">
                  <span className="opt-label">Alertas ({audit.warnings.length})</span>
                  <div className="pack-warn-list">
                    {audit.warnings.slice(0, 12).map((w, i) => (
                      <button
                        key={`${w.job_id}-${i}`}
                        type="button"
                        className="pack-warn-item"
                        onClick={() => {
                          select(w.job_id);
                          onClose();
                        }}
                      >
                        <b>{w.title || w.job_id.slice(0, 8)}</b>
                        <span className="hint">{w.msg}</span>
                      </button>
                    ))}
                  </div>
                </div>
              ) : (
                <p className="hint">Nenhum alerta técnico para {TARGET_LABEL[target] ?? target}.</p>
              )}
            </>
          ) : (
            <p className="hint">Sem dados de auditoria.</p>
          )}

          <div className="pack-export">
            <div className="opt-row">
              <span className="opt-label">Formato</span>
              <select className="input narrow" value={fmt} onChange={(e) => setFmt(e.target.value)} aria-label="Formato de exportação">
                {EXPORTS.map((e) => (
                  <option key={e.fmt} value={e.fmt}>{e.label}</option>
                ))}
              </select>
            </div>
            <div className="opt-row">
              <span className="opt-label">Filtrar clips <span className="opt">opcional</span></span>
              <input className="input" placeholder="ex.: Idle, Walk, Run, Die" value={clipsCsv} onChange={(e) => setClipsCsv(e.target.value)} />
            </div>
            <label className="toggle">
              <input type="checkbox" role="switch" checked={withIcons} onChange={(e) => setWithIcons(e.target.checked)} />
              <span className="switch" aria-hidden />
              <span className="toggle-text">Gerar ícones 2D RGBA<small>icons/*.png (256 px transparente) + manifest.json</small></span>
            </label>
            {result && (
              <div className="pack-done">
                <b>{result.asset_count} assets prontos</b>
                <span className="hint mono">{result.path}</span>
              </div>
            )}
          </div>
        </div>
        <footer>
          <div className="spacer" />
          <button type="button" className="btn ghost" onClick={onClose}>Fechar</button>
          <button type="button" className="btn accent" disabled={exporting || !audit?.asset_count} onClick={runExport}>
            <IconDownload size={14} /> {exporting ? "Exportando…" : "Exportar pacote"}
          </button>
        </footer>
      </div>
    </div>
  );
}
