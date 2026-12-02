import { useRef, useState } from "react";
import { useStore } from "../../lib/store";
import { WORKER_LABELS } from "../../lib/types";
import { Toggle } from "../projects/ProjectDialog";
import { useDismiss } from "../../ui/useDismiss";

/** A quiet status pill in the top bar; the machine numbers live in its popover. */
export default function StatusMenu() {
  const t = useStore((s) => s.telemetry);
  const connected = useStore((s) => s.connected);
  const pause = useStore((s) => s.pauseDuringJobs);
  const setPause = useStore((s) => s.setPauseDuringJobs);
  const running = useStore((s) => Object.values(s.jobs).find((j) => j.status === "running"));
  const queued = useStore((s) => Object.values(s.jobs).filter((j) => j.status === "queued").length);
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useDismiss(ref, open, () => setOpen(false));

  const state = !connected ? "off" : running ? "busy" : "idle";
  const label = !connected
    ? "Reconectando…"
    : running
      ? `${running.progress?.label ?? WORKER_LABELS[t?.worker ?? ""] ?? "Gerando"} · ${Math.round(running.progress?.overall ?? 0)}%`
      : "Livre";

  const gb = (mb?: number) => ((mb ?? 0) / 1024).toFixed(1);
  const vram = t?.vram_total_mb ? (t.vram_used_mb ?? 0) / t.vram_total_mb : 0;
  const ram = t?.ram_total_mb ? t.ram_used_mb / t.ram_total_mb : 0;

  return (
    <div className="status" ref={ref}>
      <button className={`status-pill ${state}`} onClick={() => setOpen((o) => !o)} aria-expanded={open} aria-haspopup="dialog">
        <span className="sdot" aria-hidden />
        <span className="status-label">{label}</span>
        {queued > 0 && <span className="status-q">+{queued}</span>}
      </button>
      {open && (
        <div className="menu status-pop from-top-right" role="dialog" aria-label="Estado da máquina">
          <div className="stat-row">
            <span>Servidor</span>
            <b>{connected ? "conectado" : "reconectando"}</b>
          </div>
          <div className="stat-row">
            <span>Trabalhando em</span>
            <b>{t?.worker ? WORKER_LABELS[t.worker] ?? t.worker : "nada"}</b>
          </div>
          <div className="stat-row">
            <span>Na fila</span>
            <b>{queued}</b>
          </div>
          <div className="stat-sep" />
          <Meter label="Vídeo (VRAM)" frac={vram} text={`${gb(t?.vram_used_mb)} / ${gb(t?.vram_total_mb)} GB`} />
          <Meter label="RAM" frac={ram} text={`${gb(t?.ram_used_mb)} / ${gb(t?.ram_total_mb)} GB`} />
          {t?.gpu_temp_c !== undefined && (
            <div className="stat-row">
              <span>GPU</span>
              <b className={t.gpu_temp_c >= 83 ? "crit" : t.gpu_temp_c >= 75 ? "warn" : ""}>
                {t.gpu_temp_c}°C · {t.gpu_util_pct ?? 0}%
              </b>
            </div>
          )}
          <div className="stat-sep" />
          <Toggle checked={pause} onChange={setPause} label="Pausar o 3D durante a geração" hint="Libera a placa de vídeo para a criação" />
        </div>
      )}
    </div>
  );
}

function Meter({ label, frac, text }: { label: string; frac: number; text: string }) {
  const level = frac > 0.95 ? "crit" : frac > 0.85 ? "warn" : "";
  return (
    <div className={`stat-meter ${level}`}>
      <div className="stat-row">
        <span>{label}</span>
        <b>{text}</b>
      </div>
      <div className="meter">
        <i style={{ transform: `scaleX(${Math.min(1, frac)})` }} />
      </div>
    </div>
  );
}
