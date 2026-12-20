import { useEffect, useRef, useState } from "react";
import { retargetAnimation } from "../../lib/api";
import { GROUPS, clipLabel, isOldClipSet, type ClipInfo } from "../../lib/clips";
import { useStore } from "../../lib/store";
import { Scrubber } from "../../ui/Controls";
import { IconBone, IconChevron, IconPause, IconPlay, IconRepeat, IconStepBack, IconStepFwd, IconX } from "../../ui/icons";
import { useDismiss } from "../../ui/useDismiss";
import { FPS, playhead, useAnim } from "./anim";

const SPEEDS = [0.25, 0.5, 1, 1.5, 2] as const;
const fmtSpeed = (s: number) => `${String(s).replace(".", ",")}×`;

/** Animation player at the bottom of the viewport: pick a clip from a grouped list, then
 *  play/pause, scrub, step frame by frame, slow it down, loop it, show the bones. */
export default function AnimBar({ clips, jobId }: { clips: ClipInfo[]; jobId?: string }) {
  const clip = useStore((s) => s.clip);
  const setClip = useStore((s) => s.setClip);
  const showSkeleton = useStore((s) => s.showSkeleton);
  const toggleSkeleton = useStore((s) => s.toggleSkeleton);
  const { playing, speed, loop, setPlaying, setSpeed, setLoop } = useAnim();
  const [listOpen, setListOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useDismiss(ref, listOpen, () => setListOpen(false));
  const info = clips.find((c) => c.name === clip);

  const pick = (name: string) => {
    setListOpen(false);
    const c = clips.find((x) => x.name === name);
    setLoop(c ? c.loop : true);
    setPlaying(true);
    setClip(name);
  };
  const togglePlay = () => {
    if (!clip) return;
    if (!playing && playhead.duration && playhead.time >= playhead.duration - 1e-3) playhead.seek?.(0); // ended: from the top
    setPlaying(!playing);
  };
  const step = (frames: number) => {
    setPlaying(false);
    const t = Math.min(playhead.duration, Math.max(0, Math.round(playhead.time * FPS + frames) / FPS));
    playhead.seek?.(t);
  };
  const restart = () => {
    playhead.seek?.(0);
    setPlaying(true);
  };

  // Space plays/pauses, arrows step a frame, R restarts, L toggles loop, Esc closes the list
  const keys = useRef({ togglePlay, step, restart, setLoop, loop, clip, listOpen });
  keys.current = { togglePlay, step, restart, setLoop, loop, clip, listOpen };
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).closest("input:not([type=range]), textarea, select, [contenteditable]")) return;
      const k = keys.current;
      if (e.key === "Escape" && k.listOpen) setListOpen(false);
      if (!k.clip || e.ctrlKey || e.metaKey || e.altKey) return;
      if (e.key === " ") {
        e.preventDefault();
        k.togglePlay();
      } else if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
        e.preventDefault();
        k.step(e.key === "ArrowLeft" ? -1 : 1);
      } else if (e.key === "r" || e.key === "R") {
        e.preventDefault();
        k.restart();
      } else if (e.key === "l" || e.key === "L") {
        e.preventDefault();
        k.setLoop(!k.loop);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  return (
    <div className={`anim${clip ? " active" : ""}`} ref={ref}>
      {listOpen && <ClipList clips={clips} current={clip} onPick={pick} jobId={jobId} />}
      <div className="anim-bar glass" role="group" aria-label="Animações">
        {clip ? (
          <>
            <button className="icon-btn sm" onClick={togglePlay} aria-label={playing ? "Pausar" : "Tocar"} title={playing ? "Pausar  Espaço" : "Tocar  Espaço"}>
              {playing ? <IconPause size={14} /> : <IconPlay size={14} />}
            </button>
            <button className="anim-name" aria-expanded={listOpen} onClick={() => setListOpen((o) => !o)} title="Trocar de animação">
              <span>{clipLabel(clip)}</span>
              <IconChevron size={13} />
            </button>
            <Timeline />
            <div className="anim-step">
              <button className="icon-btn sm" onClick={restart} aria-label="Voltar ao início" title="Reiniciar  R">
                <span style={{ fontSize: 11, fontWeight: 600 }}>0</span>
              </button>
              <button className="icon-btn sm" onClick={() => step(-1)} aria-label="Quadro anterior" title="Quadro anterior  ←">
                <IconStepBack size={13} />
              </button>
              <button className="icon-btn sm" onClick={() => step(1)} aria-label="Próximo quadro" title="Próximo quadro  →">
                <IconStepFwd size={13} />
              </button>
            </div>
            <div className="seg anim-speed" role="radiogroup" aria-label="Velocidade">
              {SPEEDS.map((s) => (
                <button key={s} role="radio" aria-checked={speed === s} onClick={() => setSpeed(s)} title={s === 1 ? "Velocidade normal" : "Câmera lenta"}>
                  {fmtSpeed(s)}
                </button>
              ))}
            </div>
            <button className="icon-btn sm" aria-pressed={loop} onClick={() => setLoop(!loop)} aria-label="Repetir"
              title={loop ? "Repetindo: clique para tocar uma vez" : info && !info.loop ? "Toca uma vez (termina numa pose)" : "Toca uma vez"}>
              <IconRepeat size={14} />
            </button>
            <span className="anim-sep" aria-hidden />
            <button className="icon-btn sm" aria-pressed={showSkeleton} onClick={toggleSkeleton} aria-label="Mostrar os ossos" title="Mostrar os ossos">
              <IconBone size={15} />
            </button>
            <button className="icon-btn sm" onClick={() => setClip(null)} aria-label="Parar" title="Parar e voltar à pose de descanso">
              <IconX size={14} />
            </button>
          </>
        ) : (
          <>
            <button className="anim-open" aria-expanded={listOpen} onClick={() => setListOpen((o) => !o)} disabled={!clips.length}>
              <IconPlay size={12} />
              <span>Animações</span>
              {clips.length > 0 && <span className="anim-count">{clips.length}</span>}
            </button>
            <span className="anim-sep" aria-hidden />
            <button className="icon-btn sm" aria-pressed={showSkeleton} onClick={toggleSkeleton} aria-label="Mostrar os ossos" title="Mostrar os ossos">
              <IconBone size={15} />
            </button>
          </>
        )}
      </div>
    </div>
  );
}

function ClipList({ clips, current, onPick, jobId }: { clips: ClipInfo[]; current: string | null; onPick: (n: string) => void; jobId?: string }) {
  const showToast = useStore((s) => s.showToast);
  const fileRef = useRef<HTMLInputElement>(null);
  const [importing, setImporting] = useState(false);

  const onFile = async (f: File | undefined) => {
    if (!f || !jobId) return;
    setImporting(true);
    try {
      const res = await retargetAnimation(jobId, f);
      const a = document.createElement("a");
      a.href = res.model_url;
      a.download = `${res.clip}.glb`;
      a.click();
      showToast(`Animação "${res.clip}" retargetada (${res.frames} frames)!`, "ok");
    } catch (e) {
      showToast((e as Error).message);
    } finally {
      setImporting(false);
    }
  };

  return (
    <div className="menu anim-list" role="dialog" aria-label="Escolher animação">
      {GROUPS.map((g) => {
        const items = clips.filter((c) => c.group === g.id);
        if (!items.length) return null;
        return (
          <section key={g.id}>
            <h4 title={g.hint}>{g.label}</h4>
            <div className="anim-chips">
              {items.map((c) => (
                <button key={c.name} aria-pressed={c.name === current} onClick={() => onPick(c.name)}
                  title={c.frames ? `${(c.frames / FPS).toFixed(1).replace(".", ",")} s${c.loop ? "" : " · termina numa pose"}` : undefined}>
                  {clipLabel(c.name)}
                </button>
              ))}
            </div>
            {g.hint && <p className="hint">{g.hint}</p>}
          </section>
        );
      })}
      {isOldClipSet(clips) && (
        <p className="anim-old">Esqueleto antigo, com só {clips.length} animações. Peça <b>“refaz o esqueleto”</b> na conversa para ganhar as novas (cabeça, gestos, teste de articulações).</p>
      )}
      {jobId && (
        <div className="anim-import-row">
          <button type="button" className="chip-btn" disabled={importing} onClick={() => fileRef.current?.click()}
            title="Importar e retargetar animação .bvh ou Mixamo .fbx para o esqueleto R15">
            {importing ? "Retargetando…" : "Importar .bvh / Mixamo .fbx"}
          </button>
          <input ref={fileRef} type="file" hidden accept=".bvh,.fbx"
            onChange={(e) => { onFile(e.target.files?.[0]); e.target.value = ""; }} />
        </div>
      )}
    </div>
  );
}

/** Custom timeline scrubber: reads playhead every frame and updates CSS vars directly. */
function Timeline() {
  const track = useRef<HTMLDivElement | null>(null);
  const maxRef = useRef(1);
  const label = useRef<HTMLSpanElement>(null);
  const dragging = useRef(false);
  const setPlaying = useAnim((s) => s.setPlaying);

  useEffect(() => {
    let raf = 0;
    let last = "";
    const tick = () => {
      const el = track.current;
      if (el && playhead.duration > 0) {
        maxRef.current = playhead.duration;
        const total = Math.round(playhead.duration * FPS);
        const frame = Math.min(total, Math.round(playhead.time * FPS));
        const pct = Math.max(0, Math.min(1, playhead.time / playhead.duration));
        el.style.setProperty("--p", String(pct));
        el.setAttribute("aria-valuemax", String(playhead.duration));
        el.setAttribute("aria-valuenow", String(playhead.time));
        const sec = playhead.time.toFixed(1).replace(".", ",");
        const text = `${frame}/${total} · ${sec}s`;
        if (text !== last && label.current) label.current.textContent = last = text;
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, []);

  return (
    <div className="anim-time">
      <Scrubber
        valueRef={track}
        maxRef={maxRef}
        ariaLabel="Posição na animação"
        onScrubStart={() => {
          dragging.current = true;
          setPlaying(false);
        }}
        onScrub={(t) => {
          setPlaying(false);
          playhead.seek?.(t);
        }}
        onScrubEnd={() => {
          dragging.current = false;
        }}
      />
      <span className="anim-frame num" ref={label} title="Quadro atual / total (30 por segundo)">0 / 0</span>
    </div>
  );
}
