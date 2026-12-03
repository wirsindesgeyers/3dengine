import { useCallback, useEffect, useRef, useState } from "react";
import { cancelDownload, getSetup, putSetup, startDownload } from "../../lib/api";
import { useStore } from "../../lib/store";
import type { ModelPack, SetupCheck, SetupStatus } from "../../lib/types";
import { IconCheck, IconX } from "../../ui/icons";

const STEPS = ["Sistema", "Modelos", "Extras"] as const;
const HUNYUAN_LICENSE = "https://github.com/Tencent-Hunyuan/Hunyuan3D-2/blob/main/LICENSE";

const gb = (bytes = 0) => (bytes / 1e9).toFixed(bytes >= 1e10 ? 0 : 1);
const memGb = (mb?: number | null) => `${Math.round((mb ?? 0) / 1024)} GB`;

/** First-run setup: checks the machine, picks a model pack, downloads it, points to the extras. */
export default function SetupWizard() {
  const open = useStore((s) => s.setupOpen);
  const setOpen = useStore((s) => s.setSetupOpen);
  const status = useStore((s) => s.setup);
  const setSetup = useStore((s) => s.setSetup);
  const setSettingsOpen = useStore((s) => s.setSettingsOpen);
  const showToast = useStore((s) => s.showToast);
  const [step, setStep] = useState(0);
  const [busy, setBusy] = useState(false);
  const headingRef = useRef<HTMLHeadingElement>(null);

  const refresh = useCallback(() => getSetup().then(setSetup).catch((e) => showToast((e as Error).message)), [setSetup, showToast]);

  useEffect(() => {
    if (!open) return;
    setStep(0);
    refresh();
  }, [open, refresh]);

  // the download runs on the server; follow it while this screen is open
  const downloading = status?.download.status === "running";
  useEffect(() => {
    if (!open || !downloading) return;
    const t = window.setInterval(refresh, 1000);
    return () => window.clearInterval(t);
  }, [open, downloading, refresh]);

  useEffect(() => {
    if (open) headingRef.current?.focus();
  }, [open, step]);

  if (!open || !status) return null;

  const close = async (markDone: boolean) => {
    if (markDone && !status.done) {
      try {
        setSetup(await putSetup({ done: true }));
      } catch (e) {
        showToast((e as Error).message);
      }
    }
    setOpen(false);
  };

  const choose = async (pack: string) => {
    if (pack === status.pack && status.pack_chosen) return;
    setBusy(true);
    try {
      setSetup(await putSetup({ pack }));
    } catch (e) {
      showToast((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const openSettings = () => {
    setOpen(false);
    setSettingsOpen(true);
  };

  return (
    <div className="modal-backdrop" onMouseDown={(e) => e.target === e.currentTarget && !downloading && close(false)}>
      <div className="modal setup" role="dialog" aria-modal="true" aria-labelledby="setup-title">
        <header>
          <h2 id="setup-title" ref={headingRef} tabIndex={-1}>
            {status.done ? "Instalação e modelos" : "Bem-vindo ao 3dengine"}
          </h2>
          <button className="icon-btn" onClick={() => close(false)} aria-label="Fechar"><IconX /></button>
        </header>
        <ol className="setup-steps" aria-label="Etapas">
          {STEPS.map((name, i) => (
            <li key={name}>
              <button aria-current={i === step ? "step" : undefined} className={i < step ? "past" : ""} onClick={() => setStep(i)}>
                <span className="setup-step-n">{i + 1}</span>
                {name}
              </button>
            </li>
          ))}
        </ol>
        <div className="modal-body">
          {step === 0 && <SystemStep status={status} onRecheck={refresh} />}
          {step === 1 && <PackStep status={status} busy={busy} onChoose={choose} onRefresh={refresh} />}
          {step === 2 && <ExtrasStep status={status} onOpenSettings={openSettings} />}
        </div>
        <footer>
          {!status.done ? (
            <button className="btn ghost" onClick={() => close(true)}>Pular por agora</button>
          ) : (
            <span className="hint">Mude o pacote quando quiser; os modelos baixados ficam no disco.</span>
          )}
          <span className="spacer" />
          {step > 0 && <button className="btn" onClick={() => setStep(step - 1)}>Voltar</button>}
          {step < STEPS.length - 1 ? (
            <button className="btn accent" onClick={() => setStep(step + 1)}>Continuar</button>
          ) : (
            <button className="btn accent" onClick={() => close(true)}>{status.ready ? "Começar a criar" : "Concluir"}</button>
          )}
        </footer>
      </div>
    </div>
  );
}

function SystemStep({ status, onRecheck }: { status: SetupStatus; onRecheck: () => void }) {
  const hw = status.hardware;
  const required = status.checks.filter((c) => c.required);
  const optional = status.checks.filter((c) => !c.required);
  return (
    <section>
      <p className="setup-lead">
        Tudo roda neste computador: a imagem vira um modelo 3D na sua placa de vídeo, sem nuvem. Primeiro, o que a máquina tem.
      </p>
      <dl className="hw">
        <div><dt>Placa de vídeo</dt><dd>{hw.gpu ?? "não encontrada"}</dd></div>
        <div><dt>VRAM</dt><dd className="num">{hw.vram_total_mb ? memGb(hw.vram_total_mb) : "—"}</dd></div>
        <div><dt>RAM</dt><dd className="num">{memGb(hw.ram_total_mb)}</dd></div>
        <div><dt>Disco livre</dt><dd className="num">{hw.disk_free_gb} GB</dd></div>
      </dl>
      <h3 className="setup-h">Necessário</h3>
      <CheckList items={required} />
      <h3 className="setup-h">Opcional</h3>
      <CheckList items={optional} />
      <button className="btn sm" onClick={onRecheck}>Verificar de novo</button>
    </section>
  );
}

function CheckList({ items }: { items: SetupCheck[] }) {
  return (
    <ul className="check-list" role="list">
      {items.map((c) => {
        const state = c.ok ? "ok" : c.required ? "bad" : "off";
        return (
          <li key={c.id} className={`check-row ${state}`}>
            <span className="check-icon" aria-hidden>{c.ok ? <IconCheck size={13} /> : c.required ? <IconX size={13} /> : "–"}</span>
            <div>
              <div className="check-label">
                <b>{c.label}</b>
                <span className="sr-only">{c.ok ? "ok" : c.required ? "faltando" : "não configurado"}</span>
                <span className="check-detail">{c.detail}</span>
              </div>
              {c.fix && <p className="check-fix">{c.fix}</p>}
            </div>
          </li>
        );
      })}
    </ul>
  );
}

function PackStep({ status, busy, onChoose, onRefresh }: {
  status: SetupStatus; busy: boolean; onChoose: (id: string) => void; onRefresh: () => void;
}) {
  const showToast = useStore((s) => s.showToast);
  const selected = status.packs.find((p) => p.id === status.pack) ?? status.packs[1];
  const dl = status.download;
  const running = dl.status === "running";
  const dlForThis = dl.pack === selected.id;

  const download = async () => {
    try {
      await startDownload(selected.id);
      onRefresh();
    } catch (e) {
      showToast((e as Error).message);
    }
  };
  const cancel = async () => {
    await cancelDownload().catch(() => undefined);
    onRefresh();
  };

  return (
    <section>
      <p className="setup-lead">
        Escolha um pacote de modelos. O <b>Padrão</b> é o que foi testado de ponta a ponta; os outros dois são ajustes recomendados
        para placas menores ou maiores.
      </p>
      <div className="pack-list" role="radiogroup" aria-label="Pacote de modelos">
        {status.packs.map((p) => (
          <PackCard key={p.id} pack={p} checked={p.id === selected.id} recommended={p.id === status.recommended}
            disabled={busy || running} onChoose={() => onChoose(p.id)} />
        ))}
      </div>

      <div className="dl-box" aria-live="polite">
        {selected.installed ? (
          <p className="ok"><IconCheck size={13} /> Todos os modelos do pacote {selected.label} estão baixados.</p>
        ) : running && dlForThis ? (
          <>
            <div className="dl-head">
              <span>
                Baixando {dl.index ?? 0}/{dl.count ?? "?"} · <span className="num">{gb(dl.done_bytes)} / {gb(dl.total_bytes)} GB</span>
              </span>
              <button className="btn sm" onClick={cancel}>Cancelar</button>
            </div>
            <div className="meter big" role="progressbar" aria-valuemin={0} aria-valuemax={100}
              aria-valuenow={Math.round(100 * (dl.done_bytes ?? 0) / Math.max(1, dl.total_bytes ?? 0))}>
              <i style={{ transform: `scaleX(${(dl.done_bytes ?? 0) / Math.max(1, dl.total_bytes ?? 1)})` }} />
            </div>
            <p className="hint mono">{dl.msg ?? dl.file ?? ""}</p>
          </>
        ) : (
          <>
            <div className="dl-head">
              <span>Faltam <b className="num">{selected.missing_gb} GB</b> para o pacote {selected.label}.</span>
              <button className="btn accent sm" onClick={download} disabled={running}>Baixar modelos</button>
            </div>
            {dl.status === "error" && dlForThis && <p className="err">{dl.msg}</p>}
            {dl.status === "cancelled" && dlForThis && <p className="hint">{dl.msg}</p>}
            <p className="hint">
              Os modelos Hunyuan3D usam a <a className="link" href={HUNYUAN_LICENSE} target="_blank" rel="noreferrer">Tencent Hunyuan
              Community License</a>, que não vale na União Europeia, no Reino Unido e na Coreia do Sul. Ao baixar, você aceita essa licença.
              Se parar no meio, o que já terminou fica salvo.
            </p>
          </>
        )}
        {dl.status === "done" && dlForThis && selected.installed && <p className="hint">{dl.msg}</p>}
      </div>
    </section>
  );
}

function PackCard({ pack: p, checked, recommended, disabled, onChoose }: {
  pack: ModelPack; checked: boolean; recommended: boolean; disabled: boolean; onChoose: () => void;
}) {
  return (
    <div className={`pack${checked ? " on" : ""}`}>
      <button className="pack-pick" role="radio" aria-checked={checked} disabled={disabled && !checked} onClick={onChoose}>
        <span className="pack-head">
          <b>{p.label}</b>
          {p.tested && <span className="badge ok">Testado</span>}
          {recommended && <span className="badge accent">Para esta máquina</span>}
          <span className="spacer" />
          <span className={`num ${p.installed ? "ok" : "muted"}`}>{p.installed ? "baixado" : `${p.size_gb} GB`}</span>
        </span>
        <span className="pack-summary">{p.summary}</span>
        <span className="pack-hw">{p.hardware}</span>
      </button>
      {checked && (
        <ul className="pack-models" role="list">
          {p.models.map((m) => (
            <li key={m.id}>
              <span className={m.installed ? "ok" : "muted"} aria-hidden>{m.installed ? "✓" : "·"}</span>
              <span>{m.label}</span>
              <span className="muted">{m.role}</span>
              <span className="num muted">{m.size_gb.toFixed(1)} GB</span>
            </li>
          ))}
          {p.notes.map((n) => <li key={n} className="pack-note">{n}</li>)}
        </ul>
      )}
    </div>
  );
}

function ExtrasStep({ status, onOpenSettings }: { status: SetupStatus; onOpenSettings: () => void }) {
  const by = Object.fromEntries(status.checks.map((c) => [c.id, c]));
  const missing = status.checks.filter((c) => c.required && !c.ok);
  const extras = [
    { c: by.blender, what: "Esqueleto automático, animações e exportar para Roblox, Godot, FBX, OBJ, USDZ e STL." },
    { c: by.llm, what: "Sua chave (BYOK) para entender pedidos livres, inspecionar juntas/acessórios com Visão e melhorar prompts. Gemini, OpenAI, Claude ou Ollama local." },
    { c: by.image, what: "Sua chave (BYOK) para gerar modelos a partir de texto, redesenhar referências e usar o visual geométrico. OpenAI ou Gemini." },
  ].filter((x) => x.c);
  return (
    <section>
      <p className="setup-lead">
        A geração 3D é 100% local e já funciona sem nuvem. Conecte sua própria chave de API ou Blender para liberar criação por texto, conversa inteligente e esqueleto:
      </p>
      <ul className="check-list" role="list">
        {extras.map(({ c, what }) => (
          <li key={c.id} className={`check-row ${c.ok ? "ok" : "off"}`}>
            <span className="check-icon" aria-hidden>{c.ok ? <IconCheck size={13} /> : "–"}</span>
            <div>
              <div className="check-label"><b>{c.label}</b><span className="check-detail">{c.detail}</span></div>
              <p className="check-fix">{what}</p>
            </div>
          </li>
        ))}
      </ul>
      <button className="btn sm accent" onClick={onOpenSettings}>Configurar chaves de IA e Blender</button>
      <div className={`setup-summary ${missing.length ? "bad" : "ok"}`}>
        {missing.length ? (
          <>
            <b>Ainda falta:</b> {missing.map((c) => c.label).join(", ")}. Você pode concluir agora e voltar aqui por
            Ajustes → Instalação e modelos.
          </>
        ) : (
          <><b>Tudo pronto.</b> Crie um projeto, solte uma imagem e o modelo 3D aparece em cerca de um minuto.</>
        )}
      </div>
    </section>
  );
}
