import { useEffect, useState, type ReactNode } from "react";
import { createProject, deleteProject, updateProject } from "../../lib/api";
import { ENGINES, ENGINE_HINT, KINDS, LOOKS, TARGETS, WEIGHTS, lookOf, type LookFields } from "../../lib/presets";
import { useStore } from "../../lib/store";
import type { ProjectSettings, Target } from "../../lib/types";
import { Disclosure } from "../../ui/Controls";
import { IconX } from "../../ui/icons";

type Draft = Omit<ProjectSettings, "export">;

/** Mirrors the server's defaults per destination (backend/app/projects.py TARGETS). */
const TARGET_LOOK: Record<Target, string> = { roblox: "jogo", godot: "realista", unity: "realista", unreal: "realista", print3d: "forma", free: "realista" };
const TARGET_DEFAULTS = (t: Target): Pick<Draft, "kind"> & LookFields => ({
  kind: t === "print3d" ? "print3d" : "",
  ...LOOKS.find((l) => l.id === TARGET_LOOK[t])!.set,
});

const blank = (target: Target = "roblox"): Draft => ({
  target,
  style: "",
  rig: false,
  height_m: null,
  ai_back: false,
  faithful: true,
  engine: "auto",
  ...TARGET_DEFAULTS(target),
});

export default function ProjectDialog() {
  const state = useStore((s) => s.projectDialog);
  const setState = useStore((s) => s.setProjectDialog);
  const project = useStore((s) => (s.projectDialog?.mode === "edit" ? s.projects[s.projectDialog.id] : null));
  const openProject = useStore((s) => s.openProject);
  const showToast = useStore((s) => s.showToast);
  const imageAI = useStore((s) => !!s.settings?.status.image);
  const pixal3d = useStore((s) => !!s.settings?.status.pixal3d?.available);
  const [name, setName] = useState("");
  const [draft, setDraft] = useState<Draft>(blank());
  const [height, setHeight] = useState("");
  const [rulesText, setRulesText] = useState("");
  const [saving, setSaving] = useState(false);
  const [armed, setArmed] = useState(false);

  const editing = state?.mode === "edit";
  useEffect(() => {
    if (!state) return;
    setArmed(false);
    setSaving(false);
    if (state.mode === "edit" && project) {
      const { export: _e, ...rest } = project.settings;
      setName(project.name);
      setDraft({ ...rest, texture_style: rest.texture_style ?? "", paint: rest.paint ?? "", candidates: rest.candidates ?? 1, silhouette_refine: rest.silhouette_refine ?? true, engine: rest.engine ?? "auto", rules: rest.rules ?? [] });
      setHeight(rest.height_m ? String(rest.height_m) : "");
      setRulesText((rest.rules ?? []).join("\n"));
    } else {
      setName("");
      setDraft(blank());
      setHeight("");
      setRulesText("");
    }
    // only when the dialog opens, not on every project event while it is open
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [state]);

  useEffect(() => {
    if (!state) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setState(null);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [state, setState]);

  if (!state || (editing && !project)) return null;
  const set = (patch: Partial<Draft>) => setDraft((d) => ({ ...d, ...patch }));
  const pickTarget = (t: Target) => set({ target: t, ...TARGET_DEFAULTS(t) });

  const save = async () => {
    const n = name.trim();
    if (!n) return showToast("Dê um nome ao projeto.");
    const h = parseFloat(height.replace(",", "."));
    const rules = rulesText.split("\n").map((r) => r.trim().slice(0, 160)).filter(Boolean).slice(0, 20);
    const settings = { ...draft, height_m: Number.isFinite(h) && h > 0 ? h : null, rules };
    setSaving(true);
    try {
      if (editing && project) {
        await updateProject(project.id, { name: n, settings });
        showToast("Projeto atualizado.", "ok");
      } else {
        const p = await createProject(n, settings);
        useStore.getState().upsertProject(p);
        openProject(p.id);
      }
      setState(null);
    } catch (e) {
      showToast((e as Error).message);
      setSaving(false);
    }
  };

  const remove = async () => {
    if (!project) return;
    if (!armed) return setArmed(true);
    try {
      await deleteProject(project.id);
      useStore.getState().removeProject(project.id);
      setState(null);
      showToast("Projeto apagado.", "ok");
    } catch (e) {
      showToast((e as Error).message);
      setArmed(false);
    }
  };

  return (
    <div className="modal-backdrop" onMouseDown={(e) => e.target === e.currentTarget && setState(null)}>
      <form
        className="modal project-dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby="pd-title"
        onSubmit={(e) => {
          e.preventDefault();
          save();
        }}
      >
        <header>
          <h2 id="pd-title">{editing ? "Ajustes do projeto" : "Novo projeto"}</h2>
          <button type="button" className="icon-btn" onClick={() => setState(null)} aria-label="Fechar">
            <IconX />
          </button>
        </header>
        <div className="modal-body">
          <div className="field">
            <label className="label" htmlFor="pd-name">Nome</label>
            <input id="pd-name" className="input" autoFocus={!editing} maxLength={80} placeholder="ex.: Jogo de terror PSX"
              value={name} onChange={(e) => setName(e.target.value)} />
          </div>

          <fieldset className="field">
            <legend className="label">Para onde vão os modelos</legend>
            <div className="target-list" role="radiogroup" aria-label="Destino">
              {TARGETS.map((t) => (
                <button type="button" role="radio" key={t.id} aria-checked={draft.target === t.id}
                  className={`target${draft.target === t.id ? " on" : ""}`} onClick={() => pickTarget(t.id)}>
                  <b>{t.label}</b>
                  <span>{t.hint}</span>
                </button>
              ))}
            </div>
          </fieldset>

          <div className="field">
            <label className="label" htmlFor="pd-style">Estilo visual <span className="opt">opcional</span></label>
            <textarea id="pd-style" className="input" rows={2} maxLength={300}
              placeholder="ex.: PSX, texturas granuladas, cores frias, proporções realistas"
              value={draft.style} onChange={(e) => set({ style: e.target.value })} />
            <div className="hint">Vale para o que a IA desenhar a partir de texto. Modelos feitos de uma imagem sua mantêm o visual dela.</div>
          </div>

          <div className="field">
            <label className="label" htmlFor="pd-rules">Regras do projeto <span className="opt">opcional · 1 por linha (máx. 20)</span></label>
            <textarea id="pd-rules" className="input" rows={3}
              placeholder={"ex.: manter metálico <= 0.25 em orgânicos\nexportar Idle,Walk,Run,Die"}
              value={rulesText} onChange={(e) => setRulesText(e.target.value)} />
            <div className="hint">Lembradas pelo agente no QA (verify_asset) e incluídas no manifest.json do pacote.</div>
          </div>

          {editing && (
            <div className="defaults">
              <div className="defaults-title">Padrões de criação</div>
              <p className="hint">Toda criação do projeto começa assim. Dá para mudar em cada uma pelo botão de ajustes da conversa.</p>
              <LookPicker value={draft} onPick={(f) => set(f)} />
              <Row label="Tipo">
                <KindPicker value={draft.kind} onPick={(kind, rig) => set(rig === null ? { kind } : { kind, rig })} />
              </Row>
              {pixal3d && (
                <>
                  <Row label="Motor">
                    <Seg value={draft.engine ?? "auto"} options={ENGINES} onChange={(v) => set({ engine: v })} />
                  </Row>
                  <p className="hint">{ENGINE_HINT[draft.engine ?? "auto"]}</p>
                </>
              )}
              <div className="toggles">
                <Toggle checked={draft.rig} onChange={(v) => set({ rig: v })} label="Esqueleto para animar" hint="Para personagens e criaturas de pé" />
              </div>
              <Disclosure label="Mais opções">
                <Row label="Peso">
                  <Seg value={draft.target_tris} options={WEIGHTS} onChange={(v) => set({ target_tris: v })} />
                </Row>
                <Row label="Forma 3D">
                  <Seg
                    value={draft.candidates ?? 1}
                    options={[
                      { value: 1, label: "1x rápida" },
                      { value: 3, label: "3x melhor" },
                      { value: 4, label: "4x segura" },
                    ]}
                    onChange={(v) => set({ candidates: v })}
                  />
                </Row>
                <Row label="Altura">
                  <input className="input narrow" inputMode="decimal" placeholder="manter" value={height} onChange={(e) => setHeight(e.target.value)} aria-label="Altura real em metros" />
                  <span className="unit">m</span>
                </Row>
                <div className="toggles">
                  <Toggle checked={draft.silhouette_refine ?? true} onChange={(v) => set({ silhouette_refine: v })}
                    label="Ajustar bordas à imagem" hint="Alinha o contorno da malha sem deformar profundidade" />
                  {draft.texture_size > 0 && (
                    <>
                      <Toggle checked={draft.faithful} onChange={(v) => set({ faithful: v })} label="Manter as cores da imagem" hint="Desligue para fotos com luz forte" />
                      <Toggle checked={draft.ai_back && imageAI} disabled={!imageAI} onChange={(v) => set({ ai_back: v })} label={draft.paint === "faces" ? "Folha única dos lados (1 chamada)" : "Desenhar as costas com IA"}
                        hint={!imageAI ? "Precisa de um gerador de imagem em Ajustes"
                          : draft.paint === "faces" ? "Uma folha com os 4 lados vira a textura direta (~5x mais rápido e consistente)"
                          : "A IA de imagem cria a vista de trás"} />
                    </>
                  )}
                </div>
              </Disclosure>
            </div>
          )}

          {editing && project && (
            <div className="danger">
              <div>
                <b>Apagar projeto</b>
                <span>Apaga também {project.count === 1 ? "o modelo" : `os ${project.count} modelos`} e as conversas. Não dá para desfazer.</span>
              </div>
              <button type="button" className={`btn danger${armed ? " armed" : ""}`} onClick={remove} onBlur={() => setArmed(false)}>
                {armed ? "Confirmar" : "Apagar"}
              </button>
            </div>
          )}
        </div>
        <footer>
          <div className="spacer" />
          <button type="button" className="btn ghost" onClick={() => setState(null)}>Cancelar</button>
          <button type="submit" className="btn accent" disabled={saving || !name.trim()}>
            {saving ? "Salvando…" : editing ? "Salvar" : "Criar projeto"}
          </button>
        </footer>
      </form>
    </div>
  );
}

function Row({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="opt-row">
      <span className="opt-label">{label}</span>
      <div className="opt-ctl">{children}</div>
    </div>
  );
}

/** The one visual choice: texture, retro style, weight, faceting and shape detail together. */
export function LookPicker({ value, onPick }: { value: LookFields; onPick: (f: LookFields) => void }) {
  const current = lookOf(value);
  const imageAI = useStore((s) => !!s.settings?.status.image);
  return (
    <div className="look-grid" role="radiogroup" aria-label="Visual">
      {LOOKS.map((l) => {
        const off = !!l.needsImageAI && !imageAI && current !== l.id;
        return (
          <button type="button" role="radio" key={l.id} className="look" aria-checked={current === l.id} disabled={off}
            title={off ? "Precisa de um gerador de imagem em Ajustes" : undefined} onClick={() => onPick(l.set)}>
            <b>{l.label}</b>
            <span>{off ? "Precisa de um gerador de imagem em Ajustes" : l.hint}</span>
          </button>
        );
      })}
    </div>
  );
}

/** What the model is; characters and creatures switch the skeleton on, objects off. */
export function KindPicker({ value, onPick }: { value: string; onPick: (kind: string, rig: boolean | null) => void }) {
  return (
    <Seg value={KINDS.some((k) => k.id === value) ? value : ""} options={KINDS.map((k) => ({ value: k.id as string, label: k.label }))}
      onChange={(v) => onPick(v, KINDS.find((k) => k.id === v)?.rig ?? null)} />
  );
}

export function Seg<T extends string | number>({ value, options, onChange }: {
  value: T;
  options: readonly { value: T; label: string }[];
  onChange: (v: T) => void;
}) {
  return (
    <div className="seg" role="radiogroup">
      {options.map((o) => (
        <button type="button" role="radio" key={String(o.value)} aria-checked={value === o.value} onClick={() => onChange(o.value)}>
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function Toggle({ checked, onChange, label, hint, disabled }: {
  checked: boolean; onChange: (v: boolean) => void; label: string; hint?: string; disabled?: boolean;
}) {
  return (
    <label className={`toggle${disabled ? " disabled" : ""}`}>
      <input type="checkbox" role="switch" checked={checked} disabled={disabled} onChange={(e) => onChange(e.target.checked)} />
      <span className="switch" aria-hidden />
      <span className="toggle-text">
        {label}
        {hint && <small>{hint}</small>}
      </span>
    </label>
  );
}
