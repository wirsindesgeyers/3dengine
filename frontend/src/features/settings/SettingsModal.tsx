import { useCallback, useEffect, useState } from "react";
import { cleanStorage, getSettings, getStorage, listProviderModels, putSettings, testSettings, type StorageUsage } from "../../lib/api";
import { useStore } from "../../lib/store";
import type { ProviderKeyEntry, ProviderSettings, Settings } from "../../lib/types";
import { ComboInput, Disclosure, Select } from "../../ui/Controls";
import { IconCheck, IconEye, IconEyeOff, IconX } from "../../ui/icons";

const LLM_NAMES: Record<string, string> = {
  same: "Mesmo do Assistente de IA",
  none: "Desligado",
  anthropic: "Claude (Anthropic)",
  openai: "OpenAI",
  gemini: "Google Gemini",
  openai_compat: "Local / compatível (Ollama, LM Studio)",
};
const PROV_HINTS: Record<string, string> = {
  same: "Reaproveita a mesma chave e modelo do Assistente",
  none: "Desativado para este papel",
  gemini: "Chave Google AI Studio",
  openai: "Chave OpenAI Platform",
  anthropic: "Chave Anthropic Console",
  openai_compat: "Servidor local OpenAI-compatible",
};
const PROV_SHORT: Record<string, string> = {
  gemini: "Google Gemini",
  openai: "OpenAI",
  anthropic: "Anthropic (Claude)",
  openai_compat: "Local (Ollama / LM Studio)",
};
const PROV_CAPABILITIES: Record<string, string> = {
  gemini: "Texto · Visão · Imagem",
  openai: "Texto · Visão · Imagem",
  anthropic: "Texto · Visão",
  openai_compat: "Texto · Visão · endpoint compatível",
};
const KEY_LINKS: Record<string, string> = {
  anthropic: "https://console.anthropic.com/settings/keys",
  openai: "https://platform.openai.com/api-keys",
  gemini: "https://aistudio.google.com/apikey",
};
const LOCAL_PRESETS: { label: string; url: string }[] = [
  { label: "Ollama (:11434)", url: "http://127.0.0.1:11434/v1" },
  { label: "LM Studio (:1234)", url: "http://127.0.0.1:1234/v1" },
];

const EMPTY_PROV: ProviderSettings = { provider: "same", api_key: "", model: "", base_url: "" };

type SettingsTab = "ai" | "models" | "prefs";

type Draft = {
  providers: Record<string, ProviderKeyEntry>;
  llm: ProviderSettings;
  vision: ProviderSettings;
  image: ProviderSettings;
  blender_path: string;
  pixal3d_path: string;
  project_style: string;
};

type ModelCatalog = { models: string[]; text_models: string[]; image_models: string[] };

const roleSummaryLabel = (
  sec: "llm" | "vision" | "image",
  d: Draft,
  cat: Settings["catalog"],
): { active: boolean; text: string } => {
  const raw = d[sec];
  let prov = raw.provider;
  if (sec === "vision" && prov === "same") prov = d.llm.provider;
  if (!prov || prov === "none") return { active: false, text: "Desligado" };
  const pe = d.providers[prov];
  const hasKey = Boolean(pe?.has_key || pe?.api_key?.trim() || raw.has_key || raw.api_key?.trim());
  if (prov !== "openai_compat" && !hasKey) return { active: false, text: `${PROV_SHORT[prov] ?? prov} (sem chave)` };
  const defaults = sec === "image" ? cat.image_models : (cat.vision_models ?? cat.llm_models);
  const model = raw.model || (sec === "vision" && d.vision.provider === "same" ? d.llm.model : "") || defaults[prov] || prov;
  const tag = sec === "vision" && d.vision.provider === "same" ? "Mesmo" : PROV_SHORT[prov] ?? prov;
  return { active: true, text: `${tag} · ${model}` };
};

export default function SettingsModal() {
  const open = useStore((s) => s.settingsOpen);
  const setOpen = useStore((s) => s.setSettingsOpen);
  const settings = useStore((s) => s.settings);
  const setSettings = useStore((s) => s.setSettings);
  const showToast = useStore((s) => s.showToast);
  const setup = useStore((s) => s.setup);
  const setSetupOpen = useStore((s) => s.setSetupOpen);
  const [tab, setTab] = useState<SettingsTab>("ai");
  const [draft, setDraft] = useState<Draft | null>(null);
  const [saving, setSaving] = useState(false);
  const [revealed, setRevealed] = useState<Record<string, boolean>>({});
  const [tests, setTests] = useState<Record<string, { ok: boolean; msg: string } | "…">>({});
  const [modelsByProv, setModelsByProv] = useState<Record<string, ModelCatalog>>({});
  const [loadingModels, setLoadingModels] = useState<Record<string, boolean>>({});

  useEffect(() => {
    if (!open) return;
    setTests({});
    setRevealed({});
    setTab("ai");
    getSettings()
      .then((s) => {
        setSettings(s);
        setDraft(toDraft(s));
      })
      .catch((e) => showToast((e as Error).message));
  }, [open, setSettings, showToast]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, setOpen]);

  const fetchModels = useCallback(async (prov: string) => {
    if (!prov || prov === "none" || prov === "same") return;
    setLoadingModels((m) => ({ ...m, [prov]: true }));
    try {
      const res = await listProviderModels(prov);
      setModelsByProv((m) => ({ ...m, [prov]: res }));
    } catch (e) {
      showToast((e as Error).message);
    } finally {
      setLoadingModels((m) => ({ ...m, [prov]: false }));
    }
  }, [showToast]);

  if (!open || !draft || !settings) return null;
  const cat = settings.catalog;
  const keyProvs = cat.key_providers ?? ["gemini", "openai", "anthropic", "openai_compat"];
  const visionProvs = cat.vision_providers ?? ["same", ...cat.llm_providers];

  const setSec = (sec: "llm" | "vision" | "image", patch: Partial<ProviderSettings>) =>
    setDraft((d) => d && { ...d, [sec]: { ...d[sec], ...patch } });

  const setProvKey = (prov: string, patch: Partial<ProviderKeyEntry>) =>
    setDraft((d) =>
      d && {
        ...d,
        providers: {
          ...d.providers,
          [prov]: { ...(d.providers[prov] ?? { api_key: "", base_url: "" }), ...patch },
        },
      },
    );

  const bindProvider = (base: Draft, prov: string, { force = false }: { force?: boolean } = {}): { next: Draft; bound: string[] } => {
    const next: Draft = {
      ...base,
      llm: { ...base.llm },
      vision: { ...base.vision },
      image: { ...base.image },
    };
    const bound: string[] = [];
    if ((force || next.llm.provider === "none") && cat.llm_providers.includes(prov)) {
      if (next.llm.provider !== prov) {
        next.llm = { ...next.llm, provider: prov, model: "", base_url: "" };
      }
      bound.push("Assistente");
    }
    if ((force || next.vision.provider === "none") && next.llm.provider === prov) {
      next.vision = { ...next.vision, provider: "same", model: "", base_url: "" };
      bound.push("Visão");
    }
    if ((force || next.image.provider === "none") && cat.image_providers.includes(prov)) {
      if (next.image.provider !== prov) {
        next.image = { ...next.image, provider: prov, model: "", base_url: "" };
      }
      bound.push("Imagem");
    }
    return { next, bound };
  };

  const save = async (
    andTest?: "llm" | "vision" | "image" | "blender" | "provider",
    testProv?: string,
    overrideDraft?: Draft,
    notice?: string,
  ) => {
    setSaving(true);
    try {
      let nextDraft = overrideDraft ?? draft;
      let autoBoundMsg = notice ?? "";
      // Auto-bind unassigned roles on the first working provider save so users never hit
      // the trap where a provider key passes ✓ while llm/image are still "none".
      if (andTest === "provider" && testProv && !overrideDraft) {
        const res = bindProvider(nextDraft, testProv, { force: false });
        if (res.bound.length) {
          nextDraft = res.next;
          autoBoundMsg = `Ativado em ${res.bound.join(" + ")}.`;
        }
      }
      const { project_style, ...rest } = nextDraft;
      const s: Settings = await putSettings({ ...rest, defaults: { project_style } });
      setSettings(s);
      setDraft(toDraft(s));
      if (andTest) {
        const key = testProv ? `${andTest}:${testProv}` : andTest;
        setTests((t) => ({ ...t, [key]: "…" }));
        const r = await testSettings(andTest, testProv);
        setTests((t) => ({ ...t, [key]: { ...r, msg: r.ok && autoBoundMsg ? `${r.msg} · ${autoBoundMsg}` : r.msg } }));
        if (testProv && r.ok) void fetchModels(testProv);
      } else {
        showToast("Ajustes salvos.", "ok");
        setOpen(false);
      }
    } catch (e) {
      showToast((e as Error).message);
    } finally {
      setSaving(false);
    }
  };

  const activateProvider = (prov: string) => {
    const { next, bound } = bindProvider(draft, prov, { force: true });
    setDraft(next);
    void save("provider", prov, next, bound.length ? `Ativado em ${bound.join(" + ")}.` : undefined);
  };

  const roleCapLlm = roleSummaryLabel("llm", draft, cat);
  const roleCapVision = roleSummaryLabel("vision", draft, cat);
  const roleCapImage = roleSummaryLabel("image", draft, cat);
  const anyUnboundFor = (prov: string) =>
    (cat.llm_providers.includes(prov) && draft.llm.provider !== prov) ||
    (cat.image_providers.includes(prov) && draft.image.provider !== prov);

  return (
    <div className="modal-backdrop" onMouseDown={(e) => e.target === e.currentTarget && setOpen(false)}>
      <div className="modal settings-modal" role="dialog" aria-modal="true" aria-labelledby="settings-title">
        <header>
          <h2 id="settings-title">Ajustes</h2>
          <button className="icon-btn" onClick={() => setOpen(false)} aria-label="Fechar"><IconX /></button>
        </header>
        <div className="modal-tabs" role="tablist" aria-label="Seções de ajustes">
          <button type="button" role="tab" aria-selected={tab === "ai"} onClick={() => setTab("ai")}>
            IA e Chaves
          </button>
          <button type="button" role="tab" aria-selected={tab === "models"} onClick={() => setTab("models")}>
            Modelos e Disco
          </button>
          <button type="button" role="tab" aria-selected={tab === "prefs"} onClick={() => setTab("prefs")}>
            Estilo e Blender
          </button>
        </div>

        <div className="modal-body">
          {tab === "ai" && (
            <>
              <div className="cap-strip" aria-label="Recursos de IA ativos">
                <span className={`cap-pill ${roleCapLlm.active ? "on" : ""}`}>
                  <b>Assistente</b>
                  <span>{roleCapLlm.text}</span>
                </span>
                <span className={`cap-pill ${roleCapVision.active ? "on" : ""}`}>
                  <b>Visão 3D</b>
                  <span>{roleCapVision.text}</span>
                </span>
                <span className={`cap-pill ${roleCapImage.active ? "on" : ""}`}>
                  <b>Imagem</b>
                  <span>{roleCapImage.text}</span>
                </span>
              </div>

              <section>
                <h3>Suas chaves de API (BYOK)</h3>
                <p className="hint">
                  Cole sua chave abaixo e clique em <b>Salvar e testar</b>. Os papéis ainda desligados são ativados
                  automaticamente — nada sai da sua máquina exceto as chamadas ao provedor escolhido.
                </p>
                <div className="prov-list">
                  {keyProvs.map((prov) => {
                    const entry = draft.providers[prov] ?? { api_key: "", base_url: "" };
                    const testKey = `provider:${prov}`;
                    const canTest = Boolean(entry.has_key || entry.api_key.trim() || prov === "openai_compat");
                    const inUse = draft.llm.provider === prov || draft.image.provider === prov || draft.vision.provider === prov;
                    const show = !!revealed[prov];
                    return (
                      <div className={`prov-card${inUse ? " active" : ""}`} key={prov}>
                        <div className="prov-head">
                          <div className="prov-title">
                            <b>{PROV_SHORT[prov] ?? prov}</b>
                            <span className="prov-caps">{PROV_CAPABILITIES[prov]}</span>
                          </div>
                          <div className="prov-badges">
                            {entry.has_key && <span className="badge ok"><IconCheck size={11} /> Salva</span>}
                            {KEY_LINKS[prov] && (
                              <a className="link" href={KEY_LINKS[prov]} target="_blank" rel="noreferrer">obter chave ↗</a>
                            )}
                          </div>
                        </div>

                        <div className={prov === "openai_compat" ? "grid2" : "prov-row"}>
                          <div className="pass-wrap">
                            <input
                              id={`prov-key-${prov}`}
                              className="input"
                              type={show ? "text" : "password"}
                              autoComplete="off"
                              spellCheck={false}
                              placeholder={
                                entry.has_key
                                  ? "chave salva (digite para trocar)"
                                  : prov === "openai_compat"
                                    ? "chave opcional (vazio p/ local)"
                                    : "cole a chave aqui"
                              }
                              value={entry.api_key}
                              onChange={(e) => setProvKey(prov, { api_key: e.target.value })}
                            />
                            <button
                              type="button"
                              className="pass-eye"
                              aria-label={show ? "Ocultar chave" : "Mostrar chave"}
                              onClick={() => setRevealed((r) => ({ ...r, [prov]: !r[prov] }))}
                            >
                              {show ? <IconEyeOff size={14} /> : <IconEye size={14} />}
                            </button>
                          </div>

                          {prov === "openai_compat" ? (
                            <input
                              className="input"
                              placeholder={cat.base_urls[prov] ?? "http://127.0.0.1:11434/v1"}
                              value={entry.base_url}
                              onChange={(e) => setProvKey(prov, { base_url: e.target.value })}
                            />
                          ) : (
                            <div className="prov-actions">
                              <button
                                className="btn sm"
                                disabled={saving || !canTest || tests[testKey] === "…"}
                                onClick={() => save("provider", prov)}
                              >
                                {tests[testKey] === "…" ? "Testando…" : "Salvar e testar"}
                              </button>
                              {canTest && anyUnboundFor(prov) && (
                                <button
                                  type="button"
                                  className="btn sm ghost"
                                  disabled={saving}
                                  title="Ativa este provedor em Assistente, Visão e Imagem (quando suportado)"
                                  onClick={() => activateProvider(prov)}
                                >
                                  Usar em tudo
                                </button>
                              )}
                            </div>
                          )}
                        </div>

                        {prov === "openai_compat" && (
                          <div className="prov-local-foot">
                            <div className="preset-chips">
                              {LOCAL_PRESETS.map((p) => (
                                <button
                                  key={p.label}
                                  type="button"
                                  className={`chip-btn${entry.base_url === p.url ? " on" : ""}`}
                                  onClick={() => setProvKey("openai_compat", { base_url: p.url })}
                                >
                                  {p.label}
                                </button>
                              ))}
                            </div>
                            <div className="prov-actions">
                              <button
                                className="btn sm"
                                disabled={saving || tests[testKey] === "…"}
                                onClick={() => save("provider", prov)}
                              >
                                {tests[testKey] === "…" ? "Testando…" : "Salvar e testar"}
                              </button>
                              {anyUnboundFor(prov) && (
                                <button type="button" className="btn sm ghost" disabled={saving} onClick={() => activateProvider(prov)}>
                                  Usar em tudo
                                </button>
                              )}
                            </div>
                            <p className="hint" style={{ width: "100%", marginTop: 4 }}>
                              Ollama: a VRAM do LLM é liberada automaticamente antes da GPU 3D. Para histórico maior que 4k tokens sem cortes, defina <code>OLLAMA_CONTEXT_LENGTH=8192</code>.
                            </p>
                          </div>
                        )}

                        {tests[testKey] && tests[testKey] !== "…" && (
                          <p className={`prov-test ${(tests[testKey] as { ok: boolean; msg: string }).ok ? "ok" : "err"}`}>
                            {(tests[testKey] as { ok: boolean; msg: string }).ok ? "✓" : "✗"}{" "}
                            {(tests[testKey] as { ok: boolean; msg: string }).msg}
                          </p>
                        )}
                      </div>
                    );
                  })}
                </div>
              </section>

              <section>
                <Disclosure label="Escolher modelos e misturar provedores (avançado)" defaultOpen={false}>
                  <div className="role-block">
                    <h4>Assistente de IA (texto)</h4>
                    <p className="hint">
                      Entende pedidos livres na conversa ("foca no rosto") e melhora prompts para o 3D.
                    </p>
                    <RoleFields
                      sec="llm"
                      d={draft.llm}
                      providers={cat.llm_providers}
                      provEntry={draft.providers[draft.llm.provider]}
                      set={setSec}
                      setProvKey={setProvKey}
                      defaults={cat.llm_models}
                      urls={cat.base_urls}
                      models={modelsByProv[draft.llm.provider]?.text_models ?? modelsByProv[draft.llm.provider]?.models}
                      loadingModels={loadingModels[draft.llm.provider]}
                      onFetchModels={() => fetchModels(draft.llm.provider)}
                    />
                    {draft.llm.provider !== "none" && (
                      <TestRow onTest={() => save("llm")} result={tests.llm} disabled={saving} />
                    )}
                  </div>

                  <div className="role-block">
                    <h4>Visão (esqueleto e inspeção 3D)</h4>
                    <p className="hint">
                      Analisa vistas ortográficas para diferenciar humanoide/ave/quadrúpede, asas e acessórios como bonés.
                    </p>
                    <RoleFields
                      sec="vision"
                      d={draft.vision}
                      providers={visionProvs}
                      provEntry={draft.providers[draft.vision.provider]}
                      set={setSec}
                      setProvKey={setProvKey}
                      defaults={cat.vision_models ?? cat.llm_models}
                      urls={cat.base_urls}
                      models={modelsByProv[draft.vision.provider]?.text_models ?? modelsByProv[draft.vision.provider]?.models}
                      loadingModels={loadingModels[draft.vision.provider]}
                      onFetchModels={() => fetchModels(draft.vision.provider)}
                    />
                    {draft.vision.provider !== "none" && (
                      <TestRow
                        onTest={() => save("vision")}
                        result={tests.vision}
                        disabled={saving}
                        note={draft.vision.provider === "same" ? "Usa o mesmo provedor e modelo do Assistente de IA." : undefined}
                      />
                    )}
                  </div>

                  <div className="role-block">
                    <h4>Gerador de imagem</h4>
                    <p className="hint">
                      Necessário para texto → 3D, pintura geométrica por face e edição pela conversa ("coloca chifres").
                    </p>
                    <RoleFields
                      sec="image"
                      d={draft.image}
                      providers={cat.image_providers}
                      provEntry={draft.providers[draft.image.provider]}
                      set={setSec}
                      setProvKey={setProvKey}
                      defaults={cat.image_models}
                      urls={cat.base_urls}
                      models={modelsByProv[draft.image.provider]?.image_models ?? modelsByProv[draft.image.provider]?.models}
                      loadingModels={loadingModels[draft.image.provider]}
                      onFetchModels={() => fetchModels(draft.image.provider)}
                    />
                    {draft.image.provider === "openai" && (
                      <div className="field">
                        <label className="label" htmlFor="img-quality">Qualidade (OpenAI)</label>
                        <select id="img-quality" className="input" value={draft.image.quality ?? "medium"}
                          onChange={(e) => setSec("image", { quality: e.target.value as "low" | "medium" | "high" })}>
                          <option value="low">Baixa · mais barata, texto miúdo pode borrar</option>
                          <option value="medium">Média · recomendada (melhor equilíbrio custo/legibilidade)</option>
                          <option value="high">Alta · cerca de 4× o custo da média</option>
                        </select>
                        <div className="hint">O visual geométrico usa ~2 chamadas de imagem por modelo (folha única dos lados; até 6 se precisar lado a lado).</div>
                      </div>
                    )}
                    {draft.image.provider !== "none" && (
                      <TestRow onTest={() => save("image")} result={tests.image} disabled={saving} note="Confere a chave e o modelo; nenhuma imagem é cobrada." />
                    )}
                  </div>
                </Disclosure>
              </section>
            </>
          )}

          {tab === "models" && (
            <section>
              <h3>Instalação e modelos locais</h3>
              <p className="hint">
                Pacote de modelos: <b>{setup?.packs.find((p) => p.id === setup.pack)?.label ?? "—"}</b>
                {setup && !setup.ready && <span className="warn"> · falta preparar algo</span>}
              </p>
              <button className="btn sm" onClick={() => { setOpen(false); setSetupOpen(true); }}>
                Verificar a máquina e trocar o pacote…
              </button>
              <StorageRow />
            </section>
          )}

          {tab === "prefs" && (
            <>
              <section>
                <h3>Estilo padrão</h3>
                <p className="hint">
                  Opcional. Usado quando o projeto não tem um estilo próprio (cada projeto define o seu nos ajustes do projeto).
                </p>
                <div className="field">
                  <label className="label" htmlFor="style">Descreva o visual</label>
                  <textarea id="style" className="input" rows={2} maxLength={300}
                    placeholder="ex.: cartoon colorido, contornos grossos, cores pastel, proporções fofas"
                    value={draft.project_style} onChange={(e) => setDraft({ ...draft, project_style: e.target.value })} />
                </div>
              </section>

              <section>
                <h3>Blender</h3>
                <p className="hint">Usado para criar esqueletos, renderizar prévias e exportar FBX, OBJ, USDZ, STL e PLY.</p>
                <div className="field">
                  <label className="label" htmlFor="blender">Caminho do blender.exe <span className="hint">vazio = detectar</span></label>
                  <input id="blender" className="input" placeholder={settings.status.blender ?? "C:\\Program Files\\Blender Foundation\\Blender 4.5\\blender.exe"}
                    value={draft.blender_path} onChange={(e) => setDraft({ ...draft, blender_path: e.target.value })} />
                  <div className="hint">{settings.status.blender ? `Encontrado: ${settings.status.blender}` : "Não encontrado."}</div>
                </div>
                <TestRow onTest={() => save("blender")} result={tests.blender} disabled={saving} />
              </section>

              <section>
                <h3>Pixal3D <span className="hint">segundo motor, opcional</span></h3>
                <p className="hint">Melhor em rosto, lados e costas de personagens. Instalação à parte: docs/PIXAL3D.md.</p>
                <div className="field">
                  <label className="label" htmlFor="pixal3d">Pasta da instalação <span className="hint">com app/ e venv/; vazio = storage/pixal3d</span></label>
                  <input id="pixal3d" className="input" placeholder="C:\pixal3d"
                    value={draft.pixal3d_path} onChange={(e) => setDraft({ ...draft, pixal3d_path: e.target.value })} />
                  <div className="hint">
                    {settings.status.pixal3d?.available ? `Pronto: ${settings.status.pixal3d.path}`
                      : `Não encontrado (falta: ${settings.status.pixal3d?.missing.join(", ") ?? "?"}).`}
                  </div>
                </div>
              </section>
            </>
          )}
        </div>
        <footer>
          <span className="hint">Salvo em storage/settings.json, só neste computador.</span>
          <button className="btn ghost" onClick={() => setOpen(false)}>Cancelar</button>
          <button className="btn accent" disabled={saving} onClick={() => save()}>Salvar</button>
        </footer>
      </div>
    </div>
  );
}

function toDraft(s: Settings): Draft {
  return {
    providers: s.providers ? { ...s.providers } : {},
    llm: { ...s.llm },
    vision: s.vision ? { ...s.vision } : { ...EMPTY_PROV },
    image: { ...s.image },
    blender_path: s.blender_path,
    pixal3d_path: s.pixal3d_path ?? "",
    project_style: String(s.defaults?.project_style ?? ""),
  };
}

function RoleFields({ sec, d, providers, provEntry, set, setProvKey, defaults, urls, models, loadingModels, onFetchModels }: {
  sec: "llm" | "vision" | "image";
  d: ProviderSettings;
  providers: string[];
  provEntry?: ProviderKeyEntry;
  set: (sec: "llm" | "vision" | "image", patch: Partial<ProviderSettings>) => void;
  setProvKey: (prov: string, patch: Partial<ProviderKeyEntry>) => void;
  defaults: Record<string, string>;
  urls: Record<string, string>;
  models?: string[];
  loadingModels?: boolean;
  onFetchModels: () => void;
}) {
  const active = d.provider !== "none" && d.provider !== "same";
  const compat = d.provider === "openai_compat";
  const hasSavedKey = Boolean(provEntry?.has_key || provEntry?.api_key?.trim() || d.has_key || d.api_key?.trim());

  return (
    <>
      <div className="field">
        <label className="label" htmlFor={`${sec}-prov`}>Provedor</label>
        <Select
          id={`${sec}-prov`}
          value={d.provider}
          options={providers.map((p) => ({ value: p, label: LLM_NAMES[p] ?? p, hint: PROV_HINTS[p] }))}
          onChange={(prov) => set(sec, { provider: prov, model: "", base_url: "" })}
        />
      </div>
      {active && (
        <>
          {!hasSavedKey && !compat && (
            <div className="field">
              <label className="label" htmlFor={`${sec}-quick-key`}>
                Chave de API ({PROV_SHORT[d.provider] ?? d.provider})
                {KEY_LINKS[d.provider] && <a className="link" href={KEY_LINKS[d.provider]} target="_blank" rel="noreferrer">obter chave ↗</a>}
              </label>
              <input id={`${sec}-quick-key`} className="input" type="password" autoComplete="off" spellCheck={false}
                placeholder="cole a chave aqui (será salva para todo o provedor)"
                value={provEntry?.api_key ?? d.api_key}
                onChange={(e) => setProvKey(d.provider, { api_key: e.target.value })} />
            </div>
          )}
          <div className="grid2">
            <div className="field">
              <label className="label" htmlFor={`${sec}-model`}>
                Modelo
                <button type="button" className="link" onClick={onFetchModels} disabled={loadingModels}>
                  {loadingModels ? "listando…" : models?.length ? `${models.length} modelos` : "listar modelos"}
                </button>
              </label>
              <ComboInput
                id={`${sec}-model`}
                value={d.model}
                placeholder={defaults[d.provider] ?? ""}
                options={models}
                onChange={(m) => set(sec, { model: m })}
              />
            </div>
            {compat && (
              <div className="field">
                <label className="label" htmlFor={`${sec}-url`}>Endereço</label>
                <input id={`${sec}-url`} className="input" placeholder={urls[d.provider] ?? ""} value={d.base_url || provEntry?.base_url || ""}
                  onChange={(e) => set(sec, { base_url: e.target.value })} />
              </div>
            )}
          </div>
        </>
      )}
    </>
  );
}

function TestRow({ onTest, result, disabled, note }: {
  onTest: () => void; result?: { ok: boolean; msg: string } | "…"; disabled?: boolean; note?: string;
}) {
  return (
    <div className="test-row">
      <button className="btn sm" onClick={onTest} disabled={disabled || result === "…"}>
        {result === "…" ? "Testando…" : "Salvar e testar"}
      </button>
      {result && result !== "…" && <span className={result.ok ? "ok" : "err"}>{result.ok ? "✓" : "✗"} {result.msg}</span>}
      {!result && note && <span className="hint">{note}</span>}
    </div>
  );
}

const gb = (b: number) => (b >= 1e9 ? `${(b / 1e9).toFixed(1).replace(".", ",")} GB` : `${Math.round(b / 1e6)} MB`);

/** Disk use and a button that deletes only regenerable files (conversions, previews, leftovers). */
function StorageRow() {
  const showToast = useStore((s) => s.showToast);
  const [use, setUse] = useState<StorageUsage | null>(null);
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    getStorage().then(setUse).catch(() => setUse(null));
  }, []);
  if (!use) return null;
  const clean = () => {
    setBusy(true);
    cleanStorage()
      .then((r) => {
        setUse(r);
        const freed = r.freed_bytes ?? 0;
        const msg = freed > 0 ? `${gb(freed)} liberados.` : "Nada para limpar.";
        showToast(r.failed ? `${msg} ${r.failed} arquivo(s) em uso ficaram para depois.` : msg, "ok");
      })
      .catch((e) => showToast((e as Error).message))
      .finally(() => setBusy(false));
  };
  return (
    <div className="storage-row">
      <p className="hint">
        Modelos de IA <b>{gb(use.models_bytes)}</b> · Criações <b>{gb(use.jobs_bytes)}</b> · Temporários{" "}
        <b>{gb(use.cache_bytes)}</b> · Livre no disco <b>{gb(use.free_bytes)}</b>
      </p>
      <button className="btn sm ghost" onClick={clean} disabled={busy || use.cache_bytes === 0}
        title="Apaga conversões de exportação, prévias e sobras. Seus modelos e criações ficam.">
        {busy ? "Limpando…" : "Limpar arquivos temporários"}
      </button>
    </div>
  );
}
