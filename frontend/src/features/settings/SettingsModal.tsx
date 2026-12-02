import { useCallback, useEffect, useState } from "react";
import { cleanStorage, getSettings, getStorage, listProviderModels, putSettings, testSettings, type StorageUsage } from "../../lib/api";
import { useStore } from "../../lib/store";
import type { ProviderKeyEntry, ProviderSettings, Settings } from "../../lib/types";
import { ComboInput, Select } from "../../ui/Controls";
import { IconX } from "../../ui/icons";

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
  openai_compat: "Local / compatível (Ollama, LM Studio)",
};
const KEY_LINKS: Record<string, string> = {
  anthropic: "https://console.anthropic.com/settings/keys",
  openai: "https://platform.openai.com/api-keys",
  gemini: "https://aistudio.google.com/apikey",
};

const EMPTY_PROV: ProviderSettings = { provider: "same", api_key: "", model: "", base_url: "" };

type Draft = {
  providers: Record<string, ProviderKeyEntry>;
  llm: ProviderSettings;
  vision: ProviderSettings;
  image: ProviderSettings;
  blender_path: string;
  project_style: string;
};

type ModelCatalog = { models: string[]; text_models: string[]; image_models: string[] };

export default function SettingsModal() {
  const open = useStore((s) => s.settingsOpen);
  const setOpen = useStore((s) => s.setSettingsOpen);
  const settings = useStore((s) => s.settings);
  const setSettings = useStore((s) => s.setSettings);
  const showToast = useStore((s) => s.showToast);
  const setup = useStore((s) => s.setup);
  const setSetupOpen = useStore((s) => s.setSetupOpen);
  const [draft, setDraft] = useState<Draft | null>(null);
  const [saving, setSaving] = useState(false);
  const [tests, setTests] = useState<Record<string, { ok: boolean; msg: string } | "…">>({});
  const [modelsByProv, setModelsByProv] = useState<Record<string, ModelCatalog>>({});
  const [loadingModels, setLoadingModels] = useState<Record<string, boolean>>({});

  useEffect(() => {
    if (!open) return;
    setTests({});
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

  const save = async (andTest?: "llm" | "vision" | "image" | "blender" | "provider", testProv?: string) => {
    setSaving(true);
    try {
      const { project_style, ...rest } = draft;
      const s: Settings = await putSettings({ ...rest, defaults: { project_style } });
      setSettings(s);
      setDraft(toDraft(s));
      if (andTest) {
        const key = testProv ? `${andTest}:${testProv}` : andTest;
        setTests((t) => ({ ...t, [key]: "…" }));
        const r = await testSettings(andTest, testProv);
        setTests((t) => ({ ...t, [key]: r }));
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

  return (
    <div className="modal-backdrop" onMouseDown={(e) => e.target === e.currentTarget && setOpen(false)}>
      <div className="modal" role="dialog" aria-modal="true" aria-labelledby="settings-title">
        <header>
          <h2 id="settings-title">Ajustes</h2>
          <button className="icon-btn" onClick={() => setOpen(false)} aria-label="Fechar"><IconX /></button>
        </header>
        <div className="modal-body">
          <section>
            <h3>Instalação e modelos</h3>
            <p className="hint">
              Pacote de modelos: <b>{setup?.packs.find((p) => p.id === setup.pack)?.label ?? "—"}</b>
              {setup && !setup.ready && <span className="warn"> · falta preparar algo</span>}
            </p>
            <button className="btn sm" onClick={() => { setOpen(false); setSetupOpen(true); }}>
              Verificar a máquina e trocar o pacote…
            </button>
            <StorageRow />
          </section>

          <section>
            <h3>Chaves de API por provedor</h3>
            <p className="hint">
              Salve a chave de cada provedor uma única vez (ex.: Google Gemini, OpenAI, Anthropic) e escolha
              livremente qual modelo usar em Texto, Visão e Imagem abaixo.
            </p>
            {keyProvs.map((prov) => {
              const entry = draft.providers[prov] ?? { api_key: "", base_url: "" };
              const testKey = `provider:${prov}`;
              const canTest = Boolean(entry.has_key || entry.api_key.trim() || prov === "openai_compat");
              return (
                <div className="field" key={prov}>
                  <label className="label" htmlFor={`prov-key-${prov}`}>
                    {PROV_SHORT[prov] ?? prov}
                    {entry.has_key && <span className="ok"> · salva</span>}
                    {KEY_LINKS[prov] && <a className="link" href={KEY_LINKS[prov]} target="_blank" rel="noreferrer">obter chave ↗</a>}
                  </label>
                  <div className="grid2">
                    <input
                      id={`prov-key-${prov}`}
                      className="input"
                      type="password"
                      autoComplete="off"
                      spellCheck={false}
                      placeholder={entry.has_key ? "chave salva (digite para trocar)" : prov === "openai_compat" ? "chave opcional" : "cole a chave aqui"}
                      value={entry.api_key}
                      onChange={(e) => setProvKey(prov, { api_key: e.target.value })}
                    />
                    {prov === "openai_compat" ? (
                      <input
                        className="input"
                        placeholder={cat.base_urls[prov] ?? "http://127.0.0.1:11434/v1"}
                        value={entry.base_url}
                        onChange={(e) => setProvKey(prov, { base_url: e.target.value })}
                      />
                    ) : (
                      <div className="test-row">
                        <button
                          className="btn sm"
                          disabled={saving || !canTest || tests[testKey] === "…"}
                          onClick={() => save("provider", prov)}
                        >
                          {tests[testKey] === "…" ? "Testando…" : "Salvar e testar"}
                        </button>
                        {tests[testKey] && tests[testKey] !== "…" && (
                          <span className={(tests[testKey] as { ok: boolean; msg: string }).ok ? "ok" : "err"}>
                            {(tests[testKey] as { ok: boolean; msg: string }).ok ? "✓" : "✗"}{" "}
                            {(tests[testKey] as { ok: boolean; msg: string }).msg}
                          </span>
                        )}
                      </div>
                    )}
                  </div>
                  {prov === "openai_compat" && (
                    <TestRow onTest={() => save("provider", prov)} result={tests[testKey]} disabled={saving} />
                  )}
                </div>
              );
            })}
          </section>

          <section>
            <h3>Assistente de IA (texto)</h3>
            <p className="hint">
              Entende suas instruções ("foca no rosto"), conversa para editar modelos e escreve prompts melhores.
              A geração 3D continua 100% local; só o texto e uma miniatura da imagem vão para o provedor escolhido.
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
          </section>

          <section>
            <h3>Visão (esqueleto e inspeção 3D)</h3>
            <p className="hint">
              Opcional, mas recomendado para personagens não humanos ou com acessórios (ex.: galinha de boné com asas):
              analisa vistas ortográficas do modelo 3D para escolher o esqueleto, posicionar articulações/asas e separar o boné.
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
          </section>

          <section>
            <h3>Gerador de imagem</h3>
            <p className="hint">Necessário para criar a partir de texto e para editar o conteúdo pela conversa ("coloca chifres").</p>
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
                  <option value="medium">Média · recomendada (cerca de US$ 0,05 por imagem)</option>
                  <option value="high">Alta · cerca de 4× o custo da média</option>
                </select>
                <div className="hint">O visual geométrico usa umas 7 imagens por modelo.</div>
              </div>
            )}
            {draft.image.provider !== "none" && (
              <TestRow onTest={() => save("image")} result={tests.image} disabled={saving} note="Confere a chave e o nome do modelo; nenhuma imagem é cobrada." />
            )}
          </section>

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
            <p className="hint">Usado para criar esqueletos e exportar em FBX, OBJ, USDZ, STL e PLY.</p>
            <div className="field">
              <label className="label" htmlFor="blender">Caminho do blender.exe <span className="hint">vazio = detectar</span></label>
              <input id="blender" className="input" placeholder={settings.status.blender ?? "C:\\Program Files\\Blender Foundation\\Blender 4.5\\blender.exe"}
                value={draft.blender_path} onChange={(e) => setDraft({ ...draft, blender_path: e.target.value })} />
              <div className="hint">{settings.status.blender ? `Encontrado: ${settings.status.blender}` : "Não encontrado."}</div>
            </div>
            <TestRow onTest={() => save("blender")} result={tests.blender} disabled={saving} />
          </section>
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
