import UpdateButton from "../update/UpdateButton";
import { useEffect, useState } from "react";
import { TARGET_LABEL } from "../../lib/presets";
import { useStore } from "../../lib/store";
import type { Project } from "../../lib/types";
import { IconChevron, IconKey, IconLogo, IconPanelLeft, IconSettings } from "../../ui/icons";
import ChatPanel from "../chat/ChatPanel";
import PackModal from "../projects/PackModal";
import Rail from "../rail/Rail";
import StatusMenu from "../status/StatusMenu";
import Viewport from "../viewport/Viewport";

export default function Workspace({ project }: { project: Project }) {
  const openProject = useStore((s) => s.openProject);
  const railOpen = useStore((s) => s.railOpen);
  const toggleRail = useStore((s) => s.toggleRail);
  const setSettingsOpen = useStore((s) => s.setSettingsOpen);
  const setProjectDialog = useStore((s) => s.setProjectDialog);
  const hasAnyAI = useStore((s) => Boolean(s.settings?.status.llm || s.settings?.status.image || s.settings?.status.vision));
  const settingsLoaded = useStore((s) => Boolean(s.settings));
  const [packOpen, setPackOpen] = useState(false);

  // [ folds the list of models (not while typing)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).closest("input, textarea, select, [contenteditable]") || e.ctrlKey || e.metaKey || e.altKey) return;
      if (e.key === "[") toggleRail();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [toggleRail]);

  return (
    <div className={`ws${railOpen ? "" : " rail-closed"}`}>
      <header className="ws-top">
        <button className="icon-btn" onClick={toggleRail} aria-pressed={railOpen} title="Lista de modelos  [" aria-label="Mostrar ou recolher a lista de modelos">
          <IconPanelLeft />
        </button>
        <nav className="crumbs" aria-label="Navegação">
          <button className="crumb home-link" onClick={() => openProject(null)} title="Todos os projetos">
            <IconLogo size={15} />
            <span>Projetos</span>
          </button>
          <span className="crumb-sep" aria-hidden>/</span>
          <button className="crumb current" onClick={() => setProjectDialog({ mode: "edit", id: project.id })} title="Ajustes do projeto">
            <span className="crumb-name">{project.name}</span>
            <span className="crumb-tag">{TARGET_LABEL[project.settings.target]}</span>
            <IconChevron size={13} />
          </button>
        </nav>
        <div className="spacer" />
        <button className="btn sm ghost" onClick={() => setPackOpen(true)} title="Auditoria de performance, regras e exportar pacote completo">
          Pacote
        </button>
        <UpdateButton />
        <StatusMenu />
        {settingsLoaded && !hasAnyAI && (
          <button className="ai-cta" onClick={() => setSettingsOpen(true)} title="Conecte sua chave Gemini, OpenAI, Anthropic ou Ollama local">
            <IconKey size={13} />
            <span>Conectar IA</span>
          </button>
        )}
        <button className="icon-btn" onClick={() => window.dispatchEvent(new Event("open-shortcuts"))} title="Atalhos  ?" aria-label="Atalhos">
          <span className="kbd-glyph">?</span>
        </button>
        <button className="icon-btn" onClick={() => setSettingsOpen(true)} title="Ajustes" aria-label="Ajustes">
          <IconSettings />
        </button>
      </header>

      <aside className="ws-rail" aria-label="Modelos do projeto" hidden={!railOpen}>
        <Rail project={project} />
      </aside>
      <main className="ws-stage" aria-label="Visualização 3D">
        <Viewport />
      </main>
      <section className="ws-chat" aria-label="Conversa">
        <ChatPanel project={project} />
      </section>
      {packOpen && <PackModal project={project} onClose={() => setPackOpen(false)} />}
    </div>
  );
}
