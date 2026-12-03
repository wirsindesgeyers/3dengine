import UpdateButton from "../update/UpdateButton";
import { useRef, useState } from "react";
import { TARGET_LABEL } from "../../lib/presets";
import { useStore } from "../../lib/store";
import type { Project } from "../../lib/types";
import { IconCube, IconKey, IconLogo, IconMore, IconPlus, IconSettings } from "../../ui/icons";
import { useDismiss } from "../../ui/useDismiss";

const ago = (ts: number) => {
  const s = Date.now() / 1000 - ts;
  if (s < 60) return "agora";
  if (s < 3600) return `há ${Math.round(s / 60)} min`;
  if (s < 86400) return `há ${Math.round(s / 3600)} h`;
  if (s < 86400 * 30) return `há ${Math.round(s / 86400)} d`;
  return new Date(ts * 1000).toLocaleDateString("pt-BR", { day: "2-digit", month: "short" });
};

export default function Home() {
  const projects = useStore((s) => s.projects);
  const setProjectDialog = useStore((s) => s.setProjectDialog);
  const setSettingsOpen = useStore((s) => s.setSettingsOpen);
  const settings = useStore((s) => s.settings);
  const setup = useStore((s) => s.setup);
  const setSetupOpen = useStore((s) => s.setSetupOpen);
  const missing = setup ? setup.checks.filter((c) => c.required && !c.ok) : [];
  const hasAnyAI = Boolean(settings?.status.llm || settings?.status.image || settings?.status.vision);
  const list = Object.values(projects).sort((a, b) => b.updated_at - a.updated_at);

  return (
    <div className="home">
      <header className="home-top">
        <div className="brand">
          <IconLogo size={17} />
          <span>3dengine</span>
        </div>
        <div className="spacer" />
        <UpdateButton />
        {settings && !hasAnyAI && (
          <button className="ai-cta" onClick={() => setSettingsOpen(true)} title="Conecte sua chave Gemini, OpenAI, Anthropic ou Ollama local">
            <IconKey size={13} />
            <span>Conectar IA (opcional)</span>
          </button>
        )}
        <button className="icon-btn" onClick={() => window.dispatchEvent(new Event("open-shortcuts"))} title="Atalhos  ?" aria-label="Atalhos">
          <span className="kbd-glyph">?</span>
        </button>
        <button className="icon-btn" onClick={() => setSettingsOpen(true)} title="Ajustes" aria-label="Ajustes">
          <IconSettings />
        </button>
      </header>

      <main className="home-main">
        {missing.length > 0 && (
          <div className="setup-banner" role="status">
            <span>
              <b>Falta preparar a máquina:</b> {missing.map((c) => c.label).join(", ")}.
            </span>
            <button className="btn sm" onClick={() => setSetupOpen(true)}>Abrir configuração</button>
          </div>
        )}
        <div className="home-head">
          <div>
            <h1>Projetos</h1>
            <p>Cada projeto guarda os modelos de um jogo ou ideia, com o mesmo estilo e o mesmo destino.</p>
          </div>
          <button className="btn accent" onClick={() => setProjectDialog({ mode: "new" })}>
            <IconPlus size={15} /> Novo projeto
          </button>
        </div>

        <ol className="home-flow" aria-label="Como funciona">
          <li><b>1. Projeto e engine</b><span>Escolha Roblox, Godot, Unity, Unreal ou STL</span></li>
          <li><b>2. Imagem ou texto</b><span>Suba de 1 a 4 fotos ou descreva o objeto</span></li>
          <li><b>3. Ajuste e exporte</b><span>Limpe, crie esqueleto e baixe pronto para o jogo</span></li>
        </ol>

        {list.length === 0 ? (
          <div className="home-empty">
            <b>Nenhum projeto ainda</b>
            <span>Crie um projeto e diga para onde vão os modelos (Roblox, Godot, impressão…). Os ajustes vêm prontos.</span>
          </div>
        ) : (
          <ul className="project-grid" role="list">
            {list.map((p) => (
              <ProjectCard key={p.id} project={p} />
            ))}
          </ul>
        )}
      </main>
    </div>
  );
}

function ProjectCard({ project: p }: { project: Project }) {
  const openProject = useStore((s) => s.openProject);
  const setProjectDialog = useStore((s) => s.setProjectDialog);
  const [menu, setMenu] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useDismiss(ref, menu, () => setMenu(false));
  const covers = p.covers.slice(0, 4);

  return (
    <li className="project-card">
      <button className="project-open" onClick={() => openProject(p.id)}>
        <div className={`cover n${covers.length}`} aria-hidden>
          {covers.length === 0 ? (
            <div className="cover-empty">
              <IconCube size={24} />
              <span>{TARGET_LABEL[p.settings.target] ?? p.settings.target}</span>
            </div>
          ) : (
            covers.map((c) => <img key={c} src={c} alt="" loading="lazy" />)
          )}
        </div>
        <div className="project-meta">
          <b>{p.name}</b>
          <span>
            {TARGET_LABEL[p.settings.target] ?? p.settings.target} · {p.count} {p.count === 1 ? "modelo" : "modelos"} · {ago(p.updated_at)}
          </span>
        </div>
      </button>
      <div className="project-more" ref={ref}>
        <button className="icon-btn sm" aria-label={`Opções de ${p.name}`} aria-expanded={menu} onClick={() => setMenu((m) => !m)}>
          <IconMore />
        </button>
        {menu && (
          <div className="menu from-top-right" role="menu">
            <button role="menuitem" onClick={() => { setMenu(false); openProject(p.id); }}>Abrir</button>
            <button role="menuitem" onClick={() => { setMenu(false); setProjectDialog({ mode: "edit", id: p.id }); }}>Ajustes do projeto…</button>
          </div>
        )}
      </div>
    </li>
  );
}
