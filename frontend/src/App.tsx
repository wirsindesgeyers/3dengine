import { lazy, Suspense, useEffect } from "react";
import ShortcutsModal from "./features/help/ShortcutsModal";
import Home from "./features/home/Home";
import ProjectDialog from "./features/projects/ProjectDialog";
import SettingsModal from "./features/settings/SettingsModal";
import SetupWizard from "./features/setup/SetupWizard";
import { getSettings, getSetup } from "./lib/api";
import { useServerEvents } from "./lib/events";
import { useStore } from "./lib/store";
import { IconX } from "./ui/icons";

// the 3D viewer (three.js) is most of the bundle: the projects page does not wait for it
const Workspace = lazy(() => import("./features/workspace/Workspace"));

export default function App() {
  useServerEvents();
  const loaded = useStore((s) => s.loaded);
  const project = useStore((s) => (s.projectId ? s.projects[s.projectId] : null));
  const setSettings = useStore((s) => s.setSettings);
  const setSetup = useStore((s) => s.setSetup);
  const setSetupOpen = useStore((s) => s.setSetupOpen);

  useEffect(() => {
    getSettings().then(setSettings).catch(() => undefined);
    // first run: check the machine and download a model pack before anything else
    getSetup()
      .then((s) => {
        setSetup(s);
        if (!s.done) setSetupOpen(true);
      })
      .catch(() => undefined);
  }, [setSettings, setSetup, setSetupOpen]);

  useEffect(() => {
    document.title = project ? `${project.name} · 3dengine` : "3dengine";
  }, [project]);

  return (
    <>
      {!loaded ? (
        <div className="boot" aria-busy="true" />
      ) : project ? (
        <Suspense fallback={<div className="boot" aria-busy="true" />}>
          <Workspace key={project.id} project={project} />
        </Suspense>
      ) : (
        <Home />
      )}
      <SettingsModal />
      <SetupWizard />
      <ProjectDialog />
      <ShortcutsModal />
      <Toast />
    </>
  );
}

function Toast() {
  const toast = useStore((s) => s.toast);
  const showToast = useStore((s) => s.showToast);
  useEffect(() => {
    if (!toast) return;
    const t = window.setTimeout(() => showToast(null), toast.kind === "err" ? 7000 : 3500);
    return () => window.clearTimeout(t);
  }, [toast, showToast]);
  if (!toast) return null;
  return (
    <div className={`toast ${toast.kind}`} role={toast.kind === "err" ? "alert" : "status"}>
      <span>{toast.msg}</span>
      <button className="icon-btn sm" onClick={() => showToast(null)} aria-label="Fechar">
        <IconX size={14} />
      </button>
    </div>
  );
}
