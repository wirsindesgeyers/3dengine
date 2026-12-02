import { useEffect, useState } from "react";
import { IconX } from "../../ui/icons";

const SHORTCUTS: [string[], string][] = [
  [["↵"], "Enviar a mensagem"],
  [["Shift", "↵"], "Nova linha na mensagem"],
  [["Ctrl", "V"], "Colar uma imagem (vira um modelo novo)"],
  [["F"], "Enquadrar o modelo"],
  [["["], "Mostrar / recolher a lista de modelos"],
  [["?"], "Esta lista"],
  [["Esc"], "Fechar janelas e menus"],
];

const MOUSE: [string, string][] = [
  ["Arrastar", "Girar a câmera"],
  ["Botão direito + arrastar", "Mover a câmera"],
  ["Rolagem", "Aproximar / afastar"],
  ["Soltar arquivo na janela", "Criar um modelo com ele"],
];

/** "?" anywhere (outside text fields) opens the list of shortcuts. */
export default function ShortcutsModal() {
  const [open, setOpen] = useState(false);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") return setOpen(false);
      if ((e.target as HTMLElement).closest("input, textarea, select, [contenteditable]")) return;
      if (e.key === "?") setOpen((v) => !v);
    };
    const onOpen = () => setOpen(true);
    window.addEventListener("keydown", onKey);
    window.addEventListener("open-shortcuts", onOpen);
    return () => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("open-shortcuts", onOpen);
    };
  }, []);
  if (!open) return null;
  return (
    <div className="modal-backdrop" onMouseDown={(e) => e.target === e.currentTarget && setOpen(false)}>
      <div className="modal shortcuts" role="dialog" aria-modal="true" aria-labelledby="shortcuts-title">
        <header>
          <h2 id="shortcuts-title">Atalhos</h2>
          <button className="icon-btn" onClick={() => setOpen(false)} aria-label="Fechar"><IconX /></button>
        </header>
        <div className="modal-body">
          <section>
            <h3>Teclado</h3>
            <dl className="keys">
              {SHORTCUTS.map(([keys, what]) => (
                <div key={what}>
                  <dt>{keys.map((k) => <kbd key={k}>{k}</kbd>)}</dt>
                  <dd>{what}</dd>
                </div>
              ))}
            </dl>
          </section>
          <section>
            <h3>Mouse</h3>
            <dl className="keys">
              {MOUSE.map(([how, what]) => (
                <div key={what}>
                  <dt>{how}</dt>
                  <dd>{what}</dd>
                </div>
              ))}
            </dl>
          </section>
        </div>
      </div>
    </div>
  );
}
