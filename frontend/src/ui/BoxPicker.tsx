import { useRef, useState } from "react";

export type Box = [number, number, number, number]; // x0, y0, x1, y1 in 0..1 of the image

/** The picked image; in `drawing` mode a drag marks the region that should stay most faithful. */
export default function BoxPicker({ src, box, drawing, onBox, label = "foco", alt = "Imagem" }: {
  src: string;
  box: Box | null;
  drawing: boolean;
  onBox: (b: Box | null) => void;
  label?: string;
  alt?: string;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const [drag, setDrag] = useState<{ x: number; y: number } | null>(null);
  const [live, setLive] = useState<Box | null>(null);

  const at = (e: React.PointerEvent) => {
    const r = ref.current!.getBoundingClientRect();
    return { x: Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)), y: Math.min(1, Math.max(0, (e.clientY - r.top) / r.height)) };
  };
  const norm = (a: { x: number; y: number }, b: { x: number; y: number }): Box => [
    Math.min(a.x, b.x), Math.min(a.y, b.y), Math.max(a.x, b.x), Math.max(a.y, b.y),
  ];

  const shown = live ?? box;
  return (
    <div
      ref={ref}
      className={`box-picker${drawing ? " drawing" : ""}`}
      onPointerDown={(e) => {
        if (!drawing) return;
        e.stopPropagation();
        e.currentTarget.setPointerCapture(e.pointerId);
        const p = at(e);
        setDrag(p);
        setLive([p.x, p.y, p.x, p.y]);
      }}
      onPointerMove={(e) => drag && setLive(norm(drag, at(e)))}
      onPointerUp={(e) => {
        if (!drag) return;
        const b = norm(drag, at(e));
        setDrag(null);
        setLive(null);
        onBox(b[2] - b[0] > 0.02 && b[3] - b[1] > 0.02 ? b : null);
      }}
      onClick={(e) => drawing && e.stopPropagation()}
    >
      <img src={src} alt={alt} draggable={false} />
      {shown && (
        <div
          className="box-picker-box"
          style={{ left: `${shown[0] * 100}%`, top: `${shown[1] * 100}%`, width: `${(shown[2] - shown[0]) * 100}%`, height: `${(shown[3] - shown[1]) * 100}%` }}
        >
          <span>{label}</span>
        </div>
      )}
    </div>
  );
}
