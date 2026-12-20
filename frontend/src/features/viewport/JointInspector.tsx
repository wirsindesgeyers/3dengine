import { useEffect, useState } from "react";

export interface JointUv {
  u: number;
  v: number;
  uy?: number;
}

/** Interactive joint inspector overlay: fetches `/api/jobs/{id}/rig` when toggled on, lets the
 *  user pick any joint, view its exact (u, v, uy) body-map coordinates, and copy ready-to-paste
 *  `guidance` JSON for MCP / CLI / chat. */
export default function JointInspector({ jobId, onClose }: { jobId: string; onClose: () => void }) {
  const [joints, setJoints] = useState<Record<string, JointUv> | null>(null);
  const [selected, setSelected] = useState<string>("");
  const [err, setErr] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    let alive = true;
    fetch(`/api/jobs/${encodeURIComponent(jobId)}/rig`)
      .then((res) => (res.ok ? res.json() : Promise.reject(new Error(`HTTP ${res.status}`))))
      .then((r: { joints?: Record<string, JointUv> }) => {
        if (!alive) return;
        const j = r.joints ?? {};
        setJoints(j);
        const first = Object.keys(j)[0] ?? "";
        setSelected(first);
      })
      .catch((e: unknown) => alive && setErr((e as Error).message));
    return () => {
      alive = false;
    };
  }, [jobId]);

  const cur = joints && selected ? joints[selected] : null;
  const guidance = cur
    ? JSON.stringify({ joints: { [selected]: cur } }, null, 2)
    : "";

  const copy = () => {
    if (!guidance) return;
    navigator.clipboard?.writeText(guidance).then(() => {
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    });
  };

  return (
    <div className="joint-panel glass" role="dialog" aria-label="Inspetor de juntas">
      <div className="joint-head">
        <b>Juntas (0..1)</b>
        <button className="btn ghost sm" onClick={onClose}>Fechar</button>
      </div>
      {err && <p className="err" style={{ fontSize: 12 }}>{err}</p>}
      {!err && !joints && <p className="hint">Carregando…</p>}
      {joints && (
        <>
          <div className="joint-list">
            {Object.entries(joints).map(([name, p]) => (
              <button
                key={name}
                aria-pressed={name === selected}
                onClick={() => setSelected(name)}
              >
                <span>{name}</span>
                <span className="num hint">
                  {p.u.toFixed(2)}, {p.v.toFixed(2)}{p.uy !== undefined ? `, ${p.uy.toFixed(2)}` : ""}
                </span>
              </button>
            ))}
          </div>
          {cur && (
            <div className="joint-detail">
              <pre>{guidance}</pre>
              <button className="btn accent sm" onClick={copy}>
                {copied ? "Copiado!" : "Copiar guidance JSON"}
              </button>
            </div>
          )}
        </>
      )}
    </div>
  );
}
