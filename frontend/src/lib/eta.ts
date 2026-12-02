import type { Job } from "./types";

/** Seconds until each unfinished job is done, from how long finished jobs of the same kind took.
 *  Queue order mirrors the backend: higher priority first, then oldest. */
export function estimates(jobs: Record<string, Job>, now = Date.now() / 1000): Record<string, number> {
  const all = Object.values(jobs);
  const byPipe = new Map<string, number[]>();
  for (const j of all) {
    if (j.status !== "done" || !j.result?.total_s) continue;
    const list = byPipe.get(j.pipeline) ?? [];
    list.push(j.result.total_s);
    byPipe.set(j.pipeline, list);
  }
  const allTimes = [...byPipe.values()].flat();
  const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)];
  // pipelines that differ only in the input (photo vs. cut-out PNG) or the rig take about as long
  const family = (pipe: string) => pipe.replace(/\+rig$/, "").replace(/^(rgba|image)_to_3d/, "img_to_3d");
  const byFamily = new Map<string, number[]>();
  for (const [pipe, xs] of byPipe) byFamily.set(family(pipe), [...(byFamily.get(family(pipe)) ?? []), ...xs]);
  const typical = (pipe: string): number | null => {
    const xs = byPipe.get(pipe)?.slice(-12);
    if (xs?.length) return median(xs);
    const rig = pipe.endsWith("+rig") ? 30 : 0;
    const ys = byFamily.get(family(pipe))?.slice(-12);
    if (ys?.length) return median(ys) + rig;
    // unknown kind: something that builds a shape is closer to the slowest jobs than to a re-paint
    const builds = /to_3d|reprocess/.test(pipe);
    return allTimes.length ? (builds ? Math.max(...allTimes) : median(allTimes)) + rig : null;
  };

  const out: Record<string, number> = {};
  let clock = 0;
  for (const j of all.filter((x) => x.status === "running")) {
    const t = typical(j.pipeline);
    if (t == null) continue;
    const pct = (j.progress?.overall ?? 0) / 100;
    const elapsed = j.started_at ? now - j.started_at : 0;
    // blend "typical minus elapsed" with "progress says" so a slow stage doesn't freeze the number
    const byTime = t - elapsed;
    const byPct = pct > 0.05 && elapsed > 0 ? elapsed / pct - elapsed : t * (1 - pct);
    const rem = Math.max(5, 0.5 * byTime + 0.5 * byPct);
    out[j.id] = rem;
    clock = Math.max(clock, rem);
  }
  const queued = all
    .filter((x) => x.status === "queued")
    .sort((a, b) => b.priority - a.priority || a.created_at - b.created_at);
  for (const j of queued) {
    const t = typical(j.pipeline);
    if (t == null) break;
    clock += t;
    out[j.id] = clock;
  }
  return out;
}

export function fmtEta(s: number | undefined): string | null {
  if (s == null || !Number.isFinite(s)) return null;
  if (s < 50) return "menos de 1 min";
  const m = Math.round(s / 60);
  return m <= 1 ? "~1 min" : `~${m} min`;
}
