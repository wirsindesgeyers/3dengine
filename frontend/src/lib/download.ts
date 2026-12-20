import { exportUrl } from "./api";
import { useStore } from "./store";
import type { Job } from "./types";

/** Downloads a model in a format. GLB is a plain link; the rest are converted by Blender on demand
 *  (a few seconds), so they are fetched first and errors become a toast instead of a broken page. */
export async function downloadExport(job: Pick<Job, "id" | "title">, fmt: string, clips?: string[]): Promise<void> {
  const url = exportUrl(job.id, fmt, clips);
  if (fmt === "glb" && (!clips || clips.length === 0)) {
    window.location.href = url;
    return;
  }
  try {
    const res = await fetch(url);
    if (!res.ok) {
      const body = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(body.detail ?? res.statusText);
    }
    const blob = await res.blob();
    const name = /filename\*?=(?:UTF-8'')?"?([^";]+)"?/.exec(res.headers.get("content-disposition") ?? "")?.[1];
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = name ? decodeURIComponent(name) : `${job.title || job.id}.${fmt}`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 10_000);
  } catch (e) {
    useStore.getState().showToast(`Não consegui exportar em ${fmt.toUpperCase()}: ${(e as Error).message}`);
  }
}
