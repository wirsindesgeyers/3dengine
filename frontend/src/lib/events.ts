import { useEffect } from "react";
import { useStore } from "./store";
import type { ServerEvent } from "./types";

/** Single WebSocket to the orchestrator with exponential-backoff reconnect. */
export function useServerEvents() {
  useEffect(() => {
    let ws: WebSocket | null = null;
    let retry = 0;
    let timer: number | undefined;
    let closed = false;
    const st = useStore.getState;

    const connect = () => {
      const proto = location.protocol === "https:" ? "wss" : "ws";
      ws = new WebSocket(`${proto}://${location.host}/api/events`);
      ws.onopen = () => {
        retry = 0;
        st().setConnected(true);
      };
      ws.onmessage = (msg) => {
        const ev = JSON.parse(msg.data) as ServerEvent;
        switch (ev.type) {
          case "hello":
            st().hello(ev.jobs, ev.projects ?? []);
            st().setTelemetry(ev.system);
            break;
          case "project":
            st().upsertProject(ev.project);
            break;
          case "project_deleted":
            st().removeProject(ev.project_id);
            break;
          case "job":
            st().upsert(ev.job);
            break;
          case "deleted":
            st().remove(ev.job_id);
            break;
          case "chat":
            window.dispatchEvent(new CustomEvent("chat-updated", { detail: ev.thread }));
            break;
          case "progress": {
            const { type: _t, job_id, ...p } = ev;
            st().progress(job_id, p);
            break;
          }
          case "telemetry": {
            const { type: _t, ...t } = ev;
            st().setTelemetry(t);
            break;
          }
        }
      };
      ws.onclose = () => {
        st().setConnected(false);
        if (closed) return;
        timer = window.setTimeout(connect, Math.min(10_000, 500 * 2 ** retry++));
      };
    };
    connect();
    return () => {
      closed = true;
      window.clearTimeout(timer);
      ws?.close();
    };
  }, []);
}
