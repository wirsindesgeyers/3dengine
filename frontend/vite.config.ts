import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Dev: Vite on 5173 proxies the API/WebSocket/artifacts to the orchestrator on 8000.
// Prod: `npm run build` -> dist/ is served by FastAPI itself (no Node at runtime).
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": { target: "http://127.0.0.1:8000", ws: true },
      "/files": "http://127.0.0.1:8000",
    },
  },
  build: { chunkSizeWarningLimit: 1500 },
});
