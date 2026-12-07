import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// dev: `npm run dev` with `python dashboard/server.py` running on 8501
export default defineConfig({
  plugins: [react()],
  server: { port: 5173, proxy: { "/api": "http://127.0.0.1:8501" } },
  build: { outDir: "dist", emptyOutDir: true, chunkSizeWarningLimit: 900 },
});
