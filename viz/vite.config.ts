import { defineConfig } from 'vite';

// The sim server (FastAPI, or mock/mock-server.mjs) listens on :8765.
// In dev we proxy /ws to it so the client can always use ws(s)://<same host>/ws.
const SIM = process.env.SIM_URL ?? 'ws://localhost:8765';

export default defineConfig({
  base: './',
  server: {
    port: 5173,
    proxy: {
      '/ws': { target: SIM, ws: true, changeOrigin: true },
      '/api': { target: SIM.replace(/^ws/, 'http'), changeOrigin: true },
    },
  },
  preview: {
    proxy: {
      '/ws': { target: SIM, ws: true, changeOrigin: true },
    },
  },
  build: {
    rollupOptions: { input: { main: 'index.html', brain: 'brain.html', inspect: 'inspect.html' } },
    outDir: 'dist',
    emptyOutDir: true,
    chunkSizeWarningLimit: 1200,
  },
});
