import { defineConfig } from 'vite';

// Relative base so the static build works from any sub-path (e.g. GitHub Pages at /slapp/).
export default defineConfig({
  base: './',
  build: {
    outDir: 'dist',
    target: 'es2022',
    chunkSizeWarningLimit: 2000,
  },
  optimizeDeps: {
    exclude: ['onnxruntime-web'],
  },
});
