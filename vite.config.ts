import { defineConfig } from 'vite';

const address = { host: '127.0.0.1', port: 5211, strictPort: true };

export default defineConfig({
  base: './',
  server: address,
  preview: address,
  build: {
    target: 'es2022',
    // Three.js alone is larger than the 500 kB default.
    chunkSizeWarningLimit: 900,
  },
});
