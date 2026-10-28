import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

/**
 * Vite configuration for the ROP screening web app.
 *
 * - `vite` / `vite preview` serve on port 5173 and proxy `/api` to the Node API (docs/INTERFACES.md §7, §8).
 *   Override the target with `API_PROXY_TARGET` (default http://localhost:4000).
 * - `--mode mock` loads `.env.mock` (VITE_MOCK_API=true): the in-memory mock API (src/mocks) answers `/api` inside
 *   the page, so nothing is proxied and no backend is needed.
 * - The build writes `.vite/manifest.json` so `scripts/check-size.mjs` can enforce the 200 KB gzip budget.
 * - `test` is the Vitest configuration (jsdom, Testing Library).
 */
const apiTarget = process.env.API_PROXY_TARGET ?? 'http://localhost:4000';
const proxy = { '/api': { target: apiTarget, changeOrigin: false, secure: false } };

export default defineConfig(({ mode }) => ({
  plugins: [react()],
  server: {
    port: 5173,
    strictPort: true,
    proxy: mode === 'mock' ? undefined : proxy,
  },
  preview: {
    port: 5173,
    strictPort: true,
    proxy: mode === 'mock' ? undefined : proxy,
  },
  build: {
    target: 'es2020',
    manifest: true,
    sourcemap: false,
    cssCodeSplit: true,
  },
  test: {
    environment: 'jsdom',
    setupFiles: ['./src/test/setup.js'],
    include: ['src/**/*.test.{js,jsx}'],
    // CSS is not processed in unit tests, except index.css which tokens.test.js reads with ?raw.
    css: { include: [/styles[\\/]index\.css/] },
    restoreMocks: true,
    testTimeout: 15000,
  },
}));
