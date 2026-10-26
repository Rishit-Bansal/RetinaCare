import { defineConfig, devices } from '@playwright/test';

/**
 * e2e — the same flow against the running stack (`python scripts/run.py serve`: web on 5173, API on 4000, ML on 8000).
 * Base URL: E2E_BASE_URL (default http://localhost:5173). Seed account worker@demo.local / Demo#2026 (override with
 * E2E_EMAIL / E2E_PASSWORD). Needs E2E_IMAGE=/path/to/a/fundus.jpg; the test is skipped with a message otherwise.
 */
export default defineConfig({
  testDir: './e2e/real',
  timeout: 180_000,
  expect: { timeout: 30_000 },
  fullyParallel: false,
  workers: 1,
  retries: 0,
  reporter: [['list'], ['html', { open: 'never', outputFolder: 'playwright-report/real' }]],
  outputDir: 'test-results/real',
  use: {
    baseURL: process.env.E2E_BASE_URL ?? 'http://localhost:5173',
    trace: 'retain-on-failure',
    screenshot: 'only-on-failure',
    contextOptions: { reducedMotion: 'reduce' },
  },
  projects: [
    { name: 'phone-360', use: { ...devices['Desktop Chrome'], viewport: { width: 360, height: 780 } } },
    { name: 'desktop-1280', use: { ...devices['Desktop Chrome'], viewport: { width: 1280, height: 800 } } },
  ],
});
