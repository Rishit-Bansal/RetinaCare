import { defineConfig, devices } from '@playwright/test';

/**
 * e2e:mock — the full flow against the MSW-mocked API (no backend needed), at 360 / 768 / 1280 px, with axe checks
 * on every screen. Builds the app in mock mode and serves it with `vite preview` on port 4174.
 */
const PORT = Number(process.env.MOCK_PORT ?? 4174);
const viewport = (width: number, height: number) => ({ ...devices['Desktop Chrome'], viewport: { width, height } });

export default defineConfig({
  testDir: './e2e/mock',
  timeout: 90_000,
  expect: { timeout: 10_000 },
  fullyParallel: true,
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 1 : 0,
  workers: process.env.CI ? 2 : 3,
  reporter: [['list'], ['html', { open: 'never', outputFolder: 'playwright-report/mock' }]],
  outputDir: 'test-results/mock',
  use: {
    baseURL: `http://localhost:${PORT}`,
    trace: 'retain-on-failure',
    screenshot: 'only-on-failure',
    serviceWorkers: 'allow',
    // Stable axe results (no mid-animation contrast); also exercises the reduced-motion path.
    contextOptions: { reducedMotion: 'reduce' },
  },
  projects: [
    { name: 'phone-360', use: { ...viewport(360, 780), hasTouch: true } },
    { name: 'tablet-768', use: viewport(768, 1024) },
    { name: 'desktop-1280', use: viewport(1280, 800) },
  ],
  webServer: {
    command: `npm run build:mock && npx vite preview --mode mock --outDir dist-mock --port ${PORT} --strictPort`,
    url: `http://localhost:${PORT}`,
    reuseExistingServer: !process.env.CI,
    timeout: 240_000,
    stdout: 'ignore',
    stderr: 'pipe',
  },
});
