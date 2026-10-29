#!/usr/bin/env node
/**
 * Lighthouse check (CLAUDE.md B10 targets: performance >= 90, accessibility >= 95).
 *
 * 1. Builds the app in mock mode (`npm run build:mock`, the in-memory mock API answers /api, so no backend is needed);
 *    pass --no-build to reuse dist-mock/.
 * 2. Serves it with `vite preview --mode mock` on port 4175 (override with LIGHTHOUSE_PORT).
 * 3. Runs Lighthouse (npm `lighthouse` + `chrome-launcher`) with the mobile (default Lighthouse config, simulated
 *    throttling) and desktop presets on the sign-in page and the main signed-in screens: home, new screening, a
 *    result, a baby history, about and settings. Lighthouse opens each page in a fresh tab with cleared storage, so
 *    the signed-in pages carry `?mock-session=1`, which makes the mock API (src/mocks/browser.js, mock builds only)
 *    start signed in as the demo worker. Before auditing, Playwright checks that every page reaches its loaded
 *    screen (document title, no redirect); Lighthouse's final URL is checked again.
 * 4. Writes web/lighthouse/report.json (summary) and lighthouse/lhr-<formFactor>-<page>.json (full reports), and
 *    exits 1 when any score is below target or a page could not be reached.
 *
 * Chrome: CHROME_PATH if set, otherwise Playwright's Chromium (`npx playwright install chromium`).
 * Usage: node scripts/lighthouse.mjs [--no-build] [--form-factor=mobile|desktop|both] [--only=result,about,...]
 */
import { spawn, spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import lighthouse from 'lighthouse';
import desktopConfig from 'lighthouse/core/config/desktop-config.js';
import * as chromeLauncher from 'chrome-launcher';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const outDir = join(root, 'lighthouse');
const args = process.argv.slice(2);
const noBuild = args.includes('--no-build');
const ffArg = (args.find((a) => a.startsWith('--form-factor=')) ?? '--form-factor=both').split('=')[1];
const formFactors = ffArg === 'both' ? ['mobile', 'desktop'] : [ffArg];
const PORT = Number(process.env.LIGHTHOUSE_PORT ?? 4175);
const BASE = `http://localhost:${PORT}`;
const SIGNED_IN = 'mock-session=1';
/** Mock-database ids (src/mocks/db.js): screening s-1 belongs to baby p-1. `title`: start of the loaded screen's title. */
const PAGES = [
  { name: 'signin', path: '/signin', title: 'Sign in' },
  { name: 'signup', path: '/signup', title: 'Create account' },
  { name: 'dashboard', path: `/?${SIGNED_IN}`, title: 'Dashboard' },
  { name: 'babies', path: `/patients?${SIGNED_IN}`, title: 'Babies' },
  { name: 'baby-record', path: `/patients/p-1?${SIGNED_IN}`, title: 'BABY-001' },
  { name: 'new-screening', path: `/screenings/new?${SIGNED_IN}`, title: 'New screening' },
  { name: 'workspace', path: `/screenings/s-1?${SIGNED_IN}`, title: 'Screening · BABY-001' },
  { name: 'history', path: `/history?${SIGNED_IN}`, title: 'Screening history' },
  { name: 'models', path: `/models?${SIGNED_IN}`, title: 'Models' },
  { name: 'settings', path: `/settings?${SIGNED_IN}`, title: 'Settings' },
];
const TARGETS = { performance: 0.9, accessibility: 0.95 };
const onlyArg = args.find((a) => a.startsWith('--only='));
const ONLY = onlyArg ? onlyArg.split('=')[1].split(',') : null;

function run(cmd) {
  const r = spawnSync(cmd, { cwd: root, stdio: 'inherit', shell: true });
  if (r.status !== 0) throw new Error(`Command failed: ${cmd}`);
}

async function waitFor(url, timeoutMs = 60_000) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    try {
      const res = await fetch(url);
      if (res.ok) return;
    } catch {
      /* not up yet */
    }
    await new Promise((r) => setTimeout(r, 500));
  }
  throw new Error(`Server did not start at ${url}`);
}

/** True when the binary starts (run from its own folder: some Chromium builds need that on Windows). */
function startsOk(exe) {
  if (!exe || !existsSync(exe)) return false;
  const r = spawnSync(exe, ['--version'], { cwd: dirname(exe), encoding: 'utf8', timeout: 20_000 });
  return r.status === 0;
}

/**
 * Chrome binary: CHROME_PATH, else Playwright's Chromium, else Playwright's headless shell (same version; used when
 * the full Chromium cannot start in this environment), else whatever chrome-launcher finds.
 */
async function chromePath() {
  if (process.env.CHROME_PATH) return process.env.CHROME_PATH;
  try {
    const { chromium } = await import('@playwright/test');
    const full = chromium.executablePath();
    if (startsOk(full)) return full;
    const shell = full
      .replace(/chromium-(\d+)/, 'chromium_headless_shell-$1')
      .replace(/chrome(\.exe)?$/, (_m, ext) => `headless_shell${ext ?? ''}`);
    if (startsOk(shell)) return shell;
  } catch {
    /* fall through */
  }
  return undefined;
}

/**
 * Reachability check with Playwright's Chromium: opens every page in a fresh context (cleared storage, like Lighthouse)
 * and waits until the document title shows the loaded screen (titles of loading / error states differ). Returns
 * { name: title } and throws when a page does not reach its screen within 30 s.
 */
async function verifyReachable() {
  const { chromium } = await import('@playwright/test');
  const browser = await chromium.launch();
  const titles = {};
  try {
    for (const { name, path, title } of PAGES) {
      const context = await browser.newContext();
      const page = await context.newPage();
      await page.goto(`${BASE}${path}`);
      try {
        await page.waitForFunction((t) => document.title.startsWith(t), title, { timeout: 30_000 });
      } catch {
        throw new Error(`${path} did not reach "${title}" (title "${await page.title()}", url ${page.url()})`);
      }
      if (new URL(page.url()).pathname !== new URL(`${BASE}${path}`).pathname) throw new Error(`${path} redirected to ${page.url()}`);
      titles[name] = await page.title();
      await context.close();
    }
  } finally {
    await browser.close();
  }
  return titles;
}

async function main() {
  if (!noBuild) run('npm run build:mock');
  mkdirSync(outDir, { recursive: true });

  const server = spawn(`npx vite preview --mode mock --outDir dist-mock --port ${PORT} --strictPort`, {
    cwd: root,
    shell: true,
    stdio: 'ignore',
  });
  let chrome;
  let reached = {};
  const pages = [];
  try {
    await waitFor(`${BASE}/signin`);
    reached = await verifyReachable();
    console.log(`Reachable: ${Object.values(reached).join(' | ')}`);
    const exe = await chromePath();
    // chrome-launcher spawns without a cwd; start from the browser folder (needed by some Windows Chromium builds).
    const cwd = process.cwd();
    if (exe) process.chdir(dirname(exe));
    try {
      chrome = await chromeLauncher.launch({
        chromePath: exe,
        chromeFlags: ['--headless=new', '--no-sandbox', '--disable-gpu', '--disable-dev-shm-usage'],
      });
    } finally {
      process.chdir(cwd);
    }
    console.log(`Chrome: ${exe ?? '(found by chrome-launcher)'}`);
    for (const formFactor of formFactors) {
      for (const { name, path } of PAGES.filter((pg) => !ONLY || ONLY.includes(pg.name))) {
        const url = `${BASE}${path}`;
        const flags = {
          port: chrome.port,
          output: 'json',
          logLevel: 'error',
          onlyCategories: ['performance', 'accessibility', 'best-practices'],
        };
        const result = await lighthouse(url, flags, formFactor === 'desktop' ? desktopConfig : undefined);
        if (!result) throw new Error(`Lighthouse returned no result for ${url}`);
        const lhr = result.lhr;
        const scores = Object.fromEntries(Object.entries(lhr.categories).map(([k, c]) => [k, c.score]));
        const failed = Object.entries(TARGETS)
          .filter(([k, min]) => (scores[k] ?? 0) < min)
          .map(([k, min]) => `${k} ${Math.round((scores[k] ?? 0) * 100)} < ${min * 100}`);
        // The audited page must be the intended screen, not the sign-in redirect.
        const finalUrl = new URL(lhr.finalDisplayedUrl ?? lhr.finalUrl ?? url);
        if (finalUrl.pathname !== new URL(url).pathname) failed.push(`redirected to ${finalUrl.pathname}`);
        pages.push({
          name,
          url: path,
          finalUrl: finalUrl.pathname,
          title: reached[name] ?? null,
          formFactor,
          scores,
          metrics: {
            fcpMs: lhr.audits['first-contentful-paint']?.numericValue ?? null,
            lcpMs: lhr.audits['largest-contentful-paint']?.numericValue ?? null,
            tbtMs: lhr.audits['total-blocking-time']?.numericValue ?? null,
            cls: lhr.audits['cumulative-layout-shift']?.numericValue ?? null,
          },
          passed: failed.length === 0,
          failed,
        });
        writeFileSync(join(outDir, `lhr-${formFactor}-${name}.json`), JSON.stringify(lhr, null, 2));
        const pct = (v) => (v === null || v === undefined ? '—' : Math.round(v * 100));
        console.log(
          `${formFactor.padEnd(8)} ${name.padEnd(14)} performance ${pct(scores.performance)}  accessibility ${pct(scores.accessibility)}  best-practices ${pct(scores['best-practices'])}${failed.length ? `  FAIL: ${failed.join(', ')}` : ''}`,
        );
      }
    }
  } finally {
    if (chrome) await chrome.kill();
    if (process.platform === 'win32' && server.pid) spawnSync('taskkill', ['/pid', String(server.pid), '/T', '/F'], { stdio: 'ignore' });
    else server.kill('SIGTERM');
  }

  const passed = pages.every((p) => p.passed);
  const report = {
    generatedAt: new Date().toISOString(),
    lighthouseVersion: '12',
    build: 'mock (VITE_MOCK_API=true, the in-memory mock API (src/mocks/mockApi.js) answers /api; stub results labelled "Demo mode — not trained")',
    targets: { performance: TARGETS.performance * 100, accessibility: TARGETS.accessibility * 100 },
    pages,
    passed,
  };
  writeFileSync(join(outDir, 'report.json'), JSON.stringify(report, null, 2));
  console.log(`Wrote ${join(outDir, 'report.json')}`);
  if (!passed) {
    console.error('Lighthouse targets not met.');
    process.exit(1);
  }
  console.log('Lighthouse targets met.');
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
