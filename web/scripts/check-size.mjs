#!/usr/bin/env node
/**
 * Bundle budget check (CLAUDE.md B10: main bundle under 200 KB gzipped).
 *
 * "Main bundle" = everything the browser must download before the first screen can run: the entry JS chunk, every
 * chunk it imports statically (transitively) and their CSS. Lazy route chunks (React.lazy) and fonts are excluded.
 * Reads dist/.vite/manifest.json (vite build with `build.manifest: true`). Exits 1 when over budget.
 *
 * Usage: node scripts/check-size.mjs [distDir] [--budget-kb=200]
 */
import { readFileSync, existsSync } from 'node:fs';
import { gzipSync } from 'node:zlib';
import { join, resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const args = process.argv.slice(2);
const distDir = resolve(root, args.find((a) => !a.startsWith('--')) ?? 'dist');
const budgetArg = args.find((a) => a.startsWith('--budget-kb='));
const BUDGET_KB = budgetArg ? Number(budgetArg.split('=')[1]) : 200;
const BUDGET_BYTES = BUDGET_KB * 1000; // 1 KB = 1000 bytes (stricter than 1024)

const manifestPath = join(distDir, '.vite', 'manifest.json');
if (!existsSync(manifestPath)) {
  console.error(`No manifest at ${manifestPath}. Run "npm run build" first.`);
  process.exit(1);
}
const manifest = JSON.parse(readFileSync(manifestPath, 'utf8'));
const entries = Object.entries(manifest).filter(([, chunk]) => chunk.isEntry);
if (entries.length === 0) {
  console.error('No entry chunk in the manifest.');
  process.exit(1);
}

const files = new Set();
const visit = (key) => {
  const chunk = manifest[key];
  if (!chunk || files.has(chunk.file)) return;
  files.add(chunk.file);
  for (const css of chunk.css ?? []) files.add(css);
  for (const imp of chunk.imports ?? []) visit(imp);
};
for (const [key] of entries) visit(key);

let total = 0;
const rows = [...files].map((file) => {
  const buf = readFileSync(join(distDir, file));
  const gz = gzipSync(buf, { level: 9 }).length;
  total += gz;
  return { file, raw: buf.length, gzip: gz };
});
rows.sort((a, b) => b.gzip - a.gzip);

const kb = (n) => `${(n / 1000).toFixed(1)} KB`;
console.log('Main bundle (entry + static imports + CSS), gzip level 9:');
for (const r of rows) console.log(`  ${r.file.padEnd(48)} ${kb(r.raw).padStart(10)} raw  ${kb(r.gzip).padStart(9)} gzip`);
console.log(`  ${'TOTAL'.padEnd(48)} ${''.padStart(14)} ${kb(total).padStart(9)} gzip  (budget ${BUDGET_KB} KB)`);

const lazy = Object.values(manifest).filter((c) => c.isDynamicEntry).length;
console.log(`Lazy chunks (not counted): ${lazy}`);

if (total > BUDGET_BYTES) {
  console.error(`FAIL: main bundle ${kb(total)} gzip exceeds the ${BUDGET_KB} KB budget.`);
  process.exit(1);
}
console.log(`OK: main bundle ${kb(total)} gzip is within the ${BUDGET_KB} KB budget.`);
