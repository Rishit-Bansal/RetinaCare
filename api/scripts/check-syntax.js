/**
 * `npm run lint`: syntax check of every JavaScript file in src/, scripts/ and tests/ with `node --check`
 * (no extra lint tooling for the API). Exits 1 on the first file that does not parse.
 */
import { execFileSync } from 'node:child_process';
import { readdirSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

function jsFiles(dir) {
  return readdirSync(dir, { withFileTypes: true }).flatMap((e) => {
    const p = path.join(dir, e.name);
    if (e.isDirectory()) return e.name === 'node_modules' ? [] : jsFiles(p);
    return e.name.endsWith('.js') ? [p] : [];
  });
}

const files = ['src', 'scripts', 'tests'].flatMap((d) => jsFiles(path.join(root, d)));
for (const f of files) {
  try {
    execFileSync(process.execPath, ['--check', f], { stdio: 'pipe' });
  } catch (err) {
    console.error(`syntax error in ${path.relative(root, f)}:\n${err.stderr?.toString() ?? err.message}`);
    process.exit(1);
  }
}
console.log(`lint: ${files.length} files parse`);
