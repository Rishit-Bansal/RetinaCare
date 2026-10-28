/** Helpers shared by the command-line scripts in this folder. */
import { realpathSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

/** Real path (symlinks and Windows junctions resolved), lower-cased for case-insensitive file systems. */
function realKey(p) {
  try {
    return realpathSync(p).toLowerCase();
  } catch {
    return path.resolve(p).toLowerCase();
  }
}

/** True when the module with this `import.meta.url` was started directly (`node scripts/x.js`), not imported. */
export function isMain(moduleUrl) {
  return Boolean(process.argv[1]) && realKey(process.argv[1]) === realKey(fileURLToPath(moduleUrl));
}

/** Run `fn`; on failure print "[name] failed: message" and exit with code 1. */
export function runMain(name, fn) {
  Promise.resolve()
    .then(fn)
    .catch((err) => {
      console.error(`[${name}] failed: ${err instanceof Error ? err.message : String(err)}`);
      process.exit(1);
    });
}
