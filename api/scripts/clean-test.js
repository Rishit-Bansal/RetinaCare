/**
 * `npm run db:clean-test` — remove test leftovers from the dev database: every patient whose babyCode starts
 * with "E2E-" or "REVIEW-" (created by the Playwright real-stack flow and manual review runs), together with
 * their screenings, images, results and the stored photo / overlay files. Demo babies are never touched.
 */
import { loadConfig, loadDotEnv } from '../src/config.js';
import { openDatabase } from '../src/db.js';
import { LocalStorage } from '../src/storage/local.js';
import { isMain, runMain } from './cli.js';
import { deletePatientsWithFiles } from './seed.js';

export const TEST_BABY_PREFIXES = ['E2E-', 'REVIEW-'];

/** Delete the test patients (case-sensitive prefix match). Returns `{ babyCodes, screenings }`. */
export function cleanTestPatients(db, storage) {
  const ids = db
    .prepare('SELECT id, babyCode FROM "Patient"')
    .all()
    .filter((p) => TEST_BABY_PREFIXES.some((prefix) => p.babyCode.startsWith(prefix)))
    .map((p) => p.id);
  return deletePatientsWithFiles(db, storage, ids);
}

async function main() {
  loadDotEnv();
  const config = loadConfig();
  const db = openDatabase(config.databaseFile);
  try {
    const { babyCodes, screenings } = await cleanTestPatients(db, new LocalStorage(config.storageDir));
    console.log(
      `[clean-test] removed ${babyCodes.length} test patient(s) and ${screenings} screening(s) with their stored files` +
        (babyCodes.length ? `: ${babyCodes.join(', ')}` : '.'),
    );
  } finally {
    db.close();
  }
}

if (isMain(import.meta.url)) runMain('clean-test', main);
