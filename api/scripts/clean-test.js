/**
 * `npm run db:clean-test` — remove test leftovers from the dev database: every patient whose babyCode starts
 * with "E2E-" or "REVIEW-" (created by the Playwright real-stack flow and manual review runs), together with
 * their screenings, images, results and the stored photo / overlay files, and every account whose e-mail ends with
 * "@e2e.test" (created by sign-up tests) once it has no screenings left. Demo babies and real accounts are never touched.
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

export const TEST_EMAIL_DOMAIN = '@e2e.test';

/** Delete test accounts (e-mail ending in @e2e.test) that no longer own a screening. Returns their e-mails. */
export function cleanTestUsers(db) {
  const users = db
    .prepare('SELECT id, email FROM "User" WHERE email LIKE ? AND id NOT IN (SELECT operatorId FROM "Screening")')
    .all(`%${TEST_EMAIL_DOMAIN}`);
  const del = db.prepare('DELETE FROM "User" WHERE id = ?');
  for (const u of users) del.run(u.id);
  return users.map((u) => u.email);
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
    const emails = cleanTestUsers(db);
    console.log(`[clean-test] removed ${emails.length} test account(s)` + (emails.length ? `: ${emails.join(', ')}` : '.'));
  } finally {
    db.close();
  }
}

if (isMain(import.meta.url)) runMain('clean-test', main);
