/**
 * `npm run db:reset` — start again with an empty database: delete the stored photo / overlay files of every
 * screening, drop all tables and re-create them from src/schema.sql. Run `npm run db:seed` afterwards for
 * the demo data. Local development only.
 */
import { loadConfig, loadDotEnv } from '../src/config.js';
import { applySchema, dropAllTables, openDatabase } from '../src/db.js';
import { LocalStorage } from '../src/storage/local.js';
import { isMain, runMain } from './cli.js';
import { deleteScreeningsWithFiles } from './seed.js';

/** Remove every screening's files, then drop and re-create all tables. Returns the number of screenings removed. */
export async function resetDatabase(db, storage) {
  const ids = db.prepare('SELECT id FROM "Screening"').all().map((s) => s.id);
  const removed = await deleteScreeningsWithFiles(db, storage, ids);
  dropAllTables(db);
  applySchema(db);
  return removed;
}

async function main() {
  loadDotEnv();
  const config = loadConfig();
  const db = openDatabase(config.databaseFile);
  try {
    const removed = await resetDatabase(db, new LocalStorage(config.storageDir));
    console.log(`[reset] removed ${removed} screening(s) with their stored files; ${config.databaseFile} is empty again.`);
  } finally {
    db.close();
  }
}

if (isMain(import.meta.url)) runMain('reset', main);
