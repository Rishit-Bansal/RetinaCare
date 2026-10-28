/**
 * `npm run db:migrate` — create the SQLite database file (DATABASE_FILE, default <repo>/data/app.sqlite) and
 * apply src/schema.sql. Idempotent; the API applies the same schema at every start-up as well.
 */
import { loadConfig, loadDotEnv } from '../src/config.js';
import { openDatabase, TABLES } from '../src/db.js';
import { isMain, runMain } from './cli.js';

function main() {
  loadDotEnv();
  const config = loadConfig();
  const db = openDatabase(config.databaseFile);
  try {
    const counts = TABLES.map((t) => `${t} ${db.prepare(`SELECT COUNT(*) AS n FROM "${t}"`).get().n}`);
    console.log(`[migrate] schema applied to ${config.databaseFile} (rows: ${counts.join(', ')}).`);
  } finally {
    db.close();
  }
}

if (isMain(import.meta.url)) runMain('migrate', main);
