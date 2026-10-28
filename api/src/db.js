/**
 * SQLite database through Node's built-in `node:sqlite` (no ORM, no database server).
 *
 * `openDatabase(file)` opens (or creates) the file, switches on foreign keys and WAL, and applies
 * src/schema.sql (idempotent). All calls are synchronous; a transaction therefore never interleaves
 * with another request as long as the callback does not await.
 */
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { fileURLToPath } from 'node:url';

export const SCHEMA_FILE = path.join(path.dirname(fileURLToPath(import.meta.url)), 'schema.sql');

/** Tables in dependency order (children last). */
export const TABLES = ['User', 'Patient', 'Screening', 'Image', 'Result', 'AuditLog'];

/** Create any missing tables and indexes. */
export function applySchema(db) {
  db.exec(fs.readFileSync(SCHEMA_FILE, 'utf8'));
}

/** Open the database file (":memory:" for a throw-away database) and apply the schema. */
export function openDatabase(file) {
  if (file !== ':memory:') fs.mkdirSync(path.dirname(file), { recursive: true });
  const db = new DatabaseSync(file);
  try {
    db.exec('PRAGMA foreign_keys = ON; PRAGMA busy_timeout = 5000;');
    if (file !== ':memory:') db.exec('PRAGMA journal_mode = WAL;');
    applySchema(db);
  } catch (err) {
    db.close();
    throw err;
  }
  return db;
}

/** Drop every table (children first). Used by `npm run db:reset` and tests. */
export function dropAllTables(db) {
  db.exec('PRAGMA foreign_keys = OFF;');
  try {
    for (const t of [...TABLES].reverse()) db.exec(`DROP TABLE IF EXISTS "${t}";`);
  } finally {
    db.exec('PRAGMA foreign_keys = ON;');
  }
}

/** Run `fn(db)` inside BEGIN IMMEDIATE ... COMMIT; roll back and rethrow on any error. `fn` must be synchronous. */
export function transaction(db, fn) {
  db.exec('BEGIN IMMEDIATE');
  try {
    const out = fn(db);
    db.exec('COMMIT');
    return out;
  } catch (err) {
    // Always roll back (DatabaseSync#isTransaction only exists from Node 22.16); SQLite may already have rolled back.
    try {
      db.exec('ROLLBACK');
    } catch {
      /* no transaction active */
    }
    throw err;
  }
}

export const newId = () => crypto.randomUUID();
export const nowIso = () => new Date().toISOString();

/** Value for a JSON (TEXT) column. */
export const toJson = (v) => JSON.stringify(v ?? null);

/** Parse a JSON (TEXT) column; `fallback` when empty or invalid. */
export function parseJson(text, fallback = null) {
  if (typeof text !== 'string' || text === '') return fallback;
  try {
    return JSON.parse(text);
  } catch {
    return fallback;
  }
}

/** "?, ?, ?" for an IN (...) list. */
export const placeholders = (n) => Array.from({ length: n }, () => '?').join(', ');

/** True for SQLite UNIQUE / PRIMARY KEY constraint errors. */
export function isUniqueViolation(err) {
  return err?.code === 'ERR_SQLITE_ERROR' && (err.errcode === 2067 || err.errcode === 1555);
}
