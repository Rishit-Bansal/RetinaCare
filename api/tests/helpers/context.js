/**
 * Test context: the real Express app wired to a fresh SQLite database file in a temporary directory, a
 * temporary LocalStorage directory, the real HTTP ML client and the fake ML server.
 *
 * `createTestContext(overrides, { db })` reuses an existing database connection when `db` is given (for a
 * second app with different settings, e.g. an unreachable ML service, that must see the same users).
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import request from 'supertest';
import { createApp } from '../../src/app.js';
import { hashPassword } from '../../src/auth.js';
import { loadConfig } from '../../src/config.js';
import { newId, nowIso, openDatabase, TABLES } from '../../src/db.js';
import { createLogger } from '../../src/logger.js';
import { HttpMlClient } from '../../src/services/ml.js';
import { LocalStorage } from '../../src/storage/local.js';
import { startFakeMl } from './fakeMl.js';

export const TEST_PASSWORD = 'Test#Password1';

export async function createTestContext(overrides = {}, { db: sharedDb } = {}) {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'rop-api-test-'));
  const fakeMl = await startFakeMl();
  const base = loadConfig({
    NODE_ENV: 'test',
    DATABASE_FILE: path.join(tmpDir, 'test.sqlite'),
    ML_URL: fakeMl.url,
    ML_TIMEOUT_MS: '10000',
    JWT_SECRET: 'test-secret-that-is-long-enough-1234',
    STORAGE_DIR: path.join(tmpDir, 'uploads'),
    MODEL_CARD_PATH: path.join(tmpDir, 'model_card.json'),
    LOG_LEVEL: 'silent',
  });
  const config = { ...base, ...overrides };
  const db = sharedDb ?? openDatabase(config.databaseFile);
  const storage = new LocalStorage(config.storageDir);
  const ml = new HttpMlClient(config.mlUrl, config.mlTimeoutMs);
  const app = createApp({ config, db, storage, ml, logger: createLogger('silent') });
  return {
    app,
    db,
    storage,
    fakeMl,
    config,
    tmpDir,
    async close() {
      await fakeMl.close();
      if (!sharedDb && db.isOpen) db.close();
      fs.rmSync(tmpDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
    },
  };
}

/** Remove every row (children first). */
export function resetDb(db) {
  for (const t of [...TABLES].reverse()) db.exec(`DELETE FROM "${t}"`);
}

/** Number of rows in `table`, optionally filtered by an SQL condition with `?` parameters. */
export function count(db, table, where = '', ...params) {
  return db.prepare(`SELECT COUNT(*) AS n FROM "${table}" ${where ? `WHERE ${where}` : ''}`).get(...params).n;
}

/** Audit entries for an action (newest first), with `meta` parsed. Optional extra condition. */
export function auditEntries(db, action, where = '', ...params) {
  return db
    .prepare(`SELECT * FROM "AuditLog" WHERE action = ? ${where ? `AND ${where}` : ''} ORDER BY createdAt DESC, rowid DESC`)
    .all(action, ...params)
    .map((r) => ({ ...r, meta: JSON.parse(r.meta) }));
}

let userCounter = 0;

/** Insert a user with TEST_PASSWORD; returns `{ id, email, role }`. */
export async function createUser(db, role = 'WORKER', email) {
  userCounter += 1;
  const user = {
    id: newId(),
    email: email ?? `${role.toLowerCase()}${userCounter}@test.local`,
    role,
  };
  db.prepare('INSERT INTO "User" (id, email, name, passwordHash, role, createdAt) VALUES (?, ?, ?, ?, ?, ?)').run(
    user.id,
    user.email,
    `Test ${role} ${userCounter}`,
    await hashPassword(TEST_PASSWORD, 4),
    role,
    nowIso(),
  );
  return user;
}

/** A Supertest agent that keeps the session cookie after signing in. */
export async function loginAgent(app, email, password = TEST_PASSWORD) {
  const agent = request.agent(app);
  const res = await agent.post('/api/auth/login').send({ email, password });
  if (res.status !== 200) throw new Error(`login failed for ${email}: ${res.status} ${JSON.stringify(res.body)}`);
  return agent;
}

/** Superagent parser that collects a binary body into a Buffer. */
export function binaryParser(res, cb) {
  // At parse time superagent hands over the raw Node response stream.
  const chunks = [];
  res.on('data', (c) => chunks.push(c));
  res.on('end', () => cb(null, Buffer.concat(chunks)));
  res.on('error', (err) => cb(err, Buffer.alloc(0)));
}

/** All files below a directory (relative, forward slashes). */
export function listFiles(dir) {
  if (!fs.existsSync(dir)) return [];
  const out = [];
  const walk = (d) => {
    for (const entry of fs.readdirSync(d, { withFileTypes: true })) {
      const full = path.join(d, entry.name);
      if (entry.isDirectory()) walk(full);
      else out.push(path.relative(dir, full).split(path.sep).join('/'));
    }
  };
  walk(dir);
  return out.sort();
}

/** Create a baby via the API and return its id. */
export async function createPatient(agent, babyCode, extra = {}) {
  const res = await agent.post('/api/patients').send({ babyCode, ...extra });
  if (res.status !== 201) throw new Error(`create patient failed: ${res.status} ${JSON.stringify(res.body)}`);
  return res.body.patient.id;
}
