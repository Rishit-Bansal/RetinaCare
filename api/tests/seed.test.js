/** Seed: demo users / patients, screenings only from demo_images.json via the ML service, idempotency, clean-up scripts. */
import fs from 'node:fs';
import path from 'node:path';
import request from 'supertest';
import { afterAll, beforeAll, beforeEach, expect, it } from 'vitest';
import { cleanTestPatients, cleanTestUsers } from '../scripts/clean-test.js';
import { resetDatabase } from '../scripts/reset.js';
import { DEMO_PASSWORD, PLACEHOLDER_BABIES, runSeed } from '../scripts/seed.js';
import { newId, nowIso, parseJson } from '../src/db.js';
import { createLogger } from '../src/logger.js';
import { HttpMlClient } from '../src/services/ml.js';
import { overlayKeys } from '../src/services/serialize.js';
import { count, createTestContext, createUser, resetDb } from './helpers/context.js';
import { makePng } from './helpers/fixtures.js';

let ctx;
let repoRoot;
let demoFile;
const messages = [];

function seedOpts(overrides = {}) {
  return {
    db: ctx.db,
    ml: new HttpMlClient(ctx.fakeMl.url, 5000),
    storage: ctx.storage,
    logger: createLogger('silent'),
    demoImagesPath: demoFile,
    mlUrl: ctx.fakeMl.url,
    repoRoot,
    log: (m) => messages.push(m),
    now: new Date('2026-03-01T00:00:00Z'),
    ...overrides,
  };
}

const unreachableMl = () => ({ ml: new HttpMlClient('http://127.0.0.1:1', 2000), mlUrl: 'http://127.0.0.1:1' });

/** A patient with its screenings (oldest first), each with all its images. */
function patientWithScreenings(babyCode) {
  const patient = ctx.db.prepare('SELECT * FROM "Patient" WHERE babyCode = ?').get(babyCode);
  const screenings = ctx.db
    .prepare('SELECT * FROM "Screening" WHERE patientId = ? ORDER BY date ASC')
    .all(patient.id)
    .map((s) => ({ ...s, images: ctx.db.prepare('SELECT * FROM "Image" WHERE screeningId = ? ORDER BY slot').all(s.id) }));
  return { ...patient, screenings };
}

const babyCodes = () => ctx.db.prepare('SELECT babyCode FROM "Patient" ORDER BY babyCode').all().map((p) => p.babyCode);

beforeAll(async () => {
  ctx = await createTestContext();
  resetDb(ctx.db);
  repoRoot = path.join(ctx.tmpDir, 'repo');
  const imgDir = path.join(repoRoot, 'data', 'raw', 'demo');
  fs.mkdirSync(imgDir, { recursive: true });
  fs.writeFileSync(path.join(imgDir, 'a-od.png'), makePng(16, 16, 1));
  fs.writeFileSync(path.join(imgDir, 'a-os.png'), makePng(16, 16, 2));
  fs.writeFileSync(path.join(imgDir, 'a-od-later.png'), makePng(16, 16, 3));
  fs.writeFileSync(path.join(imgDir, 'b-urgent.png'), makePng(16, 16, 4));
  fs.writeFileSync(path.join(imgDir, 'notes.txt'), 'not an image');
  demoFile = path.join(ctx.tmpDir, 'demo_images.json');
});

beforeEach(() => {
  messages.length = 0;
  ctx.fakeMl.reset();
});

afterAll(async () => {
  await ctx.close();
});

it('without demo_images.json: demo users + placeholder babies only, with a clear message', async () => {
  const summary = await runSeed(seedOpts());
  expect(summary.skipped).toBe('no_demo_file');
  expect(summary.screeningsCreated).toBe(0);
  expect(summary.patients).toEqual(PLACEHOLDER_BABIES);
  expect(messages.join('\n')).toMatch(/no demo screenings created: .*was not found/);
  expect(count(ctx.db, 'User')).toBe(3);
  expect(count(ctx.db, 'Screening')).toBe(0);
  expect(ctx.fakeMl.state.calls).toHaveLength(0);

  // The documented demo password works against the API.
  const res = await request(ctx.app).post('/api/auth/login').send({ email: 'specialist@demo.local', password: DEMO_PASSWORD });
  expect(res.status).toBe(200);
  expect(res.body.user.role).toBe('SPECIALIST');
  const worker = await request(ctx.app).post('/api/auth/login').send({ email: 'worker@demo.local', password: DEMO_PASSWORD });
  expect(worker.body.user).toMatchObject({ role: 'WORKER', name: 'Demo Health Worker' });
});

it('re-running keeps one row per demo user and resets the documented password', async () => {
  ctx.db.prepare('UPDATE "User" SET passwordHash = ?, name = ? WHERE email = ?').run('broken', 'Renamed', 'admin@demo.local');
  await runSeed(seedOpts());
  expect(count(ctx.db, 'User')).toBe(3);
  const res = await request(ctx.app).post('/api/auth/login').send({ email: 'admin@demo.local', password: DEMO_PASSWORD });
  expect(res.status).toBe(200);
  expect(res.body.user).toMatchObject({ role: 'ADMIN', name: 'Demo Admin' });
});

it('with demo_images.json but no ML service: users and patients only', async () => {
  fs.writeFileSync(demoFile, JSON.stringify([{ path: 'data/raw/demo/a-od.png', babyCode: 'DEMO-A', eye: 'OD', pmaWeeks: 35 }]));
  const summary = await runSeed(seedOpts(unreachableMl()));
  expect(summary.skipped).toBe('ml_unreachable');
  expect(summary.patients).toEqual(['DEMO-A']);
  expect(messages.join('\n')).toMatch(/ML service at http:\/\/127\.0\.0\.1:1 is not reachable/);
  expect(count(ctx.db, 'Screening')).toBe(0);
  // The placeholder babies from the previous run (no demo file) are gone now that the file lists babies.
  expect(count(ctx.db, 'Patient', `babyCode IN ('DEMO-001', 'DEMO-002', 'DEMO-003')`)).toBe(0);
  expect(messages.join('\n')).toMatch(/removed 3 placeholder demo baby/);
});

it('creates screenings only from listed images via the ML service, grouped by visit; idempotent', async () => {
  fs.writeFileSync(
    demoFile,
    JSON.stringify([
      { path: 'data/raw/demo/a-od.png', babyCode: 'DEMO-A', eye: 'OD', pmaWeeks: 35, camera: 'neo', gaWeeks: 29, bwGrams: 1100, source: 'hvdropdb test split' },
      { path: 'data/raw/demo/a-os.png', babyCode: 'DEMO-A', eye: 'OS', pmaWeeks: 35, camera: 'neo', source: 'hvdropdb test split' },
      { path: 'data/raw/demo/a-od-later.png', babyCode: 'DEMO-A', eye: 'OD', pmaWeeks: 37, camera: 'neo' },
      { path: 'data/raw/demo/b-urgent.png', babyCode: 'DEMO-B', eye: 'os', pmaWeeks: 36, camera: 'retcam3' },
      { path: 'data/raw/demo/missing.png', babyCode: 'DEMO-B', pmaWeeks: 36 },
      { path: 'data/raw/demo/notes.txt', babyCode: 'DEMO-B', pmaWeeks: 36 },
      { path: '../../outside.png', babyCode: 'DEMO-B', pmaWeeks: 36 },
    ]),
  );
  const summary = await runSeed(seedOpts());
  expect(summary.skipped).toBeUndefined();
  expect(summary.screeningsCreated).toBe(3); // A@35 (2 photos), A@37, B@36
  expect(ctx.fakeMl.state.calls).toHaveLength(4);
  expect(ctx.fakeMl.state.calls[0].fields).toMatchObject({ ga_weeks: '29', bw_grams: '1100', pma_weeks: '35', camera: 'neo' });
  const log = messages.join('\n');
  expect(log).toContain('skipping data/raw/demo/missing.png: file not found');
  expect(log).toContain('skipping data/raw/demo/notes.txt: not a JPEG/PNG file');
  expect(log).toContain('skipping ../../outside.png: path is outside the repository');

  const a = patientWithScreenings('DEMO-A');
  expect(a).toMatchObject({ gaWeeks: 29, bwGrams: 1100 }); // filled in from the demo file
  expect(a.screenings.map((s) => [s.pmaWeeks, s.images.length])).toEqual([
    [35, 2],
    [37, 1],
  ]);
  // Visits spaced by PMA: PMA 37 = "now", PMA 35 = two weeks earlier.
  expect(a.screenings[1].date).toBe('2026-03-01T00:00:00.000Z');
  expect(a.screenings[0].date).toBe('2026-02-15T00:00:00.000Z');
  const b = patientWithScreenings('DEMO-B');
  expect(b.screenings[0].summaryDecision).toBe('REFER_URGENT');
  expect(b.screenings[0].images[0].eye).toBe('OS');
  expect(count(ctx.db, 'AuditLog', 'action = ?', 'seed.screening')).toBe(3);

  // Second run: nothing new.
  messages.length = 0;
  const again = await runSeed(seedOpts());
  expect(again.screeningsCreated).toBe(0);
  expect(again.imagesSkippedExisting).toBe(4);
  expect(count(ctx.db, 'Screening')).toBe(3);
  expect(count(ctx.db, 'User')).toBe(3);
});

it('SEED_RESET_DEMO=1 regenerates the demo screenings and deletes the old files', async () => {
  const oldKeys = storedKeys('DEMO-A');
  expect(oldKeys.length).toBeGreaterThan(0);
  process.env.SEED_RESET_DEMO = '1';
  try {
    const summary = await runSeed(seedOpts());
    expect(summary.screeningsCreated).toBe(3);
  } finally {
    delete process.env.SEED_RESET_DEMO;
  }
  expect(messages.join('\n')).toMatch(/SEED_RESET_DEMO=1: removed 3 demo screening\(s\)/);
  expect(count(ctx.db, 'Screening')).toBe(3);
  for (const k of oldKeys) expect(await ctx.storage.exists(k)).toBe(false);
  for (const k of storedKeys('DEMO-A')) expect(await ctx.storage.exists(k)).toBe(true);
});

it('reports an invalid demo file without creating screenings', async () => {
  fs.writeFileSync(demoFile, JSON.stringify([{ babyCode: 'X' }]));
  const summary = await runSeed(seedOpts());
  expect(summary.skipped).toBe('invalid_demo_file');
  expect(messages.join('\n')).toMatch(/not in the expected format \(0\.path/);
  fs.writeFileSync(demoFile, '{ not json');
  expect((await runSeed(seedOpts())).skipped).toBe('invalid_demo_file');
  expect(messages.join('\n')).toMatch(/is not valid JSON/);
});

/** Every stored file key (photo + overlays) of the given baby's screenings. */
function storedKeys(babyCode) {
  const rows = ctx.db
    .prepare(
      `SELECT i.path, r.evidence FROM "Image" i
       JOIN "Screening" s ON s.id = i.screeningId JOIN "Patient" p ON p.id = s.patientId
       LEFT JOIN "Result" r ON r.imageId = i.id WHERE p.babyCode = ?`,
    )
    .all(babyCode);
  return rows.flatMap((im) => [im.path, ...Object.values(overlayKeys(parseJson(im.evidence, {})))].filter((k) => !!k));
}

it('replacing STUB demo screenings with real-model ones also deletes their stored files', async () => {
  resetDb(ctx.db);
  fs.writeFileSync(demoFile, JSON.stringify([{ path: 'data/raw/demo/a-od.png', babyCode: 'DEMO-S', eye: 'OD', pmaWeeks: 35 }]));
  ctx.fakeMl.state.modelVersion = 'STUB';
  expect((await runSeed(seedOpts())).screeningsCreated).toBe(1);
  expect(messages.join('\n')).toMatch(/STUB mode/);
  const stubKeys = storedKeys('DEMO-S');
  expect(stubKeys.length).toBeGreaterThanOrEqual(2); // photo + at least one overlay
  for (const k of stubKeys) expect(await ctx.storage.exists(k)).toBe(true);

  ctx.fakeMl.reset(); // real model version again
  messages.length = 0;
  expect((await runSeed(seedOpts())).screeningsCreated).toBe(1);
  expect(messages.join('\n')).toMatch(/removed 1 demo screening\(s\) seeded earlier with STUB output/);
  for (const k of stubKeys) expect(await ctx.storage.exists(k)).toBe(false);
  for (const k of storedKeys('DEMO-S')) expect(await ctx.storage.exists(k)).toBe(true);
});

it('keeps placeholder babies that have screenings', async () => {
  resetDb(ctx.db);
  fs.rmSync(demoFile, { force: true });
  await runSeed(seedOpts());
  const worker = ctx.db.prepare('SELECT id FROM "User" WHERE email = ?').get('worker@demo.local');
  const p1 = ctx.db.prepare('SELECT id FROM "Patient" WHERE babyCode = ?').get('DEMO-001');
  ctx.db
    .prepare('INSERT INTO "Screening" (id, patientId, operatorId, summaryDecision, date, createdAt) VALUES (?, ?, ?, ?, ?, ?)')
    .run(newId(), p1.id, worker.id, 'NO_REFERRAL', nowIso(), nowIso());
  fs.writeFileSync(demoFile, JSON.stringify([{ path: 'data/raw/demo/a-od.png', babyCode: 'DEMO-A', eye: 'OD', pmaWeeks: 35 }]));
  await runSeed(seedOpts(unreachableMl()));
  expect(babyCodes().filter((c) => PLACEHOLDER_BABIES.includes(c))).toEqual(['DEMO-001']);
});

it('db:clean-test removes E2E-/REVIEW- patients with their screenings and files, and nothing else', async () => {
  resetDb(ctx.db);
  fs.writeFileSync(
    demoFile,
    JSON.stringify([
      { path: 'data/raw/demo/a-od.png', babyCode: 'E2E-123', eye: 'OD', pmaWeeks: 35 },
      { path: 'data/raw/demo/a-os.png', babyCode: 'REVIEW-1', eye: 'OS', pmaWeeks: 35 },
      { path: 'data/raw/demo/b-urgent.png', babyCode: 'DEMO-B', eye: 'OS', pmaWeeks: 36 },
      { path: 'data/raw/demo/a-od-later.png', babyCode: 'e2e-lower', eye: 'OD', pmaWeeks: 35 },
    ]),
  );
  expect((await runSeed(seedOpts())).screeningsCreated).toBe(4);
  const testKeys = [...storedKeys('E2E-123'), ...storedKeys('REVIEW-1')];
  const keptKeys = [...storedKeys('DEMO-B'), ...storedKeys('e2e-lower')];
  expect(testKeys.length).toBeGreaterThanOrEqual(4);

  const res = await cleanTestPatients(ctx.db, ctx.storage);
  expect(res.babyCodes.sort()).toEqual(['E2E-123', 'REVIEW-1']);
  expect(res.screenings).toBe(2);
  // The prefix match is case-sensitive, like before: "e2e-lower" is not a test baby.
  expect(babyCodes()).toEqual(['DEMO-B', 'e2e-lower']);
  expect(count(ctx.db, 'Screening')).toBe(2);
  expect(count(ctx.db, 'Image')).toBe(2);
  for (const k of testKeys) expect(await ctx.storage.exists(k)).toBe(false);
  for (const k of keptKeys) expect(await ctx.storage.exists(k)).toBe(true);
  expect((await cleanTestPatients(ctx.db, ctx.storage)).babyCodes).toEqual([]); // idempotent
});

it('db:reset removes every screening file and leaves empty tables', async () => {
  const keys = [...storedKeys('DEMO-B'), ...storedKeys('e2e-lower')];
  expect(keys.length).toBeGreaterThan(0);
  expect(await resetDatabase(ctx.db, ctx.storage)).toBe(2);
  for (const t of ['User', 'Patient', 'Screening', 'Image', 'Result', 'AuditLog']) expect(count(ctx.db, t)).toBe(0);
  for (const k of keys) expect(await ctx.storage.exists(k)).toBe(false);
  // The schema is back: seeding works again.
  expect((await runSeed(seedOpts())).screeningsCreated).toBe(4);
});

it('db:clean-test removes @e2e.test accounts without screenings and keeps every other account', async () => {
  resetDb(ctx.db);
  const kept = await createUser(ctx.db, 'WORKER', 'real.nurse@example.org');
  const testUser = await createUser(ctx.db, 'WORKER', 'signup-1@e2e.test');
  expect(cleanTestUsers(ctx.db)).toEqual(['signup-1@e2e.test']);
  expect(ctx.db.prepare('SELECT email FROM "User" ORDER BY email').all().map((u) => u.email)).toEqual([kept.email]);
  expect(testUser.id).toBeTruthy();
  expect(cleanTestUsers(ctx.db)).toEqual([]); // idempotent
});
