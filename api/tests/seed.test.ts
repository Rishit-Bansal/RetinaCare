/** Seed: demo users / patients, screenings only from demo_images.json via the ML service, idempotency. */
import fs from 'node:fs';
import path from 'node:path';
import request from 'supertest';
import { createLogger } from '../src/logger';
import { HttpMlClient } from '../src/services/ml';
import { DEMO_PASSWORD, PLACEHOLDER_BABIES, runSeed, type SeedOptions } from '../prisma/seed';
import { cleanTestPatients } from '../scripts/clean-test';
import { overlayKeys } from '../src/services/serialize';
import { createTestContext, resetDb, type TestContext } from './helpers/context';
import { makePng } from './helpers/fixtures';

let ctx: TestContext;
let repoRoot: string;
let demoFile: string;
const messages: string[] = [];

function seedOpts(overrides: Partial<SeedOptions> = {}): SeedOptions {
  return {
    prisma: ctx.prisma,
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

beforeAll(async () => {
  ctx = await createTestContext();
  await resetDb(ctx.prisma);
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
  expect(await ctx.prisma.user.count()).toBe(3);
  expect(await ctx.prisma.screening.count()).toBe(0);
  expect(ctx.fakeMl.state.calls).toHaveLength(0);

  // The documented demo password works against the API.
  const res = await request(ctx.app).post('/api/auth/login').send({ email: 'specialist@demo.local', password: DEMO_PASSWORD });
  expect(res.status).toBe(200);
  expect(res.body.user.role).toBe('SPECIALIST');
});

it('with demo_images.json but no ML service: users and patients only', async () => {
  fs.writeFileSync(demoFile, JSON.stringify([{ path: 'data/raw/demo/a-od.png', babyCode: 'DEMO-A', eye: 'OD', pmaWeeks: 35 }]));
  const summary = await runSeed(seedOpts({ ml: new HttpMlClient('http://127.0.0.1:1', 2000), mlUrl: 'http://127.0.0.1:1' }));
  expect(summary.skipped).toBe('ml_unreachable');
  expect(summary.patients).toEqual(['DEMO-A']);
  expect(messages.join('\n')).toMatch(/ML service at http:\/\/127\.0\.0\.1:1 is not reachable/);
  expect(await ctx.prisma.screening.count()).toBe(0);
  // The placeholder babies from the previous run (no demo file) are gone now that the file lists babies.
  expect(await ctx.prisma.patient.count({ where: { babyCode: { in: PLACEHOLDER_BABIES } } })).toBe(0);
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
  expect(ctx.fakeMl.state.calls[0]!.fields).toMatchObject({ ga_weeks: '29', bw_grams: '1100', pma_weeks: '35', camera: 'neo' });
  const log = messages.join('\n');
  expect(log).toContain('skipping data/raw/demo/missing.png: file not found');
  expect(log).toContain('skipping data/raw/demo/notes.txt: not a JPEG/PNG file');
  expect(log).toContain('skipping ../../outside.png: path is outside the repository');

  const a = await ctx.prisma.patient.findUniqueOrThrow({
    where: { babyCode: 'DEMO-A' },
    include: { screenings: { orderBy: { date: 'asc' }, include: { images: true } } },
  });
  expect(a.screenings.map((s) => [s.pmaWeeks, s.images.length])).toEqual([
    [35, 2],
    [37, 1],
  ]);
  // Visits spaced by PMA: PMA 37 = "now", PMA 35 = two weeks earlier.
  expect(a.screenings[1]!.date.toISOString()).toBe('2026-03-01T00:00:00.000Z');
  expect(a.screenings[0]!.date.toISOString()).toBe('2026-02-15T00:00:00.000Z');
  const b = await ctx.prisma.patient.findUniqueOrThrow({ where: { babyCode: 'DEMO-B' }, include: { screenings: { include: { images: true } } } });
  expect(b.screenings[0]!.summaryDecision).toBe('REFER_URGENT');
  expect(b.screenings[0]!.images[0]!.eye).toBe('OS');
  expect(await ctx.prisma.auditLog.count({ where: { action: 'seed.screening' } })).toBe(3);

  // Second run: nothing new.
  messages.length = 0;
  const again = await runSeed(seedOpts());
  expect(again.screeningsCreated).toBe(0);
  expect(again.imagesSkippedExisting).toBe(4);
  expect(await ctx.prisma.screening.count()).toBe(3);
  expect(await ctx.prisma.user.count()).toBe(3);
});

it('reports an invalid demo file without creating screenings', async () => {
  fs.writeFileSync(demoFile, JSON.stringify([{ babyCode: 'X' }]));
  const summary = await runSeed(seedOpts());
  expect(summary.skipped).toBe('invalid_demo_file');
  expect(messages.join('\n')).toMatch(/not in the expected format \(0\.path/);
});

/** Every stored file key (photo + overlays) of the given baby's screenings. */
async function storedKeys(babyCode: string): Promise<string[]> {
  const rows = await ctx.prisma.image.findMany({ where: { screening: { patient: { babyCode } } }, include: { result: true } });
  return rows.flatMap((im) => [im.path, ...Object.values(overlayKeys(im.result?.evidence))].filter((k): k is string => !!k));
}

it('replacing STUB demo screenings with real-model ones also deletes their stored files', async () => {
  await resetDb(ctx.prisma);
  fs.writeFileSync(demoFile, JSON.stringify([{ path: 'data/raw/demo/a-od.png', babyCode: 'DEMO-S', eye: 'OD', pmaWeeks: 35 }]));
  ctx.fakeMl.state.modelVersion = 'STUB';
  expect((await runSeed(seedOpts())).screeningsCreated).toBe(1);
  const stubKeys = await storedKeys('DEMO-S');
  expect(stubKeys.length).toBeGreaterThanOrEqual(2); // photo + at least one overlay
  for (const k of stubKeys) expect(await ctx.storage.exists(k)).toBe(true);

  ctx.fakeMl.reset(); // real model version again
  messages.length = 0;
  expect((await runSeed(seedOpts())).screeningsCreated).toBe(1);
  expect(messages.join('\n')).toMatch(/removed 1 demo screening\(s\) seeded earlier with STUB output/);
  for (const k of stubKeys) expect(await ctx.storage.exists(k)).toBe(false);
  for (const k of await storedKeys('DEMO-S')) expect(await ctx.storage.exists(k)).toBe(true);
});

it('keeps placeholder babies that have screenings', async () => {
  await resetDb(ctx.prisma);
  fs.rmSync(demoFile, { force: true });
  await runSeed(seedOpts());
  const worker = await ctx.prisma.user.findUniqueOrThrow({ where: { email: 'worker@demo.local' } });
  const p1 = await ctx.prisma.patient.findUniqueOrThrow({ where: { babyCode: 'DEMO-001' } });
  await ctx.prisma.screening.create({ data: { patientId: p1.id, operatorId: worker.id, summaryDecision: 'NO_REFERRAL' } });
  fs.writeFileSync(demoFile, JSON.stringify([{ path: 'data/raw/demo/a-od.png', babyCode: 'DEMO-A', eye: 'OD', pmaWeeks: 35 }]));
  await runSeed(seedOpts({ ml: new HttpMlClient('http://127.0.0.1:1', 2000), mlUrl: 'http://127.0.0.1:1' }));
  const left = await ctx.prisma.patient.findMany({ where: { babyCode: { in: PLACEHOLDER_BABIES } }, select: { babyCode: true } });
  expect(left.map((p) => p.babyCode)).toEqual(['DEMO-001']);
});

it('db:clean-test removes E2E-/REVIEW- patients with their screenings and files, and nothing else', async () => {
  await resetDb(ctx.prisma);
  fs.writeFileSync(
    demoFile,
    JSON.stringify([
      { path: 'data/raw/demo/a-od.png', babyCode: 'E2E-123', eye: 'OD', pmaWeeks: 35 },
      { path: 'data/raw/demo/a-os.png', babyCode: 'REVIEW-1', eye: 'OS', pmaWeeks: 35 },
      { path: 'data/raw/demo/b-urgent.png', babyCode: 'DEMO-B', eye: 'OS', pmaWeeks: 36 },
    ]),
  );
  expect((await runSeed(seedOpts())).screeningsCreated).toBe(3);
  const testKeys = [...(await storedKeys('E2E-123')), ...(await storedKeys('REVIEW-1'))];
  const demoKeys = await storedKeys('DEMO-B');
  expect(testKeys.length).toBeGreaterThanOrEqual(4);

  const res = await cleanTestPatients(ctx.prisma, ctx.storage);
  expect(res.babyCodes.sort()).toEqual(['E2E-123', 'REVIEW-1']);
  expect(res.screenings).toBe(2);
  expect((await ctx.prisma.patient.findMany({ select: { babyCode: true } })).map((p) => p.babyCode)).toEqual(['DEMO-B']);
  expect(await ctx.prisma.screening.count()).toBe(1);
  for (const k of testKeys) expect(await ctx.storage.exists(k)).toBe(false);
  for (const k of demoKeys) expect(await ctx.storage.exists(k)).toBe(true);
  expect((await cleanTestPatients(ctx.prisma, ctx.storage)).babyCodes).toEqual([]); // idempotent
});
