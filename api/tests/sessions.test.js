/**
 * Screening workspace support: adding photos one at a time to a session (POST /api/screenings/:id/images),
 * history filters on GET /api/screenings, per-baby counts on GET /api/patients and dashboard counts (GET /api/stats).
 */
import { afterAll, beforeAll, beforeEach, describe, expect, it } from 'vitest';
import { DISCLAIMER, MAX_IMAGES_PER_SESSION } from '../src/constants.js';
import {
  auditEntries,
  count,
  createPatient,
  createTestContext,
  createUser,
  listFiles,
  loginAgent,
  resetDb,
} from './helpers/context.js';
import { makePng } from './helpers/fixtures.js';

let ctx;
let worker;
let agent;
let patientId;
let otherPatientId;

const png = (name, seed = 1) => ({ buf: makePng(24, 24, seed), name });

function upload(a, files, fields = {}) {
  let req = a.post('/api/screenings').field('patientId', fields.patientId ?? patientId);
  for (const [k, v] of Object.entries(fields)) if (k !== 'patientId') req = req.field(k, v);
  for (const f of files) req = req.attach('images', f.buf, { filename: f.name, contentType: 'image/png' });
  return req;
}

function addPhoto(a, screeningId, name, seed, eye) {
  let req = a.post(`/api/screenings/${screeningId}/images`);
  if (eye !== undefined) req = req.field('eye', eye);
  return req.attach('image', makePng(24, 24, seed), { filename: name, contentType: 'image/png' });
}

const counts = () => ({
  images: count(ctx.db, 'Image'),
  results: count(ctx.db, 'Result'),
  files: listFiles(ctx.config.storageDir).length,
});

beforeAll(async () => {
  ctx = await createTestContext();
  resetDb(ctx.db);
  worker = await createUser(ctx.db, 'WORKER');
  agent = await loginAgent(ctx.app, worker.email);
  patientId = await createPatient(agent, 'SES-01', { gaWeeks: 29, bwGrams: 1200 });
  otherPatientId = await createPatient(agent, 'OTHER-02');
});

beforeEach(() => ctx.fakeMl.reset());

afterAll(async () => {
  await ctx.close();
});

describe('POST /api/screenings/:id/images', () => {
  let screeningId;
  let firstImageId;

  beforeAll(async () => {
    const res = await upload(agent, [png('ok-first.png', 1)], { pmaWeeks: '34', camera: 'neo', eyes: '["OD"]' });
    expect(res.status).toBe(201);
    screeningId = res.body.screening.id;
    firstImageId = res.body.screening.images[0].id;
  });

  it('adds a photo at the next slot, keeps the earlier result and recomputes the summary decision', async () => {
    const res = await addPhoto(agent, screeningId, 'urgent-second.png', 2, 'OS');
    expect(res.status).toBe(201);
    expect(res.body.disclaimer).toBe(DISCLAIMER);
    const s = res.body.screening;
    expect(s.images).toHaveLength(2);
    expect(s.images[0]).toMatchObject({ id: firstImageId, slot: 0, eye: 'OD' });
    expect(s.images[0].result.decision.code).toBe('NO_REFERRAL');
    expect(s.images[1]).toMatchObject({ id: res.body.newImageId, slot: 1, eye: 'OS', originalName: 'urgent-second.png' });
    expect(s.images[1].result.decision.code).toBe('REFER_URGENT');
    expect(s.summaryDecision).toBe('REFER_URGENT');
    // The ML service got the baby's and the visit's fields, as for the first photo.
    expect(ctx.fakeMl.state.calls[0].fields).toMatchObject({ ga_weeks: '29', bw_grams: '1200', pma_weeks: '34', camera: 'neo' });
    const [audit] = auditEntries(ctx.db, 'screening.add_image', 'entityId = ?', res.body.newImageId);
    expect(audit?.userId).toBe(worker.id);
    expect(audit?.meta).toMatchObject({ screeningId, eye: 'OS', decision: 'REFER_URGENT', summaryDecision: 'REFER_URGENT' });
  });

  it('defaults the eye to UNKNOWN and rejects an unknown eye value', async () => {
    const res = await addPhoto(agent, screeningId, 'ok-third.png', 3);
    expect(res.status).toBe(201);
    expect(res.body.screening.images.at(-1)).toMatchObject({ eye: 'UNKNOWN', slot: 2 });
    const bad = await addPhoto(agent, screeningId, 'ok.png', 4, 'middle');
    expect(bad.status).toBe(400);
  });

  it('an ML failure stores nothing and leaves the summary decision unchanged', async () => {
    ctx.fakeMl.state.mode = 'error500';
    const before = counts();
    const res = await addPhoto(agent, screeningId, 'ok-fail.png', 5, 'OD');
    expect(res.status).toBe(502);
    expect(counts()).toEqual(before);
    const s = (await agent.get(`/api/screenings/${screeningId}`)).body.screening;
    expect(s.images).toHaveLength(3);
    expect(s.summaryDecision).toBe('REFER_URGENT');
  });

  it('requires an image, a known screening and a JPEG/PNG photo', async () => {
    expect((await agent.post(`/api/screenings/${screeningId}/images`).field('eye', 'OD')).status).toBe(400);
    expect((await addPhoto(agent, 'nope', 'ok.png', 6)).status).toBe(404);
    const gif = await agent
      .post(`/api/screenings/${screeningId}/images`)
      .attach('image', Buffer.from('GIF89a....'), { filename: 'x.gif', contentType: 'image/gif' });
    expect(gif.status).toBe(415);
  });

  it(`refuses more than ${MAX_IMAGES_PER_SESSION} current photos in one session (409 SESSION_FULL)`, async () => {
    const res = await upload(agent, [png('ok-a.png', 20), png('ok-b.png', 21), png('ok-c.png', 22), png('ok-d.png', 23)]);
    const id = res.body.screening.id;
    for (let i = 4; i < MAX_IMAGES_PER_SESSION; i += 1) {
      expect((await addPhoto(agent, id, `ok-${i}.png`, 30 + i)).status).toBe(201);
    }
    const full = await addPhoto(agent, id, 'ok-extra.png', 99);
    expect(full.status).toBe(409);
    expect(full.body.error.code).toBe('SESSION_FULL');
  });

  it('needs a signed-in user', async () => {
    const { default: request } = await import('supertest');
    const res = await request(ctx.app)
      .post(`/api/screenings/${screeningId}/images`)
      .attach('image', makePng(24, 24, 7), { filename: 'ok.png', contentType: 'image/png' });
    expect(res.status).toBe(401);
  });
});

describe('GET /api/screenings filters', () => {
  beforeAll(async () => {
    await upload(agent, [png('notsure-x.png', 40)], { patientId: otherPatientId, date: '2026-01-10' });
    await upload(agent, [png('ok-y.png', 41)], { patientId: otherPatientId, date: '2026-02-20' });
  });

  it('filters by part of the baby code, case-insensitively, and reports the total', async () => {
    const res = await agent.get('/api/screenings?query=other&limit=1');
    expect(res.status).toBe(200);
    expect(res.body.total).toBe(2);
    expect(res.body.screenings).toHaveLength(1);
    expect(res.body.screenings[0].patient.babyCode).toBe('OTHER-02');
    const page2 = await agent.get('/api/screenings?query=other&limit=1&offset=1');
    expect(page2.body.screenings).toHaveLength(1);
    expect(page2.body.screenings[0].id).not.toBe(res.body.screenings[0].id);
    expect(page2.body.offset).toBe(1);
  });

  it('filters by summary decision and by visit date range (inclusive)', async () => {
    const byDecision = await agent.get('/api/screenings?decision=NOT_SURE');
    expect(byDecision.body.screenings.map((s) => s.summaryDecision)).toEqual(['NOT_SURE']);
    const jan = await agent.get('/api/screenings?from=2026-01-10&to=2026-01-10');
    expect(jan.body.total).toBe(1);
    expect(jan.body.screenings[0].date.slice(0, 10)).toBe('2026-01-10');
    const range = await agent.get('/api/screenings?from=2026-01-01&to=2026-02-28');
    expect(range.body.total).toBe(2);
  });

  it('rejects unknown decisions, impossible or malformed dates and bad offsets (400, never 500)', async () => {
    expect((await agent.get('/api/screenings?decision=MAYBE')).status).toBe(400);
    expect((await agent.get('/api/screenings?from=10-01-2026')).status).toBe(400);
    expect((await agent.get('/api/screenings?to=2026-02-30')).status).toBe(400);
    expect((await agent.get('/api/screenings?from=2026-01-01T00:00:00')).status).toBe(400); // no time zone
    expect((await agent.get('/api/screenings?offset=-1')).status).toBe(400);
    expect((await agent.get('/api/screenings?offset=1e20')).status).toBe(400);
    expect((await upload(agent, [png('ok-bad-date.png', 45)], { date: '2026-02-30' })).status).toBe(400);
  });

  it("accepts exact instants so a viewer's local day can be filtered (to is exclusive)", async () => {
    // The 2026-01-10 visit is stored at 12:00Z. A viewer at UTC+5:30 asks for their local 10 January.
    const local = await agent.get('/api/screenings?from=2026-01-09T18:30:00.000Z&to=2026-01-10T18:30:00.000Z');
    expect(local.status).toBe(200);
    expect(local.body.total).toBe(1);
    const after = await agent.get(`/api/screenings?from=2026-01-10T12:00:00.001Z&to=${encodeURIComponent('2026-01-11T00:00:00+05:30')}`);
    expect(after.status).toBe(200);
    expect(after.body.total).toBe(0);
  });
});

describe('patient counts and dashboard stats', () => {
  it('GET /api/patients pages in SQL, most recently screened first, and reports the total', async () => {
    const all = await agent.get('/api/patients');
    expect(all.body.total).toBe(count(ctx.db, 'Patient'));
    const latest = ctx.db
      .prepare('SELECT p.babyCode FROM "Screening" s JOIN "Patient" p ON p.id = s.patientId ORDER BY s.date DESC LIMIT 1')
      .get();
    const first = await agent.get('/api/patients?limit=1');
    expect(first.body.patients).toHaveLength(1);
    expect(first.body.total).toBe(all.body.total);
    expect(first.body.patients[0].babyCode).toBe(latest.babyCode);
    const second = await agent.get('/api/patients?limit=1&offset=1');
    expect(second.body.patients[0].id).not.toBe(first.body.patients[0].id);
  });

  it('GET /api/patients carries screening and photo counts per baby', async () => {
    const res = await agent.get('/api/patients');
    const other = res.body.patients.find((p) => p.babyCode === 'OTHER-02');
    expect(other).toMatchObject({ screeningCount: 2, imageCount: 2 });
    const detail = await agent.get(`/api/patients/${otherPatientId}`);
    expect(detail.body.patient).toMatchObject({ screeningCount: 2, imageCount: 2 });
  });

  it('GET /api/stats counts babies, screenings, current photos and summary decisions from the database', async () => {
    const res = await agent.get('/api/stats');
    expect(res.status).toBe(200);
    expect(res.body.disclaimer).toBe(DISCLAIMER);
    expect(res.body.patients).toBe(count(ctx.db, 'Patient'));
    expect(res.body.screenings).toBe(count(ctx.db, 'Screening'));
    const current = ctx.db.prepare('SELECT COUNT(*) AS n FROM "Image" WHERE replacedAt IS NULL').get().n;
    expect(res.body.images).toBe(current);
    const total = Object.values(res.body.byDecision).reduce((a, b) => a + b, 0);
    expect(total).toBe(res.body.screenings);
    expect(res.body.byDecision.NOT_SURE).toBeGreaterThanOrEqual(1);
    expect(typeof res.body.lastScreeningAt).toBe('string');
    expect(res.body.screeningsLast7Days).toBeGreaterThanOrEqual(1);
  });
});
