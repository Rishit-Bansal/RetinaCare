/** Patients: create / validate / list with search and latestScreening / detail with screenings and vsiTrend. */
import { DISCLAIMER } from '../src/constants';
import {
  createPatient,
  createTestContext,
  createUser,
  loginAgent,
  resetDb,
  type TestAgent,
  type TestContext,
  type TestUser,
} from './helpers/context';
import { FIXTURE_MODEL_VERSION, FIXTURE_VSI, makePng } from './helpers/fixtures';

let ctx: TestContext;
let worker: TestUser;
let agent: TestAgent;

beforeAll(async () => {
  ctx = await createTestContext();
  await resetDb(ctx.prisma);
  worker = await createUser(ctx.prisma, 'WORKER');
  agent = await loginAgent(ctx.app, worker.email);
});

afterAll(async () => {
  await ctx.close();
});

describe('POST /api/patients', () => {
  it('registers a baby and writes an audit entry', async () => {
    const res = await agent.post('/api/patients').send({ babyCode: 'PGI-0001', gaWeeks: 29.5, bwGrams: 1150 });
    expect(res.status).toBe(201);
    expect(res.body.patient).toMatchObject({
      babyCode: 'PGI-0001',
      gaWeeks: 29.5,
      bwGrams: 1150,
      createdBy: worker.id,
      latestScreening: null,
    });
    const audit = await ctx.prisma.auditLog.findFirst({ where: { action: 'patient.create', entityId: res.body.patient.id } });
    expect(audit?.userId).toBe(worker.id);
    expect(audit?.meta).toEqual({ babyCode: 'PGI-0001' });
  });

  it('accepts a baby without GA / BW', async () => {
    const res = await agent.post('/api/patients').send({ babyCode: 'PGI-0002' });
    expect(res.status).toBe(201);
    expect(res.body.patient).toMatchObject({ gaWeeks: null, bwGrams: null });
  });

  it('rejects a duplicate baby code with 409', async () => {
    const res = await agent.post('/api/patients').send({ babyCode: 'PGI-0001' });
    expect(res.status).toBe(409);
    expect(res.body.error.code).toBe('BABY_CODE_EXISTS');
  });

  it.each([
    [{}, 'babyCode'],
    [{ babyCode: '   ' }, 'babyCode'],
    [{ babyCode: '<script>' }, 'babyCode'],
    [{ babyCode: 'X-1', gaWeeks: 12 }, 'gaWeeks'], // below 20 weeks
    [{ babyCode: 'X-2', bwGrams: 'heavy' }, 'bwGrams'],
  ])('validates %j', async (body, field) => {
    const res = await agent.post('/api/patients').send(body);
    expect(res.status).toBe(400);
    expect(res.body.error.code).toBe('VALIDATION_ERROR');
    expect(JSON.stringify(res.body.error.details)).toContain(field);
  });
});

describe('GET /api/patients', () => {
  it('lists babies with latestScreening and the disclaimer', async () => {
    const res = await agent.get('/api/patients');
    expect(res.status).toBe(200);
    expect(res.body.disclaimer).toBe(DISCLAIMER);
    expect(res.body).toHaveProperty('modelVersion');
    const codes = res.body.patients.map((p: { babyCode: string }) => p.babyCode);
    expect(codes).toEqual(expect.arrayContaining(['PGI-0001', 'PGI-0002']));
    expect(res.body.patients.every((p: { latestScreening: unknown }) => p.latestScreening === null)).toBe(true);
  });

  it('searches by baby code, case-insensitively', async () => {
    const res = await agent.get('/api/patients?query=pgi-0002');
    expect(res.status).toBe(200);
    expect(res.body.patients.map((p: { babyCode: string }) => p.babyCode)).toEqual(['PGI-0002']);
    const none = await agent.get('/api/patients?query=zzz');
    expect(none.body.patients).toEqual([]);
  });
});

describe('GET /api/patients/:id', () => {
  let patientId: string;

  beforeAll(async () => {
    patientId = await createPatient(agent, 'HIST-01', { gaWeeks: 28, bwGrams: 980 });
    // Visit 1 (older): one reassuring photo. Visit 2 (newer): review + urgent photos.
    const v1 = await agent
      .post('/api/screenings')
      .field('patientId', patientId)
      .field('pmaWeeks', '34')
      .field('date', '2026-01-10')
      .attach('images', makePng(16, 16, 1), { filename: 'ok-1.png', contentType: 'image/png' });
    expect(v1.status).toBe(201);
    const v2 = await agent
      .post('/api/screenings')
      .field('patientId', patientId)
      .field('pmaWeeks', '36')
      .field('date', '2026-01-24')
      .field('eyes', '["OD","OS"]')
      .attach('images', makePng(16, 16, 2), { filename: 'review-1.png', contentType: 'image/png' })
      .attach('images', makePng(16, 16, 3), { filename: 'urgent-2.png', contentType: 'image/png' });
    expect(v2.status).toBe(201);
  });

  it('returns the baby with screenings (newest first, with results) and a VSI trend (oldest first)', async () => {
    const res = await agent.get(`/api/patients/${patientId}`);
    expect(res.status).toBe(200);
    expect(res.body.disclaimer).toBe(DISCLAIMER);
    expect(res.body.modelVersion).toBe(FIXTURE_MODEL_VERSION);
    expect(res.body.patient).toMatchObject({ id: patientId, babyCode: 'HIST-01', gaWeeks: 28, bwGrams: 980 });
    expect(res.body.screenings).toHaveLength(2);
    const [newest, oldest] = res.body.screenings;
    expect(newest.pmaWeeks).toBe(36);
    expect(newest.summaryDecision).toBe('REFER_URGENT');
    expect(newest.images).toHaveLength(2);
    expect(newest.images[1].result.decision.code).toBe('REFER_URGENT');
    expect(oldest.summaryDecision).toBe('NO_REFERRAL');
    expect(res.body.patient.latestScreening.id).toBe(newest.id);
    // Trend point = highest usable VSI per visit: visit 1 -> 2.2 (NO_REFERRAL), visit 2 -> max(5.6, 8.3) = 8.3.
    expect(res.body.vsiTrend.map((p: { pmaWeeks: number; vsi: number }) => [p.pmaWeeks, p.vsi])).toEqual([
      [34, FIXTURE_VSI.NO_REFERRAL],
      [36, FIXTURE_VSI.REFER_URGENT],
    ]);
    expect(res.body.vsiTrend[0].date).toBe('2026-01-10T12:00:00.000Z');
  });

  it('shows the latest screening in the list, most recently screened first', async () => {
    const res = await agent.get('/api/patients');
    expect(res.body.patients[0].babyCode).toBe('HIST-01');
    expect(res.body.patients[0].latestScreening.summaryDecision).toBe('REFER_URGENT');
    expect(res.body.modelVersion).toBe(FIXTURE_MODEL_VERSION);
  });

  it('404 for an unknown baby', async () => {
    const res = await agent.get('/api/patients/does-not-exist');
    expect(res.status).toBe(404);
    expect(res.body.error.code).toBe('NOT_FOUND');
  });
});
