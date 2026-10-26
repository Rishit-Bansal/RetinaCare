/**
 * Screenings: upload validation, ML calls, storage of originals + overlay files, summary decision,
 * ML failures (502, nothing stored), retake, recent list, image streaming, PDF report, audit log.
 */
import path from 'node:path';
import { DISCLAIMER } from '../src/constants';
import {
  binaryParser,
  createPatient,
  createTestContext,
  createUser,
  listFiles,
  loginAgent,
  resetDb,
  type TestAgent,
  type TestContext,
  type TestUser,
} from './helpers/context';
import { FIXTURE_MODEL_VERSION, FIXTURE_VSI, makeFakeJpeg, makePng, OVERLAY_PNG } from './helpers/fixtures';

// pdf-parse's index.js runs a self-test when it has no parent module; import the library file directly.
// eslint-disable-next-line @typescript-eslint/no-require-imports
const pdfParse = require('pdf-parse/lib/pdf-parse.js') as (buf: Buffer) => Promise<{ text: string; numpages: number }>;

let ctx: TestContext;
let worker: TestUser;
let agent: TestAgent;
let patientId: string;

const png = (name: string, seed = 1) => ({ buf: makePng(24, 24, seed), name });

function upload(a: TestAgent, files: Array<{ buf: Buffer; name: string; type?: string }>, fields: Record<string, string> = {}) {
  let req = a.post('/api/screenings').field('patientId', fields.patientId ?? patientId);
  for (const [k, v] of Object.entries(fields)) if (k !== 'patientId') req = req.field(k, v);
  for (const f of files) req = req.attach('images', f.buf, { filename: f.name, contentType: f.type ?? 'image/png' });
  return req;
}

async function counts() {
  return {
    screenings: await ctx.prisma.screening.count(),
    images: await ctx.prisma.image.count(),
    results: await ctx.prisma.result.count(),
    files: listFiles(ctx.config.storageDir).length,
  };
}

beforeAll(async () => {
  ctx = await createTestContext();
  await resetDb(ctx.prisma);
  worker = await createUser(ctx.prisma, 'WORKER');
  agent = await loginAgent(ctx.app, worker.email);
  patientId = await createPatient(agent, 'SCR-01', { gaWeeks: 30, bwGrams: 1300 });
});

beforeEach(() => ctx.fakeMl.reset());

afterAll(async () => {
  await ctx.close();
});

describe('POST /api/screenings', () => {
  it('creates a screening from 1 image: ML called with the clinical fields, files + rows stored', async () => {
    const res = await upload(agent, [png('ok-single.png')], { pmaWeeks: '35.5', camera: 'neo', eyes: '["OD"]' });
    expect(res.status).toBe(201);
    expect(res.body.disclaimer).toBe(DISCLAIMER);
    expect(res.body.modelVersion).toBe(FIXTURE_MODEL_VERSION);
    expect(res.body.demoMode).toBeUndefined();

    const s = res.body.screening;
    expect(s).toMatchObject({ patientId, pmaWeeks: 35.5, camera: 'neo', summaryDecision: 'NO_REFERRAL', demoMode: false });
    expect(s.operator).toMatchObject({ id: worker.id });
    expect(s.patient.babyCode).toBe('SCR-01');
    expect(s.reportUrl).toBe(`/api/screenings/${s.id}/report.pdf`);
    expect(s.images).toHaveLength(1);
    const img = s.images[0];
    expect(img).toMatchObject({ eye: 'OD', slot: 0, mime: 'image/png', originalName: 'ok-single.png', url: `/api/images/${img.id}` });
    expect(img.result.vsi).toBe(FIXTURE_VSI.NO_REFERRAL);
    expect(img.result.decision).toEqual({ code: 'NO_REFERRAL', reasons: [] });
    expect(img.result.probs).toEqual({ normal: 0.8, preplus: 0.1, plus: 0.1 });
    expect(img.result.evidence.vessel_features.tortuosity_top10).toBe(1.234);
    expect(img.result.evidence.overlays).toEqual({
      vessels: `/api/images/${img.id}/overlays/vessels`,
      ridge: null, // the fixture returns an empty ridge overlay
      gradcam: `/api/images/${img.id}/overlays/gradcam`,
    });

    // The ML service received the image and the baby's clinical fields.
    expect(ctx.fakeMl.state.calls).toHaveLength(1);
    expect(ctx.fakeMl.state.calls[0]).toMatchObject({
      filename: 'ok-single.png',
      mime: 'image/png',
      fields: { ga_weeks: '30', bw_grams: '1300', pma_weeks: '35.5', camera: 'neo' },
    });

    // Original + 2 overlay PNGs are stored as files; the DB keeps storage keys, never base64.
    const files = listFiles(ctx.config.storageDir).filter((f) => f.includes(img.id));
    expect(files.map((f) => path.basename(f)).sort()).toEqual(['original.png', 'overlay-gradcam.png', 'overlay-vessels.png']);
    const row = await ctx.prisma.result.findUniqueOrThrow({ where: { imageId: img.id } });
    expect(row.modelVersion).toBe(FIXTURE_MODEL_VERSION);
    expect(row.decision).toBe('NO_REFERRAL');
    expect(JSON.stringify(row.evidence)).not.toContain(OVERLAY_PNG.toString('base64'));
    expect(JSON.stringify(row.rawResponse)).not.toContain(OVERLAY_PNG.toString('base64'));
    expect((row.evidence as { overlays: { vessels: string } }).overlays.vessels).toMatch(/overlay-vessels\.png$/);
    const image = await ctx.prisma.image.findUniqueOrThrow({ where: { id: img.id } });
    expect(image.sizeBytes).toBe(makePng(24, 24, 1).length);
    expect(image.md5).toMatch(/^[0-9a-f]{32}$/);

    const audit = await ctx.prisma.auditLog.findFirst({ where: { action: 'screening.create', entityId: s.id } });
    expect(audit?.userId).toBe(worker.id);
  });

  it('creates a screening from 4 images with eyes aligned to the files', async () => {
    const res = await upload(
      agent,
      [png('ok-a.png', 1), png('ok-b.png', 2), { buf: makeFakeJpeg(), name: 'ok-c.jpg', type: 'image/jpeg' }, png('ok-d.png', 4)],
      { eyes: '["OD","OS","OD","unknown"]' },
    );
    expect(res.status).toBe(201);
    const imgs = res.body.screening.images;
    expect(imgs.map((i: { eye: string }) => i.eye)).toEqual(['OD', 'OS', 'OD', 'UNKNOWN']);
    expect(imgs.map((i: { slot: number }) => i.slot)).toEqual([0, 1, 2, 3]);
    expect(imgs[2].mime).toBe('image/jpeg');
    expect(ctx.fakeMl.state.calls.map((c) => c.filename)).toEqual(['ok-a.png', 'ok-b.png', 'ok-c.jpg', 'ok-d.png']);
  });

  it.each([
    [['ok.png', 'urgent.png', 'retake.png'], 'REFER_URGENT'],
    [['notsure.png', 'review.png', 'ok.png'], 'REFER_REVIEW'],
    [['retake.png', 'notsure.png'], 'NOT_SURE'],
    [['ok.png', 'retake.png'], 'RETAKE'],
    [['ok.png', 'ok2.png'], 'NO_REFERRAL'],
  ])('summary decision of %j is %s', async (names, expected) => {
    const res = await upload(agent, names.map((n, i) => png(n, i + 1)));
    expect(res.status).toBe(201);
    expect(res.body.screening.summaryDecision).toBe(expected);
    const row = await ctx.prisma.screening.findUniqueOrThrow({ where: { id: res.body.screening.id } });
    expect(row.summaryDecision).toBe(expected);
  });

  it('labels STUB results as demo mode', async () => {
    ctx.fakeMl.state.modelVersion = 'STUB';
    const res = await upload(agent, [png('ok-stub.png')]);
    expect(res.status).toBe(201);
    expect(res.body).toMatchObject({ disclaimer: DISCLAIMER, modelVersion: 'STUB', demoMode: true });
    expect(res.body.screening.demoMode).toBe(true);
    expect(res.body.screening.images[0].result.demoMode).toBe(true);
  });

  describe('upload validation (nothing is analysed or stored)', () => {
    let before: Awaited<ReturnType<typeof counts>>;
    beforeEach(async () => {
      before = await counts();
    });
    afterEach(async () => {
      expect(await counts()).toEqual(before);
      expect(ctx.fakeMl.state.calls).toHaveLength(0);
    });

    it('rejects 0 images', async () => {
      const res = await agent.post('/api/screenings').field('patientId', patientId);
      expect(res.status).toBe(400);
      expect(res.body.error.code).toBe('IMAGE_COUNT');
    });

    it('rejects 5 images', async () => {
      const res = await upload(agent, [1, 2, 3, 4, 5].map((i) => png(`ok-${i}.png`, i)));
      expect(res.status).toBe(400);
      expect(res.body.error.code).toBe('TOO_MANY_FILES');
    });

    it('rejects a non-image MIME type', async () => {
      const res = await upload(agent, [{ buf: Buffer.from('hello'), name: 'notes.txt', type: 'text/plain' }]);
      expect(res.status).toBe(415);
      expect(res.body.error.code).toBe('UNSUPPORTED_MEDIA_TYPE');
    });

    it('rejects a file whose content is not JPEG/PNG even if declared as PNG', async () => {
      const res = await upload(agent, [{ buf: Buffer.from('GIF89a fake'), name: 'x.png', type: 'image/png' }]);
      expect(res.status).toBe(415);
    });

    it('rejects files larger than 10 MB', async () => {
      const big = Buffer.concat([makePng(4, 4), Buffer.alloc(10 * 1024 * 1024 + 1)]);
      const res = await upload(agent, [{ buf: big, name: 'big.png' }]);
      expect(res.status).toBe(413);
      expect(res.body.error.code).toBe('FILE_TOO_LARGE');
    });

    it('rejects eyes that do not match the number of files', async () => {
      const res = await upload(agent, [png('ok.png')], { eyes: '["OD","OS"]' });
      expect(res.status).toBe(400);
    });

    it('rejects an unknown baby with 404', async () => {
      const res = await upload(agent, [png('ok.png')], { patientId: 'missing-baby' });
      expect(res.status).toBe(404);
    });

    it('rejects an out-of-range PMA', async () => {
      const res = await upload(agent, [png('ok.png')], { pmaWeeks: '5' });
      expect(res.status).toBe(400);
      expect(res.body.error.code).toBe('VALIDATION_ERROR');
    });
  });

  describe('ML failures -> 502 and no partial data', () => {
    let before: Awaited<ReturnType<typeof counts>>;
    beforeEach(async () => {
      before = await counts();
    });
    afterEach(async () => {
      expect(await counts()).toEqual(before);
    });

    it('ML returns HTTP 500', async () => {
      ctx.fakeMl.state.mode = 'error500';
      const res = await upload(agent, [png('ok.png')]);
      expect(res.status).toBe(502);
      expect(res.body.error.code).toBe('ML_ERROR');
    });

    it('ML fails on the 3rd of 4 images', async () => {
      ctx.fakeMl.state.failOnCall = 3;
      const res = await upload(agent, [1, 2, 3, 4].map((i) => png(`ok-${i}.png`, i)));
      expect(res.status).toBe(502);
      expect(ctx.fakeMl.state.calls).toHaveLength(3); // stops at the first failure
    });

    it('ML refuses an undecodable photo -> 422 IMAGE_REJECTED', async () => {
      const res = await upload(agent, [png('ok-1.png', 1), png('corrupt-2.png', 2)]);
      expect(res.status).toBe(422);
      expect(res.body.error.code).toBe('IMAGE_REJECTED');
    });

    it('ML returns a body that breaks the contract', async () => {
      ctx.fakeMl.state.mode = 'garbage';
      const res = await upload(agent, [png('ok.png')]);
      expect(res.status).toBe(502);
      expect(res.body.error.code).toBe('ML_BAD_RESPONSE');
    });

    it('ML service is not reachable', async () => {
      const down = await createTestContext({ mlUrl: 'http://127.0.0.1:1' });
      try {
        const a = await loginAgent(down.app, worker.email);
        const res = await upload(a, [png('ok.png')]);
        expect(res.status).toBe(502);
        expect(res.body.error.code).toBe('ML_UNAVAILABLE');
        expect(listFiles(down.config.storageDir)).toEqual([]);
      } finally {
        await down.close();
      }
    });
  });
});

describe('reading screenings and images', () => {
  let screeningId: string;
  let imageId: string;

  beforeAll(async () => {
    const res = await upload(agent, [png('review-read.png', 9)], { eyes: '["OS"]', date: '2026-02-01' });
    screeningId = res.body.screening.id;
    imageId = res.body.screening.images[0].id;
  });

  it('GET /api/screenings/:id returns the screening with results', async () => {
    const res = await agent.get(`/api/screenings/${screeningId}`);
    expect(res.status).toBe(200);
    expect(res.body.disclaimer).toBe(DISCLAIMER);
    expect(res.body.modelVersion).toBe(FIXTURE_MODEL_VERSION);
    expect(res.body.screening.images[0].result.decision.code).toBe('REFER_REVIEW');
    expect((await agent.get('/api/screenings/unknown-id')).status).toBe(404);
  });

  it('GET /api/screenings?limit= lists recent screenings, newest first', async () => {
    const res = await agent.get('/api/screenings?limit=3');
    expect(res.status).toBe(200);
    expect(res.body.disclaimer).toBe(DISCLAIMER);
    expect(res.body.screenings).toHaveLength(3);
    const dates = res.body.screenings.map((s: { date: string }) => Date.parse(s.date));
    expect([...dates].sort((a, b) => b - a)).toEqual(dates);
    expect((await agent.get('/api/screenings?limit=0')).status).toBe(400);
    const byPatient = await agent.get(`/api/screenings?patientId=${patientId}&limit=100`);
    expect(byPatient.body.screenings.every((s: { patientId: string }) => s.patientId === patientId)).toBe(true);
  });

  it('GET /api/images/:id streams the stored original', async () => {
    const res = await agent.get(`/api/images/${imageId}`).buffer(true).parse(binaryParser);
    expect(res.status).toBe(200);
    expect(res.headers['content-type']).toBe('image/png');
    expect((res.body as Buffer).equals(makePng(24, 24, 9))).toBe(true);
    expect((await agent.get('/api/images/unknown')).status).toBe(404);
  });

  it('GET /api/images/:id/overlays/:kind streams stored overlays', async () => {
    const res = await agent.get(`/api/images/${imageId}/overlays/vessels`).buffer(true).parse(binaryParser);
    expect(res.status).toBe(200);
    expect(res.headers['content-type']).toBe('image/png');
    expect((res.body as Buffer).equals(OVERLAY_PNG)).toBe(true);
    expect((await agent.get(`/api/images/${imageId}/overlays/ridge`)).status).toBe(404); // none stored
    expect((await agent.get(`/api/images/${imageId}/overlays/bogus`)).status).toBe(404);
  });
});

describe('POST /api/screenings/:id/images/:imageId/retake', () => {
  let screeningId: string;
  let retakeImageId: string;
  let okImageId: string;

  beforeAll(async () => {
    const res = await upload(agent, [png('retake-1.png', 11), png('ok-2.png', 12)], { eyes: '["OD","OS"]' });
    expect(res.body.screening.summaryDecision).toBe('RETAKE');
    screeningId = res.body.screening.id;
    retakeImageId = res.body.screening.images[0].id;
    okImageId = res.body.screening.images[1].id;
  });

  it('ML failure during a retake changes nothing', async () => {
    ctx.fakeMl.state.mode = 'error500';
    const before = await counts();
    const res = await agent
      .post(`/api/screenings/${screeningId}/images/${retakeImageId}/retake`)
      .attach('image', makePng(24, 24, 13), { filename: 'urgent-retake.png', contentType: 'image/png' });
    expect(res.status).toBe(502);
    expect(await counts()).toEqual(before);
    const s = await ctx.prisma.screening.findUniqueOrThrow({ where: { id: screeningId } });
    expect(s.summaryDecision).toBe('RETAKE');
  });

  it('replaces the photo, re-analyses it and recomputes the summary decision', async () => {
    const res = await agent
      .post(`/api/screenings/${screeningId}/images/${retakeImageId}/retake`)
      .attach('image', makePng(24, 24, 14), { filename: 'urgent-retake.png', contentType: 'image/png' });
    expect(res.status).toBe(200);
    expect(res.body.disclaimer).toBe(DISCLAIMER);
    expect(res.body.replacedImageId).toBe(retakeImageId);
    const s = res.body.screening;
    expect(s.summaryDecision).toBe('REFER_URGENT');
    expect(s.images).toHaveLength(2);
    expect(s.images[0]).toMatchObject({ id: res.body.newImageId, slot: 0, eye: 'OD' }); // keeps slot and eye
    expect(s.images[0].result.decision.code).toBe('REFER_URGENT');
    expect(s.images[1].id).toBe(okImageId);
    expect(ctx.fakeMl.state.calls[0]!.fields).toMatchObject({ ga_weeks: '30', bw_grams: '1300' });

    // The replaced photo is kept for the audit trail (replacedAt set) and still streamable.
    const old = await ctx.prisma.image.findUniqueOrThrow({ where: { id: retakeImageId } });
    expect(old.replacedAt).not.toBeNull();
    expect((await agent.get(`/api/images/${retakeImageId}`)).status).toBe(200);

    const audit = await ctx.prisma.auditLog.findFirst({ where: { action: 'screening.retake', entityId: res.body.newImageId } });
    expect(audit?.meta).toMatchObject({ screeningId, replacedImageId: retakeImageId, summaryDecision: 'REFER_URGENT' });
  });

  it('refuses to retake an already replaced photo (409) or an unknown one (404)', async () => {
    const again = await agent
      .post(`/api/screenings/${screeningId}/images/${retakeImageId}/retake`)
      .attach('image', makePng(24, 24, 15), { filename: 'ok.png', contentType: 'image/png' });
    expect(again.status).toBe(409);
    const unknown = await agent
      .post(`/api/screenings/${screeningId}/images/nope/retake`)
      .attach('image', makePng(24, 24, 15), { filename: 'ok.png', contentType: 'image/png' });
    expect(unknown.status).toBe(404);
  });

  it('requires an image', async () => {
    const res = await agent.post(`/api/screenings/${screeningId}/images/${okImageId}/retake`).field('eye', 'OS');
    expect(res.status).toBe(400);
    expect(res.body.error.code).toBe('IMAGE_REQUIRED');
  });
});

describe('GET /api/screenings/:id/report.pdf', () => {
  it('returns a one-page A4 PDF with the disclaimer, baby code and decisions', async () => {
    const created = await upload(
      agent,
      [png('urgent-pdf.png', 21), png('ok-pdf.png', 22), png('retake-pdf.png', 23), png('notsure-pdf.png', 24)],
      { eyes: '["OD","OS","OD","OS"]', pmaWeeks: '36', camera: 'retcam3' },
    );
    expect(created.status).toBe(201);
    const id = created.body.screening.id;
    const res = await agent.get(`/api/screenings/${id}/report.pdf`).buffer(true).parse(binaryParser);
    expect(res.status).toBe(200);
    expect(res.headers['content-type']).toBe('application/pdf');
    expect(res.headers['content-disposition']).toMatch(/attachment; filename="rop-report-SCR-01-\d{4}-\d{2}-\d{2}\.pdf"/);
    expect(res.headers['x-disclaimer']).toBe(DISCLAIMER);
    const pdf = res.body as Buffer;
    expect(pdf.subarray(0, 4).toString('latin1')).toBe('%PDF');
    const parsed = await pdfParse(pdf);
    expect(parsed.numpages).toBe(1);
    const text = parsed.text.replace(/\s+/g, ' ');
    expect(text).toContain(DISCLAIMER);
    expect(text).toContain('SCR-01');
    expect(text).toContain('Refer urgently');
    expect(text).toContain('Retake photo');
    expect(text).toContain('RetCam 3');
    expect(text).toContain(FIXTURE_MODEL_VERSION);
    expect(text).toContain('Vascular Severity Index');
    expect(text).not.toContain('DEMO MODE');

    const audit = await ctx.prisma.auditLog.findFirst({ where: { action: 'report.download', entityId: id } });
    expect(audit?.userId).toBe(worker.id);
  });

  it('marks STUB reports as DEMO MODE — NOT TRAINED', async () => {
    ctx.fakeMl.state.modelVersion = 'STUB';
    const created = await upload(agent, [png('ok-stub-pdf.png', 31)]);
    const res = await agent.get(`/api/screenings/${created.body.screening.id}/report.pdf`).buffer(true).parse(binaryParser);
    expect(res.status).toBe(200);
    expect(res.headers['x-demo-mode']).toBe('true');
    const text = (await pdfParse(res.body as Buffer)).text.replace(/\s+/g, ' ');
    expect(text).toContain('DEMO MODE — NOT TRAINED');
    expect(text).toContain(DISCLAIMER);
  });

  it('404 for an unknown screening; ?inline=1 serves the PDF inline', async () => {
    expect((await agent.get('/api/screenings/unknown/report.pdf')).status).toBe(404);
    const s = await ctx.prisma.screening.findFirstOrThrow();
    const res = await agent.get(`/api/screenings/${s.id}/report.pdf?inline=1`).buffer(true).parse(binaryParser);
    expect(res.status).toBe(200);
    expect(res.headers['content-disposition']).toMatch(/^inline; filename=/);
  });
});
