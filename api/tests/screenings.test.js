/**
 * Screenings: upload validation, ML calls, storage of originals + overlay files, summary decision,
 * ML failures (502, nothing stored), retake, recent list, image streaming, PDF report, audit log.
 */
import { createRequire } from 'node:module';
import path from 'node:path';
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from 'vitest';
import { DISCLAIMER } from '../src/constants.js';
import {
  auditEntries,
  binaryParser,
  count,
  createPatient,
  createTestContext,
  createUser,
  listFiles,
  loginAgent,
  resetDb,
} from './helpers/context.js';
import { FIXTURE_MODEL_VERSION, FIXTURE_VSI, makeFakeJpeg, makePng, OVERLAY_PNG } from './helpers/fixtures.js';

// pdf-parse's index.js runs a self-test when it has no parent module; load the library file directly.
const require = createRequire(import.meta.url);
const pdfParse = require('pdf-parse/lib/pdf-parse.js');

let ctx;
let worker;
let agent;
let patientId;

const png = (name, seed = 1) => ({ buf: makePng(24, 24, seed), name });

function upload(a, files, fields = {}) {
  let req = a.post('/api/screenings').field('patientId', fields.patientId ?? patientId);
  for (const [k, v] of Object.entries(fields)) if (k !== 'patientId') req = req.field(k, v);
  for (const f of files) req = req.attach('images', f.buf, { filename: f.name, contentType: f.type ?? 'image/png' });
  return req;
}

function counts() {
  return {
    screenings: count(ctx.db, 'Screening'),
    images: count(ctx.db, 'Image'),
    results: count(ctx.db, 'Result'),
    files: listFiles(ctx.config.storageDir).length,
  };
}

const resultRow = (imageId) => ctx.db.prepare('SELECT * FROM "Result" WHERE imageId = ?').get(imageId);
const imageRow = (id) => ctx.db.prepare('SELECT * FROM "Image" WHERE id = ?').get(id);
const screeningRow = (id) => ctx.db.prepare('SELECT * FROM "Screening" WHERE id = ?').get(id);

beforeAll(async () => {
  ctx = await createTestContext();
  resetDb(ctx.db);
  worker = await createUser(ctx.db, 'WORKER');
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
    expect(Object.keys(s.operator).sort()).toEqual(['email', 'id', 'name', 'role']);
    expect(s.patient).toEqual({ id: patientId, babyCode: 'SCR-01', gaWeeks: 30, bwGrams: 1300 });
    expect(s.reportUrl).toBe(`/api/screenings/${s.id}/report.pdf`);
    expect(s.images).toHaveLength(1);
    const img = s.images[0];
    expect(img).toMatchObject({ eye: 'OD', slot: 0, mime: 'image/png', originalName: 'ok-single.png', url: `/api/images/${img.id}` });
    expect(img.result.vsi).toBe(FIXTURE_VSI.NO_REFERRAL);
    expect(img.result.decision).toEqual({ code: 'NO_REFERRAL', reasons: [] });
    expect(img.result.probs).toEqual({ normal: 0.8, preplus: 0.1, plus: 0.1 });
    expect(img.result.severity).toMatchObject({ vsi: FIXTURE_VSI.NO_REFERRAL, label: 'normal', calibrated: true });
    // ROP-signs reading for the app, stored and returned as the ML service sent it
    expect(img.result.severity).toMatchObject({ rop_prob: 0.04, rop_threshold: 0.12, rop_flag: false });
    expect(img.result.severity.stage_probs).toEqual({ none: 0.2, stage1: 0.25, stage2: 0.45, stage3: 0.1 });
    expect(img.result.quality).toEqual({ ok: true, reasons: [], scores: { blur: 120.5, brightness: 98.2, glare: 0.01 } });
    expect(img.result.ood).toEqual({ flag: false, distance: 8.2, threshold: 20.4 });
    expect(img.result.bleeding).toMatchObject({ prob: null, available: false });
    expect(img.result.evidence.vessel_features.tortuosity_top10).toBe(1.234);
    expect(img.result.evidence.disc).toEqual({ x: 210.5, y: 220.1, diameter_px: 54.2, found: true });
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
    const row = resultRow(img.id);
    expect(row.modelVersion).toBe(FIXTURE_MODEL_VERSION);
    expect(row.decision).toBe('NO_REFERRAL');
    expect(row.evidence).not.toContain(OVERLAY_PNG.toString('base64'));
    expect(row.rawResponse).not.toContain(OVERLAY_PNG.toString('base64'));
    expect(JSON.parse(row.evidence).overlays.vessels).toMatch(/overlay-vessels\.png$/);
    expect(JSON.parse(row.rawResponse).evidence.overlays.vessels_png).toMatch(/^storage:screenings\/.+overlay-vessels\.png$/);
    const image = imageRow(img.id);
    expect(image.sizeBytes).toBe(makePng(24, 24, 1).length);
    expect(image.md5).toMatch(/^[0-9a-f]{32}$/);

    const [audit] = auditEntries(ctx.db, 'screening.create', 'entityId = ?', s.id);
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
    expect(imgs.map((i) => i.eye)).toEqual(['OD', 'OS', 'OD', 'UNKNOWN']);
    expect(imgs.map((i) => i.slot)).toEqual([0, 1, 2, 3]);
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
    expect(screeningRow(res.body.screening.id).summaryDecision).toBe(expected);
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
    let before;
    beforeEach(() => {
      before = counts();
    });
    afterEach(() => {
      expect(counts()).toEqual(before);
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

    it('rejects a visit date in the future and an invalid camera code', async () => {
      const future = await upload(agent, [png('ok.png')], { date: '2999-01-01' });
      expect(future.status).toBe(400);
      expect(future.body.error.details).toEqual([{ path: 'date', message: 'date cannot be in the future' }]);
      const camera = await upload(agent, [png('ok.png')], { camera: 'retcam<3>' });
      expect(camera.status).toBe(400);
      expect(camera.body.error.details[0].path).toBe('camera');
    });
  });

  describe('ML failures -> 502 and no partial data', () => {
    let before;
    beforeEach(() => {
      before = counts();
    });
    afterEach(() => {
      expect(counts()).toEqual(before);
    });

    it('ML returns HTTP 500', async () => {
      ctx.fakeMl.state.mode = 'error500';
      const res = await upload(agent, [png('ok.png')]);
      expect(res.status).toBe(502);
      expect(res.body.error.code).toBe('ML_ERROR');
      expect(res.body.error.details).toEqual({ upstreamStatus: 500 });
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
      const down = await createTestContext({ mlUrl: 'http://127.0.0.1:1' }, { db: ctx.db });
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
  let screeningId;
  let imageId;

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
    expect(res.body.screening.date).toBe('2026-02-01T12:00:00.000Z');
    expect((await agent.get('/api/screenings/unknown-id')).status).toBe(404);
  });

  it('GET /api/screenings?limit= lists recent screenings, newest first', async () => {
    const res = await agent.get('/api/screenings?limit=3');
    expect(res.status).toBe(200);
    expect(res.body.disclaimer).toBe(DISCLAIMER);
    expect(res.body.screenings).toHaveLength(3);
    const dates = res.body.screenings.map((s) => Date.parse(s.date));
    expect([...dates].sort((a, b) => b - a)).toEqual(dates);
    expect((await agent.get('/api/screenings?limit=0')).status).toBe(400);
    const byPatient = await agent.get(`/api/screenings?patientId=${patientId}&limit=100`);
    expect(byPatient.body.screenings.length).toBeGreaterThan(0);
    expect(byPatient.body.screenings.every((s) => s.patientId === patientId)).toBe(true);
    expect((await agent.get('/api/screenings?patientId=nobody')).body.screenings).toEqual([]);
  });

  it('GET /api/images/:id streams the stored original', async () => {
    const res = await agent.get(`/api/images/${imageId}`).buffer(true).parse(binaryParser);
    expect(res.status).toBe(200);
    expect(res.headers['content-type']).toBe('image/png');
    expect(res.headers['cache-control']).toMatch(/^private/);
    expect(res.body.equals(makePng(24, 24, 9))).toBe(true);
    expect((await agent.get('/api/images/unknown')).status).toBe(404);
  });

  it('GET /api/images/:id/overlays/:kind streams stored overlays', async () => {
    const res = await agent.get(`/api/images/${imageId}/overlays/vessels`).buffer(true).parse(binaryParser);
    expect(res.status).toBe(200);
    expect(res.headers['content-type']).toBe('image/png');
    expect(res.body.equals(OVERLAY_PNG)).toBe(true);
    expect((await agent.get(`/api/images/${imageId}/overlays/ridge`)).status).toBe(404); // none stored
    expect((await agent.get(`/api/images/${imageId}/overlays/bogus`)).status).toBe(404);
  });

  it('a stored file that went missing is a 404 FILE_NOT_FOUND', async () => {
    const key = imageRow(imageId).path;
    const backup = await ctx.storage.get(key);
    await ctx.storage.delete(key);
    try {
      const res = await agent.get(`/api/images/${imageId}`);
      expect(res.status).toBe(404);
      expect(res.body.error.code).toBe('FILE_NOT_FOUND');
    } finally {
      await ctx.storage.put(key, backup);
    }
  });
});

describe('POST /api/screenings/:id/images/:imageId/retake', () => {
  let screeningId;
  let retakeImageId;
  let okImageId;

  beforeAll(async () => {
    const res = await upload(agent, [png('retake-1.png', 11), png('ok-2.png', 12)], { eyes: '["OD","OS"]' });
    expect(res.body.screening.summaryDecision).toBe('RETAKE');
    screeningId = res.body.screening.id;
    retakeImageId = res.body.screening.images[0].id;
    okImageId = res.body.screening.images[1].id;
  });

  it('ML failure during a retake changes nothing', async () => {
    ctx.fakeMl.state.mode = 'error500';
    const before = counts();
    const res = await agent
      .post(`/api/screenings/${screeningId}/images/${retakeImageId}/retake`)
      .attach('image', makePng(24, 24, 13), { filename: 'urgent-retake.png', contentType: 'image/png' });
    expect(res.status).toBe(502);
    expect(counts()).toEqual(before);
    expect(screeningRow(screeningId).summaryDecision).toBe('RETAKE');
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
    expect(ctx.fakeMl.state.calls[0].fields).toMatchObject({ ga_weeks: '30', bw_grams: '1300' });

    // The replaced photo is kept for the audit trail (replacedAt set) and still streamable.
    expect(imageRow(retakeImageId).replacedAt).not.toBeNull();
    expect((await agent.get(`/api/images/${retakeImageId}`)).status).toBe(200);

    const [audit] = auditEntries(ctx.db, 'screening.retake', 'entityId = ?', res.body.newImageId);
    expect(audit?.meta).toMatchObject({ screeningId, replacedImageId: retakeImageId, summaryDecision: 'REFER_URGENT' });
  });

  it('an explicit eye overrides the replaced photo\'s eye', async () => {
    const res = await agent
      .post(`/api/screenings/${screeningId}/images/${okImageId}/retake`)
      .field('eye', 'left')
      .attach('image', makePng(24, 24, 16), { filename: 'ok-again.png', contentType: 'image/png' });
    expect(res.status).toBe(200);
    expect(res.body.screening.images[1]).toMatchObject({ id: res.body.newImageId, slot: 1, eye: 'OS' });
    const bad = await agent
      .post(`/api/screenings/${screeningId}/images/${res.body.newImageId}/retake`)
      .field('eye', 'middle')
      .attach('image', makePng(24, 24, 17), { filename: 'ok.png', contentType: 'image/png' });
    expect(bad.status).toBe(400);
  });

  it('refuses to retake an already replaced photo (409) or an unknown one (404)', async () => {
    const again = await agent
      .post(`/api/screenings/${screeningId}/images/${retakeImageId}/retake`)
      .attach('image', makePng(24, 24, 15), { filename: 'ok.png', contentType: 'image/png' });
    expect(again.status).toBe(409);
    expect(again.body.error.code).toBe('IMAGE_REPLACED');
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
    expect(res.headers['x-model-version']).toBe(FIXTURE_MODEL_VERSION);
    const pdf = res.body;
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
    expect(text).toContain('Plus disease — Vascular Severity Index');
    expect(text).toContain('Plus status: normal');
    // the urgent fixture photo: the stage head's own top class (stage 2, 45%) with its probability
    expect(text).toContain('Signs of ROP: likely (62%) Stage 2 — rough estimate (stage head 45%)');
    // no referral, ROP head below its threshold; the stage head's top class is a stage, so no "No ROP stage" against it
    expect(text).toContain('Signs of ROP: not detected (4%)');
    // "not sure" with the ROP head below its threshold: neutral, the specialist still checks the stage
    expect(text).toContain('The specialist still checks the stage');
    expect(text).not.toMatch(/No ROP stage|not likely|unlikely/i);
    expect(text).toContain('Signs of ROP: not read The photo must be retaken first');
    expect(text).not.toContain('DEMO MODE');

    const [audit] = auditEntries(ctx.db, 'report.download', 'entityId = ?', id);
    expect(audit?.userId).toBe(worker.id);
  });

  it('shows ROP signs and the rough stage for a photo without plus disease, and handles older results', async () => {
    const created = await upload(agent, [png('ropsigns-pdf.png', 41), png('legacy-pdf.png', 42)], { eyes: '["OD","OS"]' });
    expect(created.status).toBe(201);
    const [rop, legacy] = created.body.screening.images;
    expect(rop.result.decision.code).toBe('REFER_REVIEW');
    expect(rop.result.probs).toEqual({ normal: 0.86, preplus: 0.12, plus: 0.02 });
    expect(rop.result.severity).toMatchObject({ rop_prob: 0.62, rop_threshold: 0.12, rop_flag: true });
    expect(legacy.result.severity.rop_prob).toBe(0.04);
    expect(legacy.result.severity).not.toHaveProperty('rop_threshold');
    expect(legacy.result.severity).not.toHaveProperty('rop_flag');

    const res = await agent.get(`/api/screenings/${created.body.screening.id}/report.pdf`).buffer(true).parse(binaryParser);
    expect(res.status).toBe(200);
    const text = (await pdfParse(res.body)).text.replace(/\s+/g, ' ');
    // next to the wide "Refer for specialist review" badge the stage line keeps the stage, "rough estimate" and the
    // stage head's probability, and drops only the words "stage head"
    expect(text).toContain('Signs of ROP: likely (62%) Stage 2 — rough estimate (45%)');
    expect(text).toContain('Signs of ROP: unknown (4%) Older result: no threshold stored');
    expect(text).toContain(DISCLAIMER);
  });

  it('says when no review threshold applies to a newer result', async () => {
    const created = await upload(agent, [png('ruleoff-pdf.png', 43)]);
    expect(created.status).toBe(201);
    const [img] = created.body.screening.images;
    expect(img.result.severity).toMatchObject({ rop_prob: 0.04, rop_threshold: null, rop_flag: null });
    const res = await agent.get(`/api/screenings/${created.body.screening.id}/report.pdf`).buffer(true).parse(binaryParser);
    const text = (await pdfParse(res.body)).text.replace(/\s+/g, ' ');
    expect(text).toContain('Signs of ROP: unknown (4%) No review threshold applies');
    expect(text).not.toContain('Older result');
  });

  it('marks STUB reports as DEMO MODE — NOT TRAINED', async () => {
    ctx.fakeMl.state.modelVersion = 'STUB';
    const created = await upload(agent, [png('ok-stub-pdf.png', 31)]);
    const res = await agent.get(`/api/screenings/${created.body.screening.id}/report.pdf`).buffer(true).parse(binaryParser);
    expect(res.status).toBe(200);
    expect(res.headers['x-demo-mode']).toBe('true');
    const text = (await pdfParse(res.body)).text.replace(/\s+/g, ' ');
    expect(text).toContain('DEMO MODE — NOT TRAINED');
    // the stub's placeholder ROP number is not a reading
    expect(text).toContain('Signs of ROP: unknown Demo mode: no ROP reading');
    expect(text).not.toContain('(4%)');
    expect(text).toContain(DISCLAIMER);
  });

  it('404 for an unknown screening; ?inline=1 serves the PDF inline', async () => {
    expect((await agent.get('/api/screenings/unknown/report.pdf')).status).toBe(404);
    const s = ctx.db.prepare('SELECT id FROM "Screening" LIMIT 1').get();
    const res = await agent.get(`/api/screenings/${s.id}/report.pdf?inline=1`).buffer(true).parse(binaryParser);
    expect(res.status).toBe(200);
    expect(res.headers['content-disposition']).toMatch(/^inline; filename=/);
  });
});
