/** ML client (with a stand-in fetch), the B8 response check and the mapping of ML errors to HTTP errors. */
import { describe, expect, it } from 'vitest';
import { toHttpError } from '../src/errors.js';
import { analyzeResponseProblem, HttpMlClient, MlError } from '../src/services/ml.js';
import { fixtureResponse } from './helpers/fixtures.js';

const jsonResponse = (status, body) =>
  new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });

/** A fetch stand-in that records calls and answers with `respond(url, init)`. */
function fakeFetch(respond) {
  const calls = [];
  const impl = async (url, init) => {
    calls.push({ url, init });
    return respond(url, init);
  };
  return { impl, calls };
}

const image = { buffer: Buffer.from([0x89, 0x50, 0x4e, 0x47]), filename: 'a.png', mime: 'image/png' };

describe('analyzeResponseProblem (CLAUDE.md B8 contract)', () => {
  it('accepts the fixture response, extra keys included', () => {
    expect(analyzeResponseProblem(fixtureResponse('REFER_REVIEW'))).toBeNull();
    expect(analyzeResponseProblem({ ...fixtureResponse('NO_REFERRAL'), something_new: { x: 1 } })).toBeNull();
  });

  it('accepts null numbers and missing overlays', () => {
    const r = fixtureResponse('RETAKE');
    r.severity.vsi = null;
    r.ood.distance = null;
    delete r.evidence.overlays.ridge_png;
    r.evidence.overlays.gradcam_png = null;
    expect(analyzeResponseProblem(r)).toBeNull();
  });

  // Same wording as the messages the API produced before (path, then what was expected and received).
  it.each([
    ['model_version', (r) => (r.model_version = ''), 'model_version: Too small: expected string to have >=1 characters'],
    ['quality.ok', (r) => (r.quality.ok = 'yes'), 'quality.ok: Invalid input: expected boolean, received string'],
    ['quality.scores', (r) => (r.quality.scores = { blur: 'high' }), 'quality.scores.blur: Invalid input: expected number, received string'],
    ['quality.reasons', (r) => (r.quality.reasons = ['ok', 3]), 'quality.reasons.1: Invalid input: expected string, received number'],
    ['severity.probs.plus', (r) => delete r.severity.probs.plus, 'severity.probs.plus: Invalid input: expected number, received undefined'],
    ['decision.code', (r) => (r.decision.code = 'MAYBE'), 'decision.code: Invalid option: expected one of "REFER_URGENT"|"REFER_REVIEW"|"NOT_SURE"|"RETAKE"|"NO_REFERRAL"'],
    ['decision.reasons', (r) => (r.decision.reasons = 'none'), 'decision.reasons: Invalid input: expected array, received string'],
    ['evidence.vessel_features', (r) => (r.evidence.vessel_features = []), 'evidence.vessel_features: Invalid input: expected record, received array'],
    ['evidence.disc.x', (r) => (r.evidence.disc.x = '1'), 'evidence.disc.x: Invalid input: expected number, received string'],
    ['disclaimer', (r) => delete r.disclaimer, 'disclaimer: Invalid input: expected string, received undefined'],
  ])('reports a broken %s', (_field, breakIt, message) => {
    const r = fixtureResponse('NO_REFERRAL');
    breakIt(r);
    expect(analyzeResponseProblem(r)).toBe(message);
  });

  it('reports a body that is not an object, or a missing section', () => {
    expect(analyzeResponseProblem(null)).toBe(': Invalid input: expected object, received null');
    expect(analyzeResponseProblem({ model_version: 'v', unexpected: true })).toBe(
      'quality: Invalid input: expected object, received undefined',
    );
  });
});

describe('HttpMlClient', () => {
  it('posts the image and the non-empty clinical fields to /v1/analyze', async () => {
    const { impl, calls } = fakeFetch(() => jsonResponse(200, fixtureResponse('NO_REFERRAL')));
    const client = new HttpMlClient('http://ml.test', 1000, impl);
    const res = await client.analyze(image, { ga_weeks: 30, bw_grams: null, pma_weeks: 35.5, camera: '' });
    expect(res.decision.code).toBe('NO_REFERRAL');
    expect(calls[0].url).toBe('http://ml.test/v1/analyze');
    const form = calls[0].init.body;
    expect([...form.keys()].sort()).toEqual(['ga_weeks', 'image', 'pma_weeks']);
    expect(form.get('pma_weeks')).toBe('35.5');
    expect(form.get('image').name).toBe('a.png');
  });

  it('maps upstream errors: HTTP status with detail, timeout, unreachable, broken contract', async () => {
    const refused = new HttpMlClient('http://ml.test', 1000, async () => jsonResponse(422, { detail: 'cannot decode image' }));
    await expect(refused.analyze(image, {})).rejects.toMatchObject({
      code: 'ML_ERROR',
      upstreamStatus: 422,
      message: expect.stringContaining('cannot decode image'),
    });
    const timeout = new HttpMlClient('http://ml.test', 1000, async () => {
      throw Object.assign(new Error('t'), { name: 'TimeoutError' });
    });
    await expect(timeout.analyze(image, {})).rejects.toMatchObject({ code: 'ML_TIMEOUT' });
    const down = new HttpMlClient('http://ml.test', 1000, async () => {
      throw new TypeError('fetch failed');
    });
    await expect(down.analyze(image, {})).rejects.toMatchObject({ code: 'ML_UNAVAILABLE' });
    const garbage = new HttpMlClient('http://ml.test', 1000, async () => jsonResponse(200, { model_version: 'v' }));
    await expect(garbage.analyze(image, {})).rejects.toMatchObject({ code: 'ML_BAD_RESPONSE' });
    const notJson = new HttpMlClient('http://ml.test', 1000, async () => new Response('oops', { status: 500 }));
    await expect(notJson.analyze(image, {})).rejects.toMatchObject({ code: 'ML_ERROR', message: expect.stringContaining('HTTP 500') });
  });

  it('health() never throws and keeps only the known fields', async () => {
    const ok = new HttpMlClient('http://ml.test', 1000, async () =>
      jsonResponse(200, { status: 'ok', mode: 'stub', model_version: 'STUB', components: { severity: false }, providers: ['cpu'] }),
    );
    expect(await ok.health()).toEqual({
      reachable: true,
      status: 'ok',
      mode: 'stub',
      model_version: 'STUB',
      components: { severity: false },
    });
    const bad = new HttpMlClient('http://ml.test', 1000, async () => jsonResponse(503, {}));
    expect(await bad.health()).toEqual({ reachable: false, error: 'HTTP 503' });
    const down = new HttpMlClient('http://ml.test', 1000, async () => {
      throw new TypeError('fetch failed');
    });
    expect(await down.health()).toEqual({ reachable: false, error: 'unreachable' });
  });

  it('modelCard() returns the object or null', async () => {
    const card = new HttpMlClient('http://ml.test', 1000, async () => jsonResponse(200, { trained: true }));
    expect(await card.modelCard()).toEqual({ trained: true });
    const missing = new HttpMlClient('http://ml.test', 1000, async () => jsonResponse(404, { detail: 'no' }));
    expect(await missing.modelCard()).toBeNull();
  });
});

describe('ML errors -> HTTP errors', () => {
  it('a photo the ML service refuses is 422 IMAGE_REJECTED; everything else is 502 with the ML code', () => {
    expect(toHttpError(new MlError('ML_ERROR', 'x', 415))).toMatchObject({ status: 422, code: 'IMAGE_REJECTED', details: { upstreamStatus: 415 } });
    expect(toHttpError(new MlError('ML_ERROR', 'x', 500))).toMatchObject({ status: 502, code: 'ML_ERROR', details: { upstreamStatus: 500 } });
    expect(toHttpError(new MlError('ML_TIMEOUT', 'slow'))).toMatchObject({ status: 502, code: 'ML_TIMEOUT', details: undefined });
    expect(toHttpError(new MlError('ML_UNAVAILABLE', 'down'))).toMatchObject({ status: 502, code: 'ML_UNAVAILABLE' });
    expect(toHttpError(new Error('anything else'))).toMatchObject({ status: 500, code: 'INTERNAL' });
  });
});
