/**
 * Client for the FastAPI ML service (docs/INTERFACES.md section 6, response contract CLAUDE.md B8).
 * Uses Node's built-in fetch/FormData; every call has a timeout. Errors are typed so routes can map
 * them to 502 responses without leaking internals.
 *
 * Any object with the same three methods (`analyze`, `health`, `modelCard`) can stand in for the client.
 */
import { DECISION_CODES } from '../constants.js';

export class MlError extends Error {
  /** code: ML_UNAVAILABLE | ML_TIMEOUT | ML_ERROR | ML_BAD_RESPONSE */
  constructor(code, message, upstreamStatus) {
    super(message);
    this.name = 'MlError';
    this.code = code;
    this.upstreamStatus = upstreamStatus;
  }
}

const isObject = (v) => typeof v === 'object' && v !== null && !Array.isArray(v);
const isNum = (v) => typeof v === 'number' && Number.isFinite(v);

function typeName(v) {
  if (v === null) return 'null';
  if (Array.isArray(v)) return 'array';
  if (typeof v === 'number' && Number.isNaN(v)) return 'NaN';
  return typeof v;
}
const expected = (type, v) => `Invalid input: expected ${type}, received ${typeName(v)}`;

/**
 * Value checks by kind. Each returns null when the value is fine, or [subPath, message] for the first problem
 * (subPath is '' for the value itself, or e.g. '.0' / '.blur' for an element).
 */
const KINDS = {
  object: (v) => (isObject(v) ? null : ['', expected('object', v)]),
  boolean: (v) => (typeof v === 'boolean' ? null : ['', expected('boolean', v)]),
  string: (v) => (typeof v === 'string' ? null : ['', expected('string', v)]),
  nonEmptyString: (v) =>
    typeof v !== 'string' ? ['', expected('string', v)] : v.length ? null : ['', 'Too small: expected string to have >=1 characters'],
  optionalString: (v) => (v === undefined || v === null || typeof v === 'string' ? null : ['', expected('string', v)]),
  numberOrNull: (v) => (v === null || isNum(v) ? null : ['', expected('number', v)]),
  strings: (v) => {
    if (!Array.isArray(v)) return ['', expected('array', v)];
    const i = v.findIndex((x) => typeof x !== 'string');
    return i < 0 ? null : [`.${i}`, expected('string', v[i])];
  },
  numbersRecord: (v) => {
    if (!isObject(v)) return ['', expected('record', v)];
    const bad = Object.keys(v).find((k) => !(v[k] === null || isNum(v[k])));
    return bad === undefined ? null : [`.${bad}`, expected('number', v[bad])];
  },
  featuresRecord: (v) => {
    if (!isObject(v)) return ['', expected('record', v)];
    const bad = Object.keys(v).find((k) => !(v[k] === null || isNum(v[k]) || typeof v[k] === 'boolean'));
    return bad === undefined ? null : [`.${bad}`, 'Invalid input'];
  },
  decisionCode: (v) =>
    DECISION_CODES.includes(v) ? null : ['', `Invalid option: expected one of ${DECISION_CODES.map((c) => `"${c}"`).join('|')}`],
};

/**
 * The B8 response shape as [path, kind], parents before children. Unknown extra keys are allowed and kept
 * (e.g. severity.stage_probs, severity.rop_prob / rop_threshold / rop_flag, timing_ms).
 */
const B8_SHAPE = [
  ['model_version', 'nonEmptyString'],
  ['quality', 'object'],
  ['quality.ok', 'boolean'],
  ['quality.reasons', 'strings'],
  ['quality.scores', 'numbersRecord'],
  ['ood', 'object'],
  ['ood.flag', 'boolean'],
  ['ood.distance', 'numberOrNull'],
  ['ood.threshold', 'numberOrNull'],
  ['severity', 'object'],
  ['severity.vsi', 'numberOrNull'],
  ['severity.probs', 'object'],
  ['severity.probs.normal', 'numberOrNull'],
  ['severity.probs.preplus', 'numberOrNull'],
  ['severity.probs.plus', 'numberOrNull'],
  ['severity.label', 'string'],
  ['severity.confidence', 'numberOrNull'],
  ['severity.calibrated', 'boolean'],
  ['bleeding', 'object'],
  ['bleeding.prob', 'numberOrNull'],
  ['bleeding.available', 'boolean'],
  ['decision', 'object'],
  ['decision.code', 'decisionCode'],
  ['decision.reasons', 'strings'],
  ['evidence', 'object'],
  ['evidence.vessel_features', 'featuresRecord'],
  ['evidence.overlays', 'object'],
  ['evidence.overlays.vessels_png', 'optionalString'],
  ['evidence.overlays.ridge_png', 'optionalString'],
  ['evidence.overlays.gradcam_png', 'optionalString'],
  ['evidence.disc', 'object'],
  ['evidence.disc.x', 'numberOrNull'],
  ['evidence.disc.y', 'numberOrNull'],
  ['evidence.disc.diameter_px', 'numberOrNull'],
  ['disclaimer', 'string'],
];

/** First way in which `body` breaks the B8 contract ("path: message"), or null when it follows it. */
export function analyzeResponseProblem(body) {
  if (!isObject(body)) return `: ${expected('object', body)}`;
  for (const [p, kind] of B8_SHAPE) {
    const value = p.split('.').reduce((obj, k) => (isObject(obj) ? obj[k] : undefined), body);
    const problem = KINDS[kind](value);
    if (problem) return `${p}${problem[0]}: ${problem[1]}`;
  }
  return null;
}

function isAbort(err) {
  return err?.name === 'TimeoutError' || err?.name === 'AbortError';
}

export class HttpMlClient {
  constructor(baseUrl, timeoutMs, fetchImpl = fetch) {
    this.baseUrl = baseUrl;
    this.timeoutMs = timeoutMs;
    this.fetchImpl = fetchImpl;
  }

  /**
   * POST /v1/analyze with the image and optional clinical fields (ga_weeks, bw_grams, pma_weeks, camera).
   * Resolves with the B8 response; rejects with MlError.
   */
  async analyze(input, fields) {
    const form = new FormData();
    form.append('image', new Blob([input.buffer], { type: input.mime }), input.filename);
    for (const [k, v] of Object.entries(fields)) {
      if (v !== undefined && v !== null && v !== '') form.append(k, String(v));
    }
    let res;
    try {
      res = await this.fetchImpl(`${this.baseUrl}/v1/analyze`, {
        method: 'POST',
        body: form,
        signal: AbortSignal.timeout(this.timeoutMs),
      });
    } catch (err) {
      if (isAbort(err)) throw new MlError('ML_TIMEOUT', `The analysis service did not answer within ${this.timeoutMs} ms.`);
      throw new MlError('ML_UNAVAILABLE', 'The analysis service is not reachable.');
    }
    let body;
    try {
      body = await res.json();
    } catch {
      body = undefined;
    }
    if (!res.ok) {
      const detail = body ?? {};
      const msg =
        typeof detail.detail === 'string'
          ? detail.detail
          : typeof detail.error?.message === 'string'
            ? detail.error.message
            : `HTTP ${res.status}`;
      throw new MlError('ML_ERROR', `The analysis service could not analyse the image (${msg}).`, res.status);
    }
    const problem = analyzeResponseProblem(body);
    if (problem) throw new MlError('ML_BAD_RESPONSE', `The analysis service returned an unexpected response (${problem}).`);
    return body;
  }

  /** GET /health -> { reachable, status?, mode?, model_version?, components?, error? } (never throws). */
  async health() {
    try {
      const res = await this.fetchImpl(`${this.baseUrl}/health`, { signal: AbortSignal.timeout(3000) });
      if (!res.ok) return { reachable: false, error: `HTTP ${res.status}` };
      const body = await res.json();
      const out = { reachable: true };
      if (typeof body.status === 'string') out.status = body.status;
      if (typeof body.mode === 'string') out.mode = body.mode;
      if (typeof body.model_version === 'string') out.model_version = body.model_version;
      if (body.components && typeof body.components === 'object') out.components = body.components;
      return out;
    } catch (err) {
      return { reachable: false, error: isAbort(err) ? 'timeout' : 'unreachable' };
    }
  }

  /** GET /model-card -> the card object, or null when unavailable (never throws). */
  async modelCard() {
    try {
      const res = await this.fetchImpl(`${this.baseUrl}/model-card`, { signal: AbortSignal.timeout(5000) });
      if (!res.ok) return null;
      const body = await res.json();
      return body && typeof body === 'object' ? body : null;
    } catch {
      return null;
    }
  }
}
