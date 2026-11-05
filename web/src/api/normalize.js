/**
 * Defensive converters from the API wire format to the normalised objects described in ./constants.js.
 * The API may send camelCase (its own serializer) or snake_case (passed through from the ML service), decisions as a
 * string or an object, and overlays as storage URLs or base64 PNGs. Pure functions, unit-tested in normalize.test.js.
 */
import { DECISION_CODES, DECISION_PRIORITY, DISCLAIMER, STUB_MODEL_VERSION, USER_ROLES } from './constants';

export function isRecord(v) {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

function num(v) {
  if (typeof v === 'number' && Number.isFinite(v)) return v;
  if (typeof v === 'string' && v.trim() !== '' && Number.isFinite(Number(v))) return Number(v);
  return null;
}

function str(v) {
  if (typeof v === 'string') return v;
  if (typeof v === 'number') return String(v);
  return null;
}

function bool(v) {
  return typeof v === 'boolean' ? v : null;
}

function strArray(v) {
  return Array.isArray(v) ? v.filter((x) => typeof x === 'string') : [];
}

/** First defined (non-null, non-undefined) value, or null. */
function first(...values) {
  for (const v of values) if (v !== null && v !== undefined) return v;
  return null;
}

function record(v) {
  return isRecord(v) ? v : {};
}

/** Unwrap `{ key: value }` envelopes: `{screening: {...}}` -> `{...}`. */
export function unwrap(raw, key) {
  if (isRecord(raw) && key in raw && raw[key] !== undefined) return raw[key];
  return raw;
}

/** Extract a list from `[...]`, `{key: [...]}`, `{items: [...]}`, `{data: [...]}` or `{results: [...]}`. */
export function unwrapList(raw, key) {
  if (Array.isArray(raw)) return raw;
  if (isRecord(raw)) {
    for (const k of [key, 'items', 'data', 'results']) {
      if (Array.isArray(raw[k])) return raw[k];
    }
  }
  return [];
}

export function normalizeDecisionCode(v) {
  if (typeof v !== 'string') return null;
  const code = v.trim().toUpperCase().replace(/[\s-]+/g, '_');
  return DECISION_CODES.includes(code) ? code : null;
}

/** Highest-priority decision (INTERFACES §7). Returns null for an empty list. */
export function summarizeDecisions(codes) {
  const present = new Set(codes.filter(Boolean));
  return DECISION_PRIORITY.find((code) => present.has(code)) ?? null;
}

export function normalizeProbs(v) {
  if (Array.isArray(v) && v.length >= 3) {
    const [a, b, c] = v.map(num);
    if (a === null || b === null || c === null) return null;
    return { normal: a, preplus: b, plus: c };
  }
  if (isRecord(v)) {
    const normal = num(v.normal);
    const preplus = num(first(v.preplus, v.pre_plus));
    const plus = num(v.plus);
    if (normal === null || preplus === null || plus === null) return null;
    return { normal, preplus, plus };
  }
  return null;
}

const BASE64_RE = /^[A-Za-z0-9+/=\s]+$/;

/** Turn an overlay value (URL, data URI or bare base64 PNG) into an `<img src>`; null when empty. */
export function toImageSrc(v) {
  if (typeof v !== 'string') return null;
  const s = v.trim();
  if (s === '' || s === 'base64') return null;
  if (/^(data:|https?:|blob:)/i.test(s) || s.startsWith('/')) return s;
  if (s.length > 64 && BASE64_RE.test(s)) return `data:image/png;base64,${s.replace(/\s+/g, '')}`;
  // Relative storage path (e.g. "api/images/1/overlays/vessels").
  return `/${s.replace(/^\.?\//, '')}`;
}

export function normalizeOverlays(raw, originalUrl) {
  const o = record(raw);
  return {
    original: toImageSrc(o.original) ?? originalUrl,
    vessels: toImageSrc(first(o.vessels, o.vesselsUrl, o.vessels_url, o.vessels_png)),
    ridge: toImageSrc(first(o.ridge, o.ridgeUrl, o.ridge_url, o.ridge_png)),
    heatmap: toImageSrc(first(o.heatmap, o.heatmapUrl, o.gradcam, o.gradcamUrl, o.gradcam_url, o.gradcam_png)),
  };
}

export function normalizeVesselFeatures(raw) {
  if (!isRecord(raw)) return null;
  return {
    tortuosityTop10: num(first(raw.tortuosity_top10, raw.tortuosityTop10)),
    tortuosityMedian: num(first(raw.tortuosity_median, raw.tortuosityMedian)),
    widthTop20Px: num(first(raw.width_top20_px, raw.widthTop20Px)),
    density: num(raw.density),
    branches: num(raw.branches),
    discFound: bool(first(raw.disc_found, raw.discFound)),
  };
}

function isStubVersion(v) {
  return typeof v === 'string' && v.trim().toUpperCase() === STUB_MODEL_VERSION;
}

const STAGE_KEYS = ['none', 'stage1', 'stage2', 'stage3'];

/** Start of the ML policy's ROP-signs decision reason (ropnet.safety.policy REASONS["rop"]). */
export const ROP_SIGNS_REASON = 'Signs of ROP';

/** Index (0-3) of the most probable key among `keys` of `probs`. */
function argmaxStage(probs, keys) {
  return STAGE_KEYS.indexOf(keys.reduce((a, b) => (probs[b] > probs[a] ? b : a)));
}

/**
 * ROP signs (ridge / demarcation line) and the stage estimate: secondary outputs of the severity model.
 * `flag` (true = ROP signs likely, false = not detected, null = unknown): the probability against the release threshold
 * `t_rop` when the service sent it; otherwise the service's own `rop_flag`; for older results without either, true when
 * the decision reasons contain the ROP-signs reason, else unknown.
 * `thresholdState`: 'stored' (a number), 'notApplied' (the key is there but null: a newer result whose service had no
 * ROP rule to apply, e.g. stub mode or the rule switched off) or 'notStored' (no such key: a result stored before the
 * field existed).
 * `likelyStage` (0-3, 0 = no ROP stage, 3 = stage 3 or worse) is the stage head's own most probable class and
 * `likelyStageProb` its probability. `estimatedStage` is that class when ROP signs are likely and it is a stage (1-3),
 * else null: likely ROP signs with "no stage" as the stage head's top class read as "stage unclear", never as a stage
 * the stage head did not pick.
 */
function normalizeRopSigns(sev, raw, reasons) {
  const prob = num(first(sev.rop_prob, sev.ropProb, raw.rop_prob, raw.ropProb));
  const threshold = num(first(sev.rop_threshold, sev.ropThreshold));
  let thresholdState = 'notStored';
  if (threshold !== null) thresholdState = 'stored';
  else if (sev.rop_threshold !== undefined || sev.ropThreshold !== undefined) thresholdState = 'notApplied';
  const sp = record(first(sev.stage_probs, sev.stageProbs));
  const stageProbs = STAGE_KEYS.every((k) => num(sp[k]) !== null) ? Object.fromEntries(STAGE_KEYS.map((k) => [k, num(sp[k])])) : null;
  const likelyStage = stageProbs ? argmaxStage(stageProbs, STAGE_KEYS) : null;
  const likelyStageProb = stageProbs ? stageProbs[STAGE_KEYS[likelyStage]] : null;
  let flag = prob !== null && threshold !== null ? prob >= threshold : bool(first(sev.rop_flag, sev.ropFlag));
  if (flag === null && reasons.some((r) => r.trim().toLowerCase().startsWith(ROP_SIGNS_REASON.toLowerCase()))) flag = true;
  const estimatedStage = flag === true && likelyStage !== null && likelyStage >= 1 ? likelyStage : null;
  return { prob, threshold, thresholdState, flag, stageProbs, likelyStage, likelyStageProb, estimatedStage };
}

/** Normalise one stored Result / ML response. `imageUrl` is the original photo for the overlay viewer. */
export function normalizeResult(raw, imageUrl, fallbackVersion) {
  if (!isRecord(raw)) return null;
  const sev = record(raw.severity);
  const decisionObj = isRecord(raw.decision) ? raw.decision : null;
  const code =
    normalizeDecisionCode(decisionObj ? decisionObj.code : raw.decision) ??
    // An unknown or missing decision is shown as "not sure" — the safe default for screening support.
    'NOT_SURE';
  const reasons = decisionObj?.reasons ? strArray(decisionObj.reasons) : strArray(raw.reasons);
  const probs = normalizeProbs(first(raw.probs, sev.probs));
  const confidenceRaw = num(first(sev.confidence, raw.confidence));
  const confidence = confidenceRaw ?? (probs ? Math.max(probs.normal, probs.preplus, probs.plus) : null);
  const modelVersion = str(first(raw.modelVersion, raw.model_version, fallbackVersion)) ?? 'unknown';
  const quality = record(raw.quality);
  const scores = record(quality.scores);
  const ood = record(raw.ood);
  const bleeding = record(raw.bleeding);
  const evidence = record(raw.evidence);
  const disc = isRecord(evidence.disc) ? evidence.disc : null;
  const bleedingAvailable = bool(bleeding.available) ?? num(bleeding.prob) !== null;

  return {
    id: str(raw.id),
    modelVersion,
    demo: isStubVersion(modelVersion) || raw.demoMode === true,
    vsi: num(first(raw.vsi, sev.vsi)),
    probs,
    label: str(first(sev.label, raw.label)),
    confidence,
    calibrated: bool(first(sev.calibrated, raw.calibrated)),
    ropSigns: normalizeRopSigns(sev, raw, reasons),
    decision: { code, reasons },
    quality: {
      ok: bool(quality.ok) ?? code !== 'RETAKE',
      reasons: strArray(quality.reasons),
      scores: { blur: num(scores.blur), brightness: num(scores.brightness), glare: num(scores.glare) },
    },
    ood: { flag: bool(ood.flag) ?? false, distance: num(ood.distance), threshold: num(ood.threshold) },
    bleeding: { available: bleedingAvailable, prob: bleedingAvailable ? num(bleeding.prob) : null },
    evidence: {
      vesselFeatures: normalizeVesselFeatures(first(evidence.vessel_features, evidence.vesselFeatures)),
      disc: disc
        ? {
            x: num(disc.x) ?? 0,
            y: num(disc.y) ?? 0,
            diameterPx: num(first(disc.diameter_px, disc.diameterPx)) ?? 0,
            found: bool(disc.found),
          }
        : null,
      overlays: normalizeOverlays(evidence.overlays, imageUrl),
    },
    stubComponents: strArray(first(raw.stub_components, raw.stubComponents)),
  };
}

export function normalizeEye(v) {
  const s = typeof v === 'string' ? v.trim().toUpperCase() : '';
  if (s === 'OD' || s === 'RIGHT') return 'OD';
  if (s === 'OS' || s === 'LEFT') return 'OS';
  return 'unknown';
}

export function imageUrlFor(id) {
  return `/api/images/${encodeURIComponent(id)}`;
}

export function normalizeImage(raw, index, fallbackVersion) {
  const im = record(raw);
  const id = str(first(im.id, im.imageId)) ?? `image-${index + 1}`;
  const url = toImageSrc(first(im.url, im.imageUrl)) ?? imageUrlFor(id);
  const rawResult = first(im.result, Array.isArray(im.results) ? im.results[im.results.length - 1] : null);
  return {
    id,
    eye: normalizeEye(im.eye),
    url,
    name: str(first(im.originalName, im.name)),
    result: normalizeResult(rawResult, url, fallbackVersion),
  };
}

export function normalizePatientRef(raw) {
  if (!isRecord(raw)) return null;
  const id = str(raw.id);
  if (id === null) return null;
  return {
    id,
    babyCode: str(first(raw.babyCode, raw.baby_code)) ?? id,
    gaWeeks: num(raw.gaWeeks),
    bwGrams: num(raw.bwGrams),
  };
}

function operatorName(v) {
  if (typeof v === 'string') return v;
  if (isRecord(v)) return str(first(v.name, v.email));
  return null;
}

/** Normalise a screening. Accepts the bare object or a `{screening, disclaimer, modelVersion}` envelope. */
export function normalizeScreening(input) {
  const envelope = record(input);
  const s = record(unwrap(input, 'screening'));
  const envModel = str(first(s.modelVersion, envelope.modelVersion));
  let images = (Array.isArray(s.images) ? s.images : []).map((im, i) => normalizeImage(im, i, envModel));
  // Some APIs return results next to images instead of nested; attach by imageId when possible.
  if (Array.isArray(s.results) && images.every((im) => im.result === null)) {
    images = images.map((im) => {
      const match = s.results.find((r) => isRecord(r) && str(r.imageId) === im.id);
      return match ? { ...im, result: normalizeResult(match, im.url, envModel) } : im;
    });
  }
  const modelVersion = envModel ?? images.map((im) => im.result?.modelVersion).find((v) => typeof v === 'string') ?? null;
  const summary =
    normalizeDecisionCode(first(s.summaryDecision, s.summary_decision)) ??
    summarizeDecisions(images.map((im) => im.result?.decision.code));
  const demoMode =
    s.demoMode === true ||
    envelope.demoMode === true ||
    isStubVersion(modelVersion) ||
    images.some((im) => im.result?.demo === true);
  const patient = normalizePatientRef(s.patient);
  return {
    id: str(s.id) ?? '',
    patientId: str(s.patientId) ?? patient?.id ?? '',
    patient,
    pmaWeeks: num(s.pmaWeeks),
    camera: str(s.camera),
    date: str(first(s.date, s.createdAt)),
    operator: operatorName(s.operator),
    images,
    summaryDecision: summary,
    modelVersion,
    demoMode,
    disclaimer: str(first(s.disclaimer, envelope.disclaimer)) ?? DISCLAIMER,
  };
}

export function normalizeScreeningList(raw) {
  return unwrapList(raw, 'screenings').map((s) => normalizeScreening(s));
}

/** History page: `{ screenings, total }` (total = all matches of the filters; falls back to the page length). */
export function normalizeScreeningPage(raw) {
  const screenings = normalizeScreeningList(raw);
  const total = num(record(raw).total);
  return { screenings, total: total ?? screenings.length };
}

/** Dashboard counts from GET /stats (null when a value is missing). */
export function normalizeStats(raw) {
  const r = record(raw);
  const by = record(r.byDecision);
  const byDecision = {};
  for (const code of DECISION_PRIORITY) byDecision[code] = num(by[code]) ?? 0;
  return {
    patients: num(r.patients),
    screenings: num(r.screenings),
    images: num(r.images),
    screeningsLast7Days: num(r.screeningsLast7Days),
    byDecision,
    lastScreeningAt: str(r.lastScreeningAt),
  };
}

export function normalizePatient(raw) {
  const p = record(raw);
  const ref = normalizePatientRef(p) ?? { id: '', babyCode: '', gaWeeks: null, bwGrams: null };
  return {
    ...ref,
    createdAt: str(p.createdAt),
    latestScreening: isRecord(p.latestScreening) ? normalizeScreening(p.latestScreening) : null,
    screeningCount: num(p.screeningCount),
    imageCount: num(p.imageCount),
  };
}

export function normalizePatientList(raw) {
  return unwrapList(raw, 'patients').map(normalizePatient);
}

/** Registry page: `{ patients, total }` (total = all matching babies; falls back to the page length). */
export function normalizePatientPage(raw) {
  const patients = normalizePatientList(raw);
  const total = num(record(raw).total);
  return { patients, total: total ?? patients.length };
}

/** Highest VSI among images whose result passed quality (null when none). */
export function screeningVsi(s) {
  const values = s.images
    .map((im) => im.result)
    .filter((r) => r && r.decision.code !== 'RETAKE' && r.vsi !== null)
    .map((r) => r.vsi);
  return values.length ? Math.max(...values) : null;
}

function dateValue(d) {
  const t = d ? Date.parse(d) : Number.NaN;
  return Number.isFinite(t) ? t : 0;
}

export function normalizePatientDetail(input) {
  const env = record(input);
  const p = record(unwrap(input, 'patient'));
  const base = normalizePatient(p);
  const rawScreenings = first(
    Array.isArray(env.screenings) ? env.screenings : null,
    Array.isArray(p.screenings) ? p.screenings : null,
  );
  const screenings = (rawScreenings ?? []).map((s) => {
    const n = normalizeScreening(s);
    return { ...n, patientId: n.patientId || base.id, patient: n.patient ?? base };
  });
  const rawTrend = first(Array.isArray(env.vsiTrend) ? env.vsiTrend : null, Array.isArray(p.vsiTrend) ? p.vsiTrend : null);
  let vsiTrend;
  if (rawTrend) {
    const demoIds = new Set(screenings.filter((s) => s.demoMode).map((s) => s.id));
    vsiTrend = rawTrend
      .filter(isRecord)
      .map((t) => ({
        date: str(t.date),
        pmaWeeks: num(t.pmaWeeks),
        vsi: num(t.vsi),
        screeningId: str(t.screeningId),
        demo: t.demoMode === true || isStubVersion(str(t.modelVersion)) || demoIds.has(str(t.screeningId) ?? ''),
      }))
      .filter((t) => t.vsi !== null);
  } else {
    vsiTrend = screenings
      .map((s) => ({ date: s.date, pmaWeeks: s.pmaWeeks, vsi: screeningVsi(s), screeningId: s.id, demo: s.demoMode }))
      .filter((t) => t.vsi !== null);
  }
  // By PMA only when every visit has one (as the chart's x-axis does); PMA is optional, and mixing PMA weeks with
  // dates in one key put all PMA visits first. Otherwise by visit date.
  const byPma = vsiTrend.every((t) => t.pmaWeeks !== null);
  vsiTrend.sort((a, b) =>
    byPma ? a.pmaWeeks - b.pmaWeeks || dateValue(a.date) - dateValue(b.date) : dateValue(a.date) - dateValue(b.date),
  );
  screenings.sort((a, b) => dateValue(b.date) - dateValue(a.date));
  return { ...base, screenings, vsiTrend };
}

export function normalizeUser(input) {
  const u = unwrap(input, 'user');
  if (!isRecord(u)) return null;
  const id = str(u.id);
  const email = str(u.email);
  if (!id && !email) return null;
  const role = typeof u.role === 'string' ? u.role.toUpperCase() : 'WORKER';
  return {
    id: id ?? email ?? '',
    email: email ?? '',
    name: str(u.name),
    role: USER_ROLES.includes(role) ? role : 'WORKER',
  };
}

/** Analysis-pipeline components reported by the ML service's GET /health (true = runs a released model). */
export const HEALTH_COMPONENTS = ['severity', 'vessel', 'disc', 'ridge', 'ood', 'bleeding'];

/** `components` from the health body: `{ severity: bool, ... }` with only the keys the service reported; null if none. */
function normalizeComponents(raw) {
  if (!isRecord(raw)) return null;
  const out = {};
  for (const key of HEALTH_COMPONENTS) {
    const v = bool(raw[key]);
    if (v !== null) out[key] = v;
  }
  return Object.keys(out).length ? out : null;
}

export function normalizeHealth(input, mock) {
  const h = record(input);
  const ml = record(h.ml);
  const modelVersion = str(first(h.modelVersion, h.model_version, ml.model_version, ml.modelVersion));
  const modeRaw = str(first(h.mode, ml.mode));
  const mode = modeRaw === 'real' || modeRaw === 'stub' ? modeRaw : isStubVersion(modelVersion) ? 'stub' : 'unknown';
  const thresholds = record(first(h.thresholds, ml.thresholds));
  const tunedOn = (v) => {
    const t = str(v);
    return t && t.trim() ? t.trim() : null;
  };
  const stubRaw = first(h.stubComponents, h.stub_components, ml.stubComponents, ml.stub_components);
  return {
    status: str(h.status) ?? 'unknown',
    mode,
    modelVersion,
    demoMode: h.demoMode === true || mode === 'stub' || isStubVersion(modelVersion) || mock,
    mock,
    /** Self-service sign-up offered (the API's ALLOW_SIGNUP); assumed on when an older API does not say. */
    signupEnabled: h.signupEnabled !== false,
    /** "Continue as guest" offered (the API's ALLOW_GUEST); off when an older API does not say (no endpoint). */
    guestEnabled: h.guestEnabled === true,
    /** Whether the API could reach the ML service (null when not reported). */
    mlReachable: bool(ml.reachable),
    /** Pipeline components as reported (null when the health body has none; then nothing is shown). */
    components: normalizeComponents(first(h.components, ml.components)),
    /** Components running placeholder (stub) code, as reported; null when not reported. */
    stubComponents: Array.isArray(stubRaw) ? strArray(stubRaw) : null,
    calibrated: bool(first(h.calibrated, ml.calibrated)),
    /** Free-text "tuned on" notes of the quality and decision thresholds (null when empty or not reported). */
    thresholds: {
      qualityTunedOn: tunedOn(first(thresholds.quality_tuned_on, thresholds.qualityTunedOn)),
      policyTunedOn: tunedOn(first(thresholds.policy_tuned_on, thresholds.policyTunedOn)),
    },
  };
}

/** Model card: untrained when `trained === false`, the version is STUB, or the card is empty. */
export function normalizeModelCard(input) {
  const raw = record(input);
  const modelVersion = str(first(raw.model_version, raw.modelVersion));
  const meaningfulKeys = Object.keys(raw).filter((k) => !['trained', 'message', 'disclaimer'].includes(k));
  const trained = raw.trained !== false && !isStubVersion(modelVersion) && meaningfulKeys.length > 0;
  return { trained, message: str(raw.message), modelVersion, raw };
}
