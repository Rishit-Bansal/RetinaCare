/**
 * Defensive converters from the API wire format (Raw* in ./types) to the normalised UI types.
 * Pure functions, unit-tested in normalize.test.ts.
 */
import {
  DECISION_CODES,
  DECISION_PRIORITY,
  DISCLAIMER,
  STUB_MODEL_VERSION,
  type ClassProbs,
  type DecisionCode,
  type Eye,
  type Health,
  type ImageResult,
  type ModelCard,
  type Overlays,
  type Patient,
  type PatientDetail,
  type PatientRef,
  type RawBleeding,
  type RawDisc,
  type RawEvidence,
  type RawImage,
  type RawOod,
  type RawQuality,
  type RawSeverity,
  type RawOverlays,
  type RawPatient,
  type RawPatientRef,
  type RawProbs,
  type RawResult,
  type RawScreening,
  type RawUser,
  type RawVesselFeatures,
  type Screening,
  type ScreeningImage,
  type User,
  type UserRole,
  type VesselFeatures,
  type VsiPoint,
} from './types';

type Dict = Record<string, unknown>;

export function isRecord(v: unknown): v is Dict {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

function num(v: unknown): number | null {
  if (typeof v === 'number' && Number.isFinite(v)) return v;
  if (typeof v === 'string' && v.trim() !== '' && Number.isFinite(Number(v))) return Number(v);
  return null;
}

function str(v: unknown): string | null {
  if (typeof v === 'string') return v;
  if (typeof v === 'number') return String(v);
  return null;
}

function bool(v: unknown): boolean | null {
  return typeof v === 'boolean' ? v : null;
}

function strArray(v: unknown): string[] {
  return Array.isArray(v) ? v.filter((x): x is string => typeof x === 'string') : [];
}

/** First defined (non-null, non-undefined) value. */
function first<T>(...values: Array<T | null | undefined>): T | null {
  for (const v of values) if (v !== null && v !== undefined) return v;
  return null;
}

/** Unwrap `{ key: value }` envelopes: `{screening: {...}}` -> `{...}`. */
export function unwrap(raw: unknown, key: string): unknown {
  if (isRecord(raw) && key in raw && raw[key] !== undefined) return raw[key];
  return raw;
}

/** Extract a list from `[...]`, `{key: [...]}`, `{items: [...]}` or `{data: [...]}`. */
export function unwrapList(raw: unknown, key: string): unknown[] {
  if (Array.isArray(raw)) return raw;
  if (isRecord(raw)) {
    for (const k of [key, 'items', 'data', 'results']) {
      const v = raw[k];
      if (Array.isArray(v)) return v;
    }
  }
  return [];
}

export function normalizeDecisionCode(v: unknown): DecisionCode | null {
  if (typeof v !== 'string') return null;
  const code = v.trim().toUpperCase().replace(/[\s-]+/g, '_');
  return (DECISION_CODES as readonly string[]).includes(code) ? (code as DecisionCode) : null;
}

/** Highest-priority decision (INTERFACES §7). Returns null for an empty list. */
export function summarizeDecisions(codes: ReadonlyArray<DecisionCode | null | undefined>): DecisionCode | null {
  const present = new Set(codes.filter((c): c is DecisionCode => !!c));
  for (const code of DECISION_PRIORITY) if (present.has(code)) return code;
  return null;
}

export function normalizeProbs(v: unknown): ClassProbs | null {
  if (Array.isArray(v) && v.length >= 3) {
    const [a, b, c] = v.map(num);
    if (a === null || a === undefined || b === null || b === undefined || c === null || c === undefined) return null;
    return { normal: a, preplus: b, plus: c };
  }
  if (isRecord(v)) {
    const p = v as RawProbs;
    const normal = num(p.normal);
    const preplus = num(first(p.preplus, p.pre_plus));
    const plus = num(p.plus);
    if (normal === null || preplus === null || plus === null) return null;
    return { normal, preplus, plus };
  }
  return null;
}

const BASE64_RE = /^[A-Za-z0-9+/=\s]+$/;

/** Turn an overlay value (URL, data URI or bare base64 PNG) into an `<img src>`; null when empty. */
export function toImageSrc(v: unknown): string | null {
  if (typeof v !== 'string') return null;
  const s = v.trim();
  if (s === '' || s === 'base64') return null;
  if (/^(data:|https?:|blob:)/i.test(s) || s.startsWith('/')) return s;
  if (s.length > 64 && BASE64_RE.test(s)) return `data:image/png;base64,${s.replace(/\s+/g, '')}`;
  // Relative storage path (e.g. "api/images/1/overlays/vessels").
  return `/${s.replace(/^\.?\//, '')}`;
}

export function normalizeOverlays(raw: unknown, originalUrl: string): Overlays {
  const o = (isRecord(raw) ? raw : {}) as RawOverlays;
  return {
    original: toImageSrc(o.original) ?? originalUrl,
    vessels: toImageSrc(first(o.vessels, o.vesselsUrl, o.vessels_url, o.vessels_png)),
    ridge: toImageSrc(first(o.ridge, o.ridgeUrl, o.ridge_url, o.ridge_png)),
    heatmap: toImageSrc(first(o.heatmap, o.heatmapUrl, o.gradcam, o.gradcamUrl, o.gradcam_url, o.gradcam_png)),
  };
}

export function normalizeVesselFeatures(raw: unknown): VesselFeatures | null {
  if (!isRecord(raw)) return null;
  const f = raw as RawVesselFeatures;
  return {
    tortuosityTop10: num(first(f.tortuosity_top10, f.tortuosityTop10)),
    tortuosityMedian: num(first(f.tortuosity_median, f.tortuosityMedian)),
    widthTop20Px: num(first(f.width_top20_px, f.widthTop20Px)),
    density: num(f.density),
    branches: num(f.branches),
    discFound: bool(first(f.disc_found, f.discFound)),
  };
}

function isStubVersion(v: string | null | undefined): boolean {
  return typeof v === 'string' && v.trim().toUpperCase() === STUB_MODEL_VERSION;
}

/** Normalise one stored Result / ML response. `imageUrl` is the original photo for the overlay viewer. */
export function normalizeResult(raw: unknown, imageUrl: string, fallbackVersion?: string | null): ImageResult | null {
  if (!isRecord(raw)) return null;
  const r = raw as RawResult;
  const sev: RawSeverity = isRecord(r.severity) ? r.severity : {};
  const decisionObj = isRecord(r.decision) ? r.decision : null;
  const code =
    normalizeDecisionCode(decisionObj ? decisionObj.code : r.decision) ??
    // An unknown or missing decision is shown as "not sure" — the safe default for screening support.
    'NOT_SURE';
  const reasons = decisionObj?.reasons ? strArray(decisionObj.reasons) : strArray(r.reasons);
  const probs = normalizeProbs(first(r.probs, sev.probs));
  const confidenceRaw = num(first(sev.confidence, r.confidence));
  const confidence = confidenceRaw ?? (probs ? Math.max(probs.normal, probs.preplus, probs.plus) : null);
  const modelVersion = str(first(r.modelVersion, r.model_version, fallbackVersion)) ?? 'unknown';
  const quality: RawQuality = isRecord(r.quality) ? r.quality : {};
  const scores: NonNullable<RawQuality['scores']> = isRecord(quality.scores) ? quality.scores : {};
  const ood: RawOod = isRecord(r.ood) ? r.ood : {};
  const bleeding: RawBleeding = isRecord(r.bleeding) ? r.bleeding : {};
  const evidence: RawEvidence = isRecord(r.evidence) ? r.evidence : {};
  const disc: RawDisc | null = isRecord(evidence.disc) ? evidence.disc : null;
  const bleedingAvailable = bool(bleeding.available) ?? num(bleeding.prob) !== null;

  return {
    id: str(r.id),
    modelVersion,
    demo: isStubVersion(modelVersion) || r.demoMode === true,
    vsi: num(first(r.vsi, sev.vsi)),
    probs,
    label: str(first(sev.label, r.label)),
    confidence,
    calibrated: bool(first(sev.calibrated, r.calibrated)),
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
    stubComponents: strArray(first(r.stub_components, r.stubComponents)),
  };
}

export function normalizeEye(v: unknown): Eye {
  const s = typeof v === 'string' ? v.trim().toUpperCase() : '';
  if (s === 'OD' || s === 'RIGHT') return 'OD';
  if (s === 'OS' || s === 'LEFT') return 'OS';
  return 'unknown';
}

export function imageUrlFor(id: string): string {
  return `/api/images/${encodeURIComponent(id)}`;
}

export function normalizeImage(raw: unknown, index: number, fallbackVersion?: string | null): ScreeningImage {
  const im = (isRecord(raw) ? raw : {}) as RawImage;
  const id = str(first(im.id, im.imageId)) ?? `image-${index + 1}`;
  const url = toImageSrc(first(im.url, im.imageUrl)) ?? imageUrlFor(id);
  const rawResult = first(im.result, Array.isArray(im.results) ? im.results[im.results.length - 1] : null);
  return { id, eye: normalizeEye(im.eye), url, result: normalizeResult(rawResult, url, fallbackVersion) };
}

export function normalizePatientRef(raw: unknown): PatientRef | null {
  if (!isRecord(raw)) return null;
  const p = raw as RawPatientRef;
  const id = str(p.id);
  if (id === null) return null;
  return {
    id,
    babyCode: str(first(p.babyCode, p.baby_code)) ?? id,
    gaWeeks: num(p.gaWeeks),
    bwGrams: num(p.bwGrams),
  };
}

function operatorName(v: RawScreening['operator']): string | null {
  if (typeof v === 'string') return v;
  if (isRecord(v)) return str(first(v.name, v.email));
  return null;
}

/** Normalise a screening. Accepts the bare object or a `{screening, disclaimer, modelVersion}` envelope. */
export function normalizeScreening(input: unknown): Screening {
  const envelope = isRecord(input) ? input : {};
  const s = (isRecord(unwrap(input, 'screening')) ? unwrap(input, 'screening') : {}) as RawScreening;
  const envModel = str(first(s.modelVersion, envelope.modelVersion as string | undefined));
  let images: ScreeningImage[] = (Array.isArray(s.images) ? s.images : []).map((im, i) =>
    normalizeImage(im, i, envModel),
  );
  // Some APIs return results next to images instead of nested; attach by imageId when possible.
  if (Array.isArray(s.results) && images.every((im) => im.result === null)) {
    images = images.map((im) => {
      const match = s.results?.find((r) => str(r.imageId) === im.id);
      return match ? { ...im, result: normalizeResult(match, im.url, envModel) } : im;
    });
  }
  const modelVersion =
    envModel ?? images.map((im) => im.result?.modelVersion).find((v): v is string => typeof v === 'string') ?? null;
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
    disclaimer: str(first(s.disclaimer, envelope.disclaimer as string | undefined)) ?? DISCLAIMER,
  };
}

export function normalizeScreeningList(raw: unknown): Screening[] {
  return unwrapList(raw, 'screenings').map((s) => normalizeScreening(s));
}

export function normalizePatient(raw: unknown): Patient {
  const p = (isRecord(raw) ? raw : {}) as RawPatient;
  const ref = normalizePatientRef(p) ?? { id: '', babyCode: '', gaWeeks: null, bwGrams: null };
  return {
    ...ref,
    createdAt: str(p.createdAt),
    latestScreening: isRecord(p.latestScreening) ? normalizeScreening(p.latestScreening) : null,
  };
}

export function normalizePatientList(raw: unknown): Patient[] {
  return unwrapList(raw, 'patients').map(normalizePatient);
}

/** Highest VSI among images whose result passed quality (null when none). */
export function screeningVsi(s: Screening): number | null {
  const values = s.images
    .map((im) => im.result)
    .filter((r): r is ImageResult => !!r && r.decision.code !== 'RETAKE' && r.vsi !== null)
    .map((r) => r.vsi as number);
  return values.length ? Math.max(...values) : null;
}

export function normalizePatientDetail(input: unknown): PatientDetail {
  const env = isRecord(input) ? input : {};
  const p = (isRecord(unwrap(input, 'patient')) ? unwrap(input, 'patient') : {}) as RawPatient;
  const base = normalizePatient(p);
  const rawScreenings = first(
    Array.isArray(env.screenings) ? (env.screenings as unknown[]) : null,
    Array.isArray(p.screenings) ? p.screenings : null,
  );
  const screenings = (rawScreenings ?? []).map((s) => {
    const n = normalizeScreening(s);
    return { ...n, patientId: n.patientId || base.id, patient: n.patient ?? base };
  });
  const rawTrend = first(
    Array.isArray(env.vsiTrend) ? (env.vsiTrend as unknown[]) : null,
    Array.isArray(p.vsiTrend) ? p.vsiTrend : null,
  );
  let vsiTrend: VsiPoint[];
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
      .filter((t): t is VsiPoint => t.vsi !== null);
  } else {
    vsiTrend = screenings
      .map((s): Omit<VsiPoint, 'vsi'> & { vsi: number | null } => ({
        date: s.date,
        pmaWeeks: s.pmaWeeks,
        vsi: screeningVsi(s),
        screeningId: s.id,
        demo: s.demoMode,
      }))
      .filter((t): t is VsiPoint => t.vsi !== null);
  }
  // By PMA only when every visit has one (as the chart's x-axis does); PMA is optional, and mixing PMA weeks with
  // dates in one key put all PMA visits first. Otherwise by visit date.
  const byPma = vsiTrend.every((t) => t.pmaWeeks !== null);
  vsiTrend.sort((a, b) =>
    byPma ? (a.pmaWeeks as number) - (b.pmaWeeks as number) || dateValue(a.date) - dateValue(b.date) : dateValue(a.date) - dateValue(b.date),
  );
  screenings.sort((a, b) => dateValue(b.date) - dateValue(a.date));
  return { ...base, screenings, vsiTrend };
}

function dateValue(d: string | null): number {
  const t = d ? Date.parse(d) : Number.NaN;
  return Number.isFinite(t) ? t : 0;
}

const ROLES: readonly UserRole[] = ['WORKER', 'SPECIALIST', 'ADMIN'];

export function normalizeUser(input: unknown): User | null {
  const u = unwrap(input, 'user');
  if (!isRecord(u)) return null;
  const raw = u as RawUser;
  const id = str(raw.id);
  const email = str(raw.email);
  if (!id && !email) return null;
  const role = typeof raw.role === 'string' ? raw.role.toUpperCase() : 'WORKER';
  return {
    id: id ?? email ?? '',
    email: email ?? '',
    name: str(raw.name),
    role: (ROLES as readonly string[]).includes(role) ? (role as UserRole) : 'WORKER',
  };
}

export function normalizeHealth(input: unknown, mock: boolean): Health {
  const h = isRecord(input) ? input : {};
  const ml = isRecord(h.ml) ? h.ml : {};
  const modelVersion = str(first(h.modelVersion, h.model_version, ml.model_version, ml.modelVersion));
  const modeRaw = str(first(h.mode, ml.mode));
  const mode = modeRaw === 'real' || modeRaw === 'stub' ? modeRaw : isStubVersion(modelVersion) ? 'stub' : 'unknown';
  return {
    status: str(h.status) ?? 'unknown',
    mode,
    modelVersion,
    demoMode: h.demoMode === true || mode === 'stub' || isStubVersion(modelVersion) || mock,
    mock,
  };
}

/** Model card: untrained when `trained === false`, the version is STUB, or the card is empty. */
export function normalizeModelCard(input: unknown): ModelCard {
  const raw = isRecord(input) ? input : {};
  const modelVersion = str(first(raw.model_version, raw.modelVersion));
  const meaningfulKeys = Object.keys(raw).filter((k) => !['trained', 'message', 'disclaimer'].includes(k));
  const trained = raw.trained !== false && !isStubVersion(modelVersion) && meaningfulKeys.length > 0;
  return {
    trained,
    message: str(raw.message),
    modelVersion,
    raw,
  };
}
