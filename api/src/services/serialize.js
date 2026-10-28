/**
 * Database records -> API JSON. Result-bearing responses are wrapped with `resultEnvelope`, which adds
 * the disclaimer, the model version and `demoMode: true` when the model version is "STUB".
 * Records come from services/records.js (dates are already ISO strings).
 */
import { DISCLAIMER, OVERLAY_KINDS, STUB_MODEL_VERSION } from '../constants.js';

/** Public user fields (never the password hash). */
export function serializeUser(u) {
  return { id: u.id, email: u.email, name: u.name, role: u.role, createdAt: u.createdAt };
}

/**
 * Disclaimer + model version for a response. `versions` are ordered newest first; the newest one is
 * reported, and demoMode is set when any of them is the stub.
 */
export function resultEnvelope(versions) {
  const clean = versions.filter((v) => typeof v === 'string' && v.length > 0);
  const env = { disclaimer: DISCLAIMER, modelVersion: clean[0] ?? null };
  if (clean.includes(STUB_MODEL_VERSION)) env.demoMode = true;
  return env;
}

const asObject = (v) => (v && typeof v === 'object' && !Array.isArray(v) ? v : {});

/** Stored evidence keeps overlay storage keys; the API exposes authenticated URLs instead. */
export function overlayKeys(evidence) {
  const overlays = asObject(asObject(evidence).overlays);
  const out = {};
  for (const kind of OVERLAY_KINDS) {
    const v = overlays[kind];
    out[kind] = typeof v === 'string' && v.length > 0 ? v : null;
  }
  return out;
}

export function overlayUrl(imageId, kind) {
  return `/api/images/${imageId}/overlays/${kind}`;
}

export function serializeResult(imageId, r) {
  const evidence = asObject(r.evidence);
  const keys = overlayKeys(r.evidence);
  const overlays = {};
  for (const kind of OVERLAY_KINDS) overlays[kind] = keys[kind] ? overlayUrl(imageId, kind) : null;
  return {
    id: r.id,
    modelVersion: r.modelVersion,
    demoMode: r.modelVersion === STUB_MODEL_VERSION,
    vsi: r.vsi,
    probs: r.probs,
    decision: { code: r.decision, reasons: Array.isArray(r.reasons) ? r.reasons : [] },
    severity: r.severity,
    quality: r.quality,
    ood: r.ood,
    bleeding: r.bleeding,
    evidence: {
      vessel_features: evidence.vessel_features ?? {},
      disc: evidence.disc ?? null,
      overlays,
    },
    createdAt: r.createdAt,
  };
}

export function serializeImage(img) {
  return {
    id: img.id,
    slot: img.slot,
    eye: img.eye,
    originalName: img.originalName,
    mime: img.mime,
    sizeBytes: img.sizeBytes,
    md5: img.md5,
    url: `/api/images/${img.id}`,
    createdAt: img.createdAt,
    result: img.result ? serializeResult(img.id, img.result) : null,
  };
}

/** Model versions of a screening's results, newest first. */
export function screeningModelVersions(s) {
  return s.images
    .map((i) => i.result)
    .filter((r) => r !== null && r !== undefined)
    .sort((a, b) => Date.parse(b.createdAt) - Date.parse(a.createdAt))
    .map((r) => r.modelVersion);
}

export function serializePatient(p) {
  return {
    id: p.id,
    babyCode: p.babyCode,
    gaWeeks: p.gaWeeks,
    bwGrams: p.bwGrams,
    createdAt: p.createdAt,
    createdBy: p.createdBy,
  };
}

export function serializeScreening(s) {
  const versions = screeningModelVersions(s);
  return {
    id: s.id,
    patientId: s.patientId,
    patient: {
      id: s.patient.id,
      babyCode: s.patient.babyCode,
      gaWeeks: s.patient.gaWeeks,
      bwGrams: s.patient.bwGrams,
    },
    pmaWeeks: s.pmaWeeks,
    camera: s.camera,
    date: s.date,
    createdAt: s.createdAt,
    operator: s.operator,
    summaryDecision: s.summaryDecision,
    modelVersion: versions[0] ?? null,
    demoMode: versions.includes(STUB_MODEL_VERSION),
    images: s.images.map(serializeImage),
    reportUrl: `/api/screenings/${s.id}/report.pdf`,
  };
}

/**
 * VSI trend for a baby, oldest screening first: `[{ screeningId, date, pmaWeeks, vsi, eye }]`.
 * Each point is the highest VSI among the screening's current images, ignoring results that cannot be
 * trusted: quality failures (decision RETAKE), unusual images (ood.flag true) and missing VSI.
 * Screenings with no usable result are skipped.
 */
export function vsiTrend(screenings) {
  const points = [];
  for (const s of [...screenings].sort((a, b) => Date.parse(a.date) - Date.parse(b.date))) {
    let best = null;
    for (const img of s.images) {
      const r = img.result;
      if (!r || typeof r.vsi !== 'number' || !Number.isFinite(r.vsi)) continue;
      if (r.decision === 'RETAKE') continue;
      if (asObject(r.ood).flag === true) continue;
      if (best === null || r.vsi > best.vsi) best = { vsi: r.vsi, eye: img.eye };
    }
    if (best) points.push({ screeningId: s.id, date: s.date, pmaWeeks: s.pmaWeeks, vsi: best.vsi, eye: best.eye });
  }
  return points;
}
