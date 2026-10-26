/**
 * Database rows -> API JSON. Result-bearing responses are wrapped with `resultEnvelope`, which adds
 * the disclaimer, the model version and `demoMode: true` when the model version is "STUB".
 */
import type { Prisma, User } from '@prisma/client';
import { DISCLAIMER, OVERLAY_KINDS, STUB_MODEL_VERSION, type OverlayKind } from '../constants';

export const screeningInclude = {
  patient: true,
  operator: { select: { id: true, name: true, email: true, role: true } },
  images: {
    where: { replacedAt: null },
    orderBy: [{ slot: 'asc' }, { createdAt: 'asc' }],
    include: { result: true },
  },
} satisfies Prisma.ScreeningInclude;

export type ScreeningFull = Prisma.ScreeningGetPayload<{ include: typeof screeningInclude }>;
export type ImageWithResult = ScreeningFull['images'][number];
export type ResultRow = NonNullable<ImageWithResult['result']>;

export interface PublicUser {
  id: string;
  email: string;
  name: string;
  role: User['role'];
  createdAt: string;
}

export function serializeUser(u: Pick<User, 'id' | 'email' | 'name' | 'role' | 'createdAt'>): PublicUser {
  return { id: u.id, email: u.email, name: u.name, role: u.role, createdAt: u.createdAt.toISOString() };
}

export interface ResultEnvelope {
  disclaimer: typeof DISCLAIMER;
  modelVersion: string | null;
  demoMode?: true;
}

/**
 * Disclaimer + model version for a response. `versions` are ordered newest first; the newest one is
 * reported, and demoMode is set when any of them is the stub.
 */
export function resultEnvelope(versions: ReadonlyArray<string | null | undefined>): ResultEnvelope {
  const clean = versions.filter((v): v is string => typeof v === 'string' && v.length > 0);
  const env: ResultEnvelope = { disclaimer: DISCLAIMER, modelVersion: clean[0] ?? null };
  if (clean.includes(STUB_MODEL_VERSION)) env.demoMode = true;
  return env;
}

type JsonObject = Record<string, unknown>;
const asObject = (v: unknown): JsonObject => (v && typeof v === 'object' && !Array.isArray(v) ? (v as JsonObject) : {});

/** Stored evidence keeps overlay storage keys; the API exposes authenticated URLs instead. */
export function overlayKeys(evidence: unknown): Record<OverlayKind, string | null> {
  const overlays = asObject(asObject(evidence).overlays);
  const out = {} as Record<OverlayKind, string | null>;
  for (const kind of OVERLAY_KINDS) {
    const v = overlays[kind];
    out[kind] = typeof v === 'string' && v.length > 0 ? v : null;
  }
  return out;
}

export function overlayUrl(imageId: string, kind: OverlayKind): string {
  return `/api/images/${imageId}/overlays/${kind}`;
}

export function serializeResult(imageId: string, r: ResultRow) {
  const evidence = asObject(r.evidence);
  const keys = overlayKeys(r.evidence);
  const overlays = {} as Record<OverlayKind, string | null>;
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
    createdAt: r.createdAt.toISOString(),
  };
}

export function serializeImage(img: ImageWithResult) {
  return {
    id: img.id,
    slot: img.slot,
    eye: img.eye,
    originalName: img.originalName,
    mime: img.mime,
    sizeBytes: img.sizeBytes,
    md5: img.md5,
    url: `/api/images/${img.id}`,
    createdAt: img.createdAt.toISOString(),
    result: img.result ? serializeResult(img.id, img.result) : null,
  };
}

/** Model versions of a screening's results, newest first. */
export function screeningModelVersions(s: Pick<ScreeningFull, 'images'>): string[] {
  return s.images
    .map((i) => i.result)
    .filter((r): r is ResultRow => r !== null)
    .sort((a, b) => b.createdAt.getTime() - a.createdAt.getTime())
    .map((r) => r.modelVersion);
}

export function serializePatient(p: {
  id: string;
  babyCode: string;
  gaWeeks: number | null;
  bwGrams: number | null;
  createdAt: Date;
  createdBy: string | null;
}) {
  return {
    id: p.id,
    babyCode: p.babyCode,
    gaWeeks: p.gaWeeks,
    bwGrams: p.bwGrams,
    createdAt: p.createdAt.toISOString(),
    createdBy: p.createdBy,
  };
}

export function serializeScreening(s: ScreeningFull) {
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
    date: s.date.toISOString(),
    createdAt: s.createdAt.toISOString(),
    operator: s.operator,
    summaryDecision: s.summaryDecision,
    modelVersion: versions[0] ?? null,
    demoMode: versions.includes(STUB_MODEL_VERSION),
    images: s.images.map(serializeImage),
    reportUrl: `/api/screenings/${s.id}/report.pdf`,
  };
}

export interface VsiTrendPoint {
  screeningId: string;
  date: string;
  pmaWeeks: number | null;
  vsi: number;
  eye: string;
}

/**
 * VSI trend for a baby, oldest screening first. Each point is the highest VSI among the screening's
 * current images, ignoring results that cannot be trusted: quality failures (decision RETAKE),
 * unusual images (ood.flag true) and missing VSI. Screenings with no usable result are skipped.
 */
export function vsiTrend(
  screenings: ReadonlyArray<{
    id: string;
    date: Date;
    pmaWeeks: number | null;
    images: ReadonlyArray<{ eye: string; result: Pick<ResultRow, 'vsi' | 'decision' | 'ood'> | null }>;
  }>,
): VsiTrendPoint[] {
  const points: VsiTrendPoint[] = [];
  for (const s of [...screenings].sort((a, b) => a.date.getTime() - b.date.getTime())) {
    let best: { vsi: number; eye: string } | null = null;
    for (const img of s.images) {
      const r = img.result;
      if (!r || r.vsi === null || !Number.isFinite(r.vsi)) continue;
      if (r.decision === 'RETAKE') continue;
      if (asObject(r.ood).flag === true) continue;
      if (best === null || r.vsi > best.vsi) best = { vsi: r.vsi, eye: img.eye };
    }
    if (best) points.push({ screeningId: s.id, date: s.date.toISOString(), pmaWeeks: s.pmaWeeks, vsi: best.vsi, eye: best.eye });
  }
  return points;
}
