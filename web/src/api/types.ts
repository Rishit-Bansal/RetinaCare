/**
 * API types for the ROP screening web app — the ONE place that describes what the backend sends.
 *
 * Contract: docs/INTERFACES.md §7 (Node API, base `/api`, cookie `rop_token`) and the per-image ML response of
 * CLAUDE.md B8 as stored by the API. Two layers:
 *
 * 1. `Raw*` types: what the API may send. Every field is optional and several spellings are accepted
 *    (camelCase from the API, snake_case passed through from the ML service, string or object decisions,
 *    base64 overlays or storage URLs). `src/api/normalize.ts` converts them.
 * 2. Normalised types (no prefix): what the UI consumes. Always fully populated, `null` when unknown.
 *
 * If the API shape changes, update the Raw types and normalize.ts only; screens do not change.
 */

export const DISCLAIMER = 'Screening support only. Not a diagnosis.' as const;
export const STUB_MODEL_VERSION = 'STUB' as const;

/* ------------------------------------------------------------------ enums */

export type DecisionCode = 'RETAKE' | 'NOT_SURE' | 'REFER_URGENT' | 'REFER_REVIEW' | 'NO_REFERRAL';
export const DECISION_CODES: readonly DecisionCode[] = [
  'RETAKE',
  'NOT_SURE',
  'REFER_URGENT',
  'REFER_REVIEW',
  'NO_REFERRAL',
] as const;

/** Summary priority (INTERFACES §7): REFER_URGENT > REFER_REVIEW > NOT_SURE > RETAKE > NO_REFERRAL. */
export const DECISION_PRIORITY: readonly DecisionCode[] = [
  'REFER_URGENT',
  'REFER_REVIEW',
  'NOT_SURE',
  'RETAKE',
  'NO_REFERRAL',
] as const;

export type Eye = 'OD' | 'OS' | 'unknown';
export type UserRole = 'WORKER' | 'SPECIALIST' | 'ADMIN';

/** Camera codes sent to the API (manifest vocabulary, INTERFACES §1). */
export type CameraCode = 'retcam3' | 'retcam_envision' | 'retcam_shuttle' | 'phoenix_icon' | 'neo' | 'unknown';

export const CAMERAS: ReadonlyArray<{ code: CameraCode; label: string }> = [
  { code: 'retcam3', label: 'RetCam 3' },
  { code: 'retcam_envision', label: 'RetCam Envision' },
  { code: 'retcam_shuttle', label: 'RetCam Shuttle' },
  { code: 'phoenix_icon', label: 'Phoenix ICON' },
  { code: 'neo', label: '3nethra Neo' },
  { code: 'unknown', label: 'Other' },
];

/* ------------------------------------------------------------------ errors */

/** JSON error body: `{ "error": { "code", "message" } }`. */
export interface RawErrorBody {
  error?: { code?: string; message?: string };
  message?: string;
}

/* ------------------------------------------------------------------ raw (wire) types */

export interface RawUser {
  id?: string | number;
  email?: string;
  name?: string | null;
  role?: string;
}

export interface RawProbs {
  normal?: number;
  preplus?: number;
  pre_plus?: number;
  plus?: number;
}

export interface RawQuality {
  ok?: boolean;
  reasons?: string[];
  scores?: { blur?: number; brightness?: number; glare?: number };
}

export interface RawOod {
  flag?: boolean;
  distance?: number | null;
  threshold?: number | null;
}

export interface RawSeverity {
  vsi?: number | null;
  probs?: RawProbs | number[] | null;
  label?: string | null;
  confidence?: number | null;
  calibrated?: boolean | null;
  stage_probs?: number[] | Record<string, number> | null;
}

export interface RawBleeding {
  prob?: number | null;
  available?: boolean;
  reason?: string;
}

export interface RawDecision {
  code?: string;
  reasons?: string[];
}

export interface RawVesselFeatures {
  tortuosity_top10?: number | null;
  tortuosity_median?: number | null;
  width_top20_px?: number | null;
  density?: number | null;
  branches?: number | null;
  roi_px?: number | null;
  disc_found?: boolean | null;
  // camelCase variants
  tortuosityTop10?: number | null;
  tortuosityMedian?: number | null;
  widthTop20Px?: number | null;
  roiPx?: number | null;
  discFound?: boolean | null;
}

export interface RawDisc {
  x?: number;
  y?: number;
  diameter_px?: number;
  diameterPx?: number;
  found?: boolean;
}

/** Overlays: storage URLs (preferred, e.g. `/api/images/:id/overlays/vessels`) or base64 PNG strings. */
export interface RawOverlays {
  original?: string | null;
  vessels?: string | null;
  vessels_png?: string | null;
  vesselsUrl?: string | null;
  vessels_url?: string | null;
  ridge?: string | null;
  ridge_png?: string | null;
  ridgeUrl?: string | null;
  ridge_url?: string | null;
  heatmap?: string | null;
  gradcam?: string | null;
  gradcam_png?: string | null;
  gradcamUrl?: string | null;
  gradcam_url?: string | null;
  heatmapUrl?: string | null;
}

export interface RawEvidence {
  vessel_features?: RawVesselFeatures | null;
  vesselFeatures?: RawVesselFeatures | null;
  overlays?: RawOverlays | null;
  disc?: RawDisc | null;
}

/** A stored Result row (INTERFACES §7 / CLAUDE.md B9) or a raw ML response (CLAUDE.md B8). */
export interface RawResult {
  id?: string | number;
  imageId?: string | number;
  vsi?: number | null;
  probs?: RawProbs | number[] | null;
  label?: string | null;
  confidence?: number | null;
  calibrated?: boolean | null;
  decision?: string | RawDecision | null;
  reasons?: string[] | null;
  evidence?: RawEvidence | null;
  quality?: RawQuality | null;
  ood?: RawOod | null;
  bleeding?: RawBleeding | null;
  severity?: RawSeverity | null;
  modelVersion?: string | null;
  model_version?: string | null;
  demoMode?: boolean;
  stub_components?: string[];
  stubComponents?: string[];
  createdAt?: string;
}

export interface RawImage {
  id?: string | number;
  imageId?: string | number;
  eye?: string | null;
  url?: string | null;
  imageUrl?: string | null;
  result?: RawResult | null;
  results?: RawResult[] | null;
}

export interface RawPatientRef {
  id?: string | number;
  babyCode?: string;
  baby_code?: string;
  gaWeeks?: number | null;
  bwGrams?: number | null;
}

export interface RawScreening {
  id?: string | number;
  patientId?: string | number;
  patient?: RawPatientRef | null;
  pmaWeeks?: number | null;
  camera?: string | null;
  date?: string | null;
  createdAt?: string | null;
  operator?: { name?: string | null; email?: string } | string | null;
  images?: RawImage[] | null;
  results?: RawResult[] | null;
  summaryDecision?: string | null;
  summary_decision?: string | null;
  modelVersion?: string | null;
  demoMode?: boolean;
  disclaimer?: string;
}

export interface RawVsiPoint {
  date?: string | null;
  pmaWeeks?: number | null;
  vsi?: number | null;
  screeningId?: string | number;
}

export interface RawPatient extends RawPatientRef {
  createdAt?: string;
  latestScreening?: RawScreening | null;
  screenings?: RawScreening[] | null;
  vsiTrend?: RawVsiPoint[] | null;
}

/* ------------------------------------------------------------------ normalised types */

export interface User {
  id: string;
  email: string;
  name: string | null;
  role: UserRole;
}

export interface ClassProbs {
  normal: number;
  preplus: number;
  plus: number;
}

export interface Quality {
  ok: boolean;
  reasons: string[];
  scores: { blur: number | null; brightness: number | null; glare: number | null };
}

export interface Ood {
  flag: boolean;
  distance: number | null;
  threshold: number | null;
}

export interface Bleeding {
  /** null when the bleeding probe is not available (folded into the unusual-image flag). */
  prob: number | null;
  available: boolean;
}

export interface Decision {
  code: DecisionCode;
  reasons: string[];
}

export interface VesselFeatures {
  tortuosityTop10: number | null;
  tortuosityMedian: number | null;
  widthTop20Px: number | null;
  density: number | null;
  branches: number | null;
  discFound: boolean | null;
}

export interface Disc {
  x: number;
  y: number;
  diameterPx: number;
  found: boolean | null;
}

export type OverlayKind = 'original' | 'vessels' | 'ridge' | 'heatmap';

/** Image sources for the overlay viewer (URL or data URI); null when the component did not produce one. */
export type Overlays = Record<OverlayKind, string | null>;

export interface Evidence {
  vesselFeatures: VesselFeatures | null;
  disc: Disc | null;
  overlays: Overlays;
}

export interface ImageResult {
  id: string | null;
  modelVersion: string;
  /** True when this result comes from stub (untrained) models. */
  demo: boolean;
  vsi: number | null;
  probs: ClassProbs | null;
  label: string | null;
  confidence: number | null;
  calibrated: boolean | null;
  decision: Decision;
  quality: Quality;
  ood: Ood;
  bleeding: Bleeding;
  evidence: Evidence;
  stubComponents: string[];
}

export interface ScreeningImage {
  id: string;
  eye: Eye;
  url: string;
  result: ImageResult | null;
}

export interface PatientRef {
  id: string;
  babyCode: string;
  gaWeeks: number | null;
  bwGrams: number | null;
}

export interface Screening {
  id: string;
  patientId: string;
  patient: PatientRef | null;
  pmaWeeks: number | null;
  camera: string | null;
  /** ISO date or date-time. */
  date: string | null;
  operator: string | null;
  images: ScreeningImage[];
  summaryDecision: DecisionCode | null;
  modelVersion: string | null;
  demoMode: boolean;
  disclaimer: string;
}

export interface VsiPoint {
  date: string | null;
  pmaWeeks: number | null;
  vsi: number;
  screeningId: string | null;
  /** True when this visit's results come from the untrained STUB models (demo mode); never plotted in the trend. */
  demo: boolean;
}

export interface Patient extends PatientRef {
  createdAt: string | null;
  latestScreening: Screening | null;
}

export interface PatientDetail extends Patient {
  screenings: Screening[];
  vsiTrend: VsiPoint[];
}

/** API/ML health. `demoMode` is true whenever the backend runs stub models. */
export interface Health {
  status: string;
  mode: 'real' | 'stub' | 'unknown';
  modelVersion: string | null;
  demoMode: boolean;
  mock: boolean;
}

/**
 * Model card: the ONLY source of numbers on the About screen (models/model_card.json via GET /api/model-card).
 * Unknown shape beyond a few well-known keys, so it is kept raw and rendered generically.
 */
export interface ModelCard {
  trained: boolean;
  message: string | null;
  modelVersion: string | null;
  raw: Record<string, unknown>;
}

/* ------------------------------------------------------------------ request payloads */

export interface LoginInput {
  email: string;
  password: string;
}

export interface CreatePatientInput {
  babyCode: string;
  gaWeeks?: number;
  bwGrams?: number;
}

export interface CreateScreeningInput {
  patientId: string;
  pmaWeeks?: number;
  camera?: CameraCode;
  /** yyyy-mm-dd; sent as an extra form field (not pinned in INTERFACES §7). */
  date?: string;
  photos: Array<{ file: File; eye: Exclude<Eye, 'unknown'> }>;
}
