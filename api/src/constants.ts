/**
 * Shared constants for the ROP screening API.
 *
 * The disclaimer text is fixed by the project specification (CLAUDE.md B0.9) and must match
 * `ropnet.config.DISCLAIMER` in the ML service exactly.
 */

export const DISCLAIMER = 'Screening support only. Not a diagnosis.' as const;

export const PROJECT_NAME = 'Vessel-Guided Explainable Deep Learning for ROP Severity Scoring' as const;

/** Model version reported by the ML service when the severity model is not trained (stub mode). */
export const STUB_MODEL_VERSION = 'STUB' as const;

/** Name of the httpOnly session cookie (docs/INTERFACES.md section 7). */
export const AUTH_COOKIE = 'rop_token' as const;

/** Decision codes produced by the ML decision policy (CLAUDE.md B5.6). */
export const DECISION_CODES = ['REFER_URGENT', 'REFER_REVIEW', 'NOT_SURE', 'RETAKE', 'NO_REFERRAL'] as const;
export type DecisionCode = (typeof DECISION_CODES)[number];

/**
 * Priority used for a screening's summary decision (docs/INTERFACES.md section 7):
 * REFER_URGENT > REFER_REVIEW > NOT_SURE > RETAKE > NO_REFERRAL. Higher number = higher priority.
 */
export const DECISION_PRIORITY: Readonly<Record<DecisionCode, number>> = {
  REFER_URGENT: 5,
  REFER_REVIEW: 4,
  NOT_SURE: 3,
  RETAKE: 2,
  NO_REFERRAL: 1,
};

/**
 * Human wording, symbol and status colour for each decision (always shown together: words + icon + colour).
 * `color` is the badge fill and `textColor` the badge text in the PDF report; every pair reaches the
 * WCAG AA contrast ratio of at least 4.5:1 (checked in tests/unit.test.ts). The amber fill is the darker
 * #975A16 because white text on the lighter #B7791F only reaches about 3.6:1.
 */
export const DECISION_DISPLAY: Readonly<
  Record<DecisionCode, { label: string; symbol: string; color: string; textColor: string }>
> = {
  REFER_URGENT: { label: 'Refer urgently', symbol: '▲', color: '#C53030', textColor: '#FFFFFF' },
  REFER_REVIEW: { label: 'Refer for specialist review', symbol: '●', color: '#975A16', textColor: '#FFFFFF' },
  NOT_SURE: { label: 'Not sure, please refer', symbol: '?', color: '#975A16', textColor: '#FFFFFF' },
  RETAKE: { label: 'Retake photo', symbol: '↻', color: '#5B6670', textColor: '#FFFFFF' },
  NO_REFERRAL: { label: 'No referral suggested', symbol: '✓', color: '#2F855A', textColor: '#FFFFFF' },
};

export const EYES = ['OD', 'OS', 'UNKNOWN'] as const;
export type EyeCode = (typeof EYES)[number];

export const ROLES = ['WORKER', 'SPECIALIST', 'ADMIN'] as const;
export type RoleCode = (typeof ROLES)[number];

/** Roles allowed to create screenings and retakes (ADMIN can do everything). */
export const SCREENING_ROLES: readonly RoleCode[] = ['WORKER', 'SPECIALIST', 'ADMIN'];

/** Upload limits (docs/INTERFACES.md section 7). */
export const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;
export const MIN_IMAGES_PER_SCREENING = 1;
export const MAX_IMAGES_PER_SCREENING = 4;
export const ALLOWED_IMAGE_MIME = ['image/jpeg', 'image/png'] as const;
export type AllowedImageMime = (typeof ALLOWED_IMAGE_MIME)[number];

/** Overlay kinds returned by the ML service (`evidence.overlays.{kind}_png`) and stored as files. */
export const OVERLAY_KINDS = ['vessels', 'ridge', 'gradcam'] as const;
export type OverlayKind = (typeof OVERLAY_KINDS)[number];

/**
 * Nominal display zones of the Vascular Severity Index (VSI, 1-9).
 * VSI = 1 + 4 * expected_rank, so the class anchors are normal = 1, pre-plus = 5, plus = 9
 * (CLAUDE.md B5.1). The zone boundaries are the midpoints between anchors: 3 and 7.
 * These are definitions of the index, not evaluation results.
 */
export const VSI_MIN = 1;
export const VSI_MAX = 9;
export const VSI_ZONES = [
  { key: 'normal', label: 'Normal', from: 1, to: 3, color: '#C6F6D5' },
  { key: 'preplus', label: 'Pre-plus', from: 3, to: 7, color: '#FEEBC8' },
  { key: 'plus', label: 'Plus', from: 7, to: 9, color: '#FED7D7' },
] as const;
