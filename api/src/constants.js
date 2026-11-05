/**
 * Shared constants for the ROP screening API.
 *
 * The disclaimer text is fixed by the project specification (CLAUDE.md B0.9) and must match
 * `ropnet.config.DISCLAIMER` in the ML service exactly.
 */

export const DISCLAIMER = 'Screening support only. Not a diagnosis.';

/**
 * The shared guest account behind "Continue as guest" (POST /api/auth/guest). The e-mail has no dotted domain on
 * purpose: the e-mail check of sign-in and sign-up rejects it, so nobody can register it or sign in to it with a
 * password; the only way in is the guest endpoint.
 */
export const GUEST_EMAIL = 'guest@retinacare';
export const GUEST_NAME = 'Guest';

export const PROJECT_NAME = 'Vessel-Guided Explainable Deep Learning for ROP Severity Scoring';

/** Product name shown in the web app and on the PDF report. */
export const APP_NAME = 'RetinaCare';

/** Model version reported by the ML service when the severity model is not trained (stub mode). */
export const STUB_MODEL_VERSION = 'STUB';

/** Name of the httpOnly session cookie (docs/INTERFACES.md section 7). */
export const AUTH_COOKIE = 'rop_token';

/** Decision codes produced by the ML decision policy (CLAUDE.md B5.6). */
export const DECISION_CODES = ['REFER_URGENT', 'REFER_REVIEW', 'NOT_SURE', 'RETAKE', 'NO_REFERRAL'];

/**
 * Priority used for a screening's summary decision (docs/INTERFACES.md section 7):
 * REFER_URGENT > REFER_REVIEW > NOT_SURE > RETAKE > NO_REFERRAL. Higher number = higher priority.
 */
export const DECISION_PRIORITY = Object.freeze({
  REFER_URGENT: 5,
  REFER_REVIEW: 4,
  NOT_SURE: 3,
  RETAKE: 2,
  NO_REFERRAL: 1,
});

/**
 * Human wording, symbol and status colour for each decision (always shown together: words + icon + colour).
 * `color` is the badge fill and `textColor` the badge text in the PDF report; every pair reaches the
 * WCAG AA contrast ratio of at least 4.5:1 (checked in tests/unit.test.js). The amber fill is the darker
 * #975A16 because white text on the lighter #B7791F only reaches about 3.6:1.
 */
export const DECISION_DISPLAY = Object.freeze({
  REFER_URGENT: { label: 'Refer urgently', symbol: '▲', color: '#C53030', textColor: '#FFFFFF' },
  REFER_REVIEW: { label: 'Refer for specialist review', symbol: '●', color: '#975A16', textColor: '#FFFFFF' },
  NOT_SURE: { label: 'Not sure, please refer', symbol: '?', color: '#975A16', textColor: '#FFFFFF' },
  RETAKE: { label: 'Retake photo', symbol: '↻', color: '#5B6670', textColor: '#FFFFFF' },
  NO_REFERRAL: { label: 'No referral suggested', symbol: '✓', color: '#2F855A', textColor: '#FFFFFF' },
});

export const EYES = ['OD', 'OS', 'UNKNOWN'];

export const ROLES = ['WORKER', 'SPECIALIST', 'ADMIN'];

/** Roles allowed to create screenings and retakes (ADMIN can do everything). */
export const SCREENING_ROLES = ['WORKER', 'SPECIALIST', 'ADMIN'];

/** Upload limits (docs/INTERFACES.md section 7). */
export const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;
export const MIN_IMAGES_PER_SCREENING = 1;
export const MAX_IMAGES_PER_SCREENING = 4;
/**
 * Most current photos one screening session can hold when photos are added one at a time
 * (POST /api/screenings/:id/images). Each request still carries at most MAX_IMAGES_PER_SCREENING photos.
 */
export const MAX_IMAGES_PER_SESSION = 12;
export const ALLOWED_IMAGE_MIME = ['image/jpeg', 'image/png'];

/** Overlay kinds returned by the ML service (`evidence.overlays.{kind}_png`) and stored as files. */
export const OVERLAY_KINDS = ['vessels', 'ridge', 'gradcam'];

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
];
