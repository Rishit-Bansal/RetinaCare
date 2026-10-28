/**
 * Shared constants for the API layer and the screens.
 *
 * Contract: docs/INTERFACES.md §7 (Node API, base `/api`, cookie `rop_token`) and the per-image ML response of
 * CLAUDE.md B8 as stored by the API. `normalize.js` turns whatever the API sends into the plain objects described
 * at the end of this file; screens only ever see those normalised objects.
 */

export const DISCLAIMER = 'Screening support only. Not a diagnosis.';
export const STUB_MODEL_VERSION = 'STUB';

/** Decision codes of the safety policy (CLAUDE.md B5.6). */
export const DECISION_CODES = ['RETAKE', 'NOT_SURE', 'REFER_URGENT', 'REFER_REVIEW', 'NO_REFERRAL'];

/** Summary priority (INTERFACES §7): REFER_URGENT > REFER_REVIEW > NOT_SURE > RETAKE > NO_REFERRAL. */
export const DECISION_PRIORITY = ['REFER_URGENT', 'REFER_REVIEW', 'NOT_SURE', 'RETAKE', 'NO_REFERRAL'];

export const USER_ROLES = ['WORKER', 'SPECIALIST', 'ADMIN'];

/** Camera codes sent to the API (manifest vocabulary, INTERFACES §1). */
export const CAMERAS = [
  { code: 'retcam3', label: 'RetCam 3' },
  { code: 'retcam_envision', label: 'RetCam Envision' },
  { code: 'retcam_shuttle', label: 'RetCam Shuttle' },
  { code: 'phoenix_icon', label: 'Phoenix ICON' },
  { code: 'neo', label: '3nethra Neo' },
  { code: 'unknown', label: 'Other' },
];

/*
 * Normalised shapes (what screens use). Every field is always present; unknown values are null.
 *
 * User          { id, email, name, role }                       role: WORKER | SPECIALIST | ADMIN
 * ImageResult   { id, modelVersion, demo, vsi, probs: {normal, preplus, plus} | null, label, confidence,
 *                 calibrated, decision: {code, reasons[]}, quality: {ok, reasons[], scores: {blur, brightness, glare}},
 *                 ood: {flag, distance, threshold}, bleeding: {prob, available},
 *                 evidence: {vesselFeatures, disc, overlays: {original, vessels, ridge, heatmap}}, stubComponents[] }
 * ScreeningImage{ id, eye: OD | OS | unknown, url, result: ImageResult | null }
 * Screening     { id, patientId, patient: {id, babyCode, gaWeeks, bwGrams} | null, pmaWeeks, camera, date, operator,
 *                 images[], summaryDecision, modelVersion, demoMode, disclaimer }
 * Patient       { id, babyCode, gaWeeks, bwGrams, createdAt, latestScreening }
 * PatientDetail Patient + { screenings[], vsiTrend: [{date, pmaWeeks, vsi, screeningId, demo}] }
 * Health        { status, mode: real | stub | unknown, modelVersion, demoMode, mock }
 * ModelCard     { trained, message, modelVersion, raw }        raw = the model card JSON as received
 */
