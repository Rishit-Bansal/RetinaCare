/**
 * Form validation for the New screening wizard. Ranges are plausibility checks for data entry (typos such as
 * 280 weeks or 12 g), not clinical thresholds. Validators return `{ field: message }` for the fields with errors.
 */
export const GA_RANGE = { min: 20, max: 44 }; // gestational age at birth, weeks
export const BW_RANGE = { min: 300, max: 6000 }; // birth weight, grams
export const PMA_RANGE = { min: 24, max: 70 }; // post-menstrual age at the visit, weeks
export const BABY_CODE_RE = /^[A-Za-z0-9][A-Za-z0-9 _./-]{0,39}$/;

/** Parse an optional numeric field: "" -> undefined, "27.5" -> 27.5, "abc" -> NaN. */
export function parseOptionalNumber(raw) {
  const s = raw.trim().replace(',', '.');
  if (s === '') return undefined;
  return Number(s);
}

function rangeError(v, range, unit) {
  if (v === undefined) return undefined;
  if (!Number.isFinite(v)) return 'Enter a number.';
  if (v < range.min || v > range.max) return `Enter a value between ${range.min} and ${range.max} ${unit}.`;
  return undefined;
}

/** `v`: { babyCode, gaWeeks, bwGrams } as typed (strings). */
export function validateBaby(v) {
  const errors = {};
  const code = v.babyCode.trim();
  if (!code) errors.babyCode = 'Enter a baby code.';
  else if (!BABY_CODE_RE.test(code)) errors.babyCode = 'Use up to 40 letters, numbers, spaces, - _ . or /.';
  const ga = rangeError(parseOptionalNumber(v.gaWeeks), GA_RANGE, 'weeks');
  if (ga) errors.gaWeeks = ga;
  const bw = rangeError(parseOptionalNumber(v.bwGrams), BW_RANGE, 'g');
  if (bw) errors.bwGrams = bw;
  return errors;
}

/**
 * `v`: { pmaWeeks, camera, date } as typed. `today` is yyyy-mm-dd (local). PMA and camera are optional (the AI reads
 * the photo alone; both are recorded for the report, the history chart and per-camera checks).
 * `gaWeeks` (if known) is a lower bound for the PMA.
 */
export function validateVisit(v, today, gaWeeks) {
  const errors = {};
  const pma = parseOptionalNumber(v.pmaWeeks);
  const pmaErr = rangeError(pma, PMA_RANGE, 'weeks');
  if (pmaErr) errors.pmaWeeks = pmaErr;
  else if (pma !== undefined && gaWeeks !== null && gaWeeks !== undefined && pma < gaWeeks) {
    errors.pmaWeeks = `PMA cannot be less than the gestational age at birth (${gaWeeks} weeks).`;
  }
  if (!/^\d{4}-\d{2}-\d{2}$/.test(v.date)) errors.date = 'Enter the visit date.';
  else if (v.date > today) errors.date = 'The visit date cannot be in the future.';
  return errors;
}

export function hasErrors(e) {
  return Object.values(e).some(Boolean);
}
