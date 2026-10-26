/**
 * Form validation for the New screening wizard. Ranges are plausibility checks for data entry (typos such as
 * 280 weeks or 12 g), not clinical thresholds.
 */
import type { CameraCode } from '../api/types';

export const GA_RANGE = { min: 20, max: 44 } as const; // gestational age at birth, weeks
export const BW_RANGE = { min: 300, max: 6000 } as const; // birth weight, grams
export const PMA_RANGE = { min: 24, max: 70 } as const; // post-menstrual age at the visit, weeks
export const BABY_CODE_RE = /^[A-Za-z0-9][A-Za-z0-9 _./-]{0,39}$/;

export type Errors<K extends string> = Partial<Record<K, string>>;

/** Parse an optional numeric field: "" -> undefined, "27.5" -> 27.5, "abc" -> NaN. */
export function parseOptionalNumber(raw: string): number | undefined {
  const s = raw.trim().replace(',', '.');
  if (s === '') return undefined;
  return Number(s);
}

function rangeError(v: number | undefined, range: { min: number; max: number }, unit: string): string | undefined {
  if (v === undefined) return undefined;
  if (!Number.isFinite(v)) return 'Enter a number.';
  if (v < range.min || v > range.max) return `Enter a value between ${range.min} and ${range.max} ${unit}.`;
  return undefined;
}

export interface BabyFormValues {
  babyCode: string;
  gaWeeks: string;
  bwGrams: string;
}

export function validateBaby(v: BabyFormValues): Errors<keyof BabyFormValues> {
  const errors: Errors<keyof BabyFormValues> = {};
  const code = v.babyCode.trim();
  if (!code) errors.babyCode = 'Enter a baby code.';
  else if (!BABY_CODE_RE.test(code)) errors.babyCode = 'Use up to 40 letters, numbers, spaces, - _ . or /.';
  const ga = rangeError(parseOptionalNumber(v.gaWeeks), GA_RANGE, 'weeks');
  if (ga) errors.gaWeeks = ga;
  const bw = rangeError(parseOptionalNumber(v.bwGrams), BW_RANGE, 'g');
  if (bw) errors.bwGrams = bw;
  return errors;
}

export interface VisitFormValues {
  pmaWeeks: string;
  camera: CameraCode | '';
  date: string;
}

/** `today` is yyyy-mm-dd (local). `gaWeeks` (if known) is a lower bound for the PMA. */
export function validateVisit(v: VisitFormValues, today: string, gaWeeks?: number | null): Errors<keyof VisitFormValues> {
  const errors: Errors<keyof VisitFormValues> = {};
  const pma = parseOptionalNumber(v.pmaWeeks);
  const pmaErr = rangeError(pma, PMA_RANGE, 'weeks');
  if (pmaErr) errors.pmaWeeks = pmaErr;
  else if (pma !== undefined && gaWeeks !== null && gaWeeks !== undefined && pma < gaWeeks) {
    errors.pmaWeeks = `PMA cannot be less than the gestational age at birth (${gaWeeks} weeks).`;
  }
  if (!v.camera) errors.camera = 'Choose the camera used.';
  if (!/^\d{4}-\d{2}-\d{2}$/.test(v.date)) errors.date = 'Enter the visit date.';
  else if (v.date > today) errors.date = 'The visit date cannot be in the future.';
  return errors;
}

export function hasErrors(e: Record<string, string | undefined>): boolean {
  return Object.values(e).some(Boolean);
}
