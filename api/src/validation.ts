/** Shared zod helpers for request validation (JSON bodies, multipart fields and query strings). */
import { z } from 'zod';
import { EYES, type EyeCode } from './constants';
import { badRequest } from './errors';

/**
 * Optional finite number within [min, max]. Accepts numbers or numeric strings (multipart fields are
 * strings); "", null and undefined mean "not given" and become `undefined`.
 */
export function optionalNumber(min: number, max: number, label: string) {
  return z.preprocess(
    (v) => {
      if (v === undefined || v === null) return undefined;
      if (typeof v === 'string') {
        const t = v.trim();
        if (t === '' || t === 'null' || t === 'undefined') return undefined;
        return Number(t);
      }
      return v;
    },
    z
      .number({ error: `${label} must be a number` })
      .refine(Number.isFinite, `${label} must be a number`)
      .min(min, `${label} must be at least ${min}`)
      .max(max, `${label} must be at most ${max}`)
      .optional(),
  );
}

/** Optional short code such as a camera name ("retcam3", "neo"). */
export const optionalCode = z.preprocess(
  (v) => (typeof v === 'string' && v.trim() === '' ? undefined : v),
  z
    .string()
    .trim()
    .max(64)
    .regex(/^[A-Za-z0-9 ._-]+$/, 'Only letters, digits, spaces, dots, dashes and underscores are allowed')
    .optional(),
);

export const idParam = z.string().trim().min(1).max(64);

/** `limit` query parameter. */
export function limitQuery(def: number, max: number) {
  return z.coerce.number().int().min(1).max(max).default(def);
}

/** Map "OD", "os", "unknown", "left", "right" ... to the Eye enum. */
export function normaliseEye(v: unknown): EyeCode | null {
  if (v === undefined || v === null || v === '') return 'UNKNOWN';
  if (typeof v !== 'string') return null;
  const t = v.trim().toUpperCase();
  if ((EYES as readonly string[]).includes(t)) return t as EyeCode;
  if (t === 'RIGHT' || t === 'R') return 'OD';
  if (t === 'LEFT' || t === 'L') return 'OS';
  if (t === 'NA' || t === 'N/A' || t === '?') return 'UNKNOWN';
  return null;
}

/**
 * Parse the `eyes` multipart field: a JSON array aligned with the uploaded files (e.g. `["OD","OS"]`),
 * or a comma-separated list. Missing -> every eye UNKNOWN.
 */
export function parseEyes(raw: unknown, count: number): EyeCode[] {
  if (raw === undefined || raw === null || (typeof raw === 'string' && raw.trim() === '')) {
    return Array.from({ length: count }, () => 'UNKNOWN');
  }
  let list: unknown[];
  if (Array.isArray(raw)) {
    list = raw;
  } else if (typeof raw === 'string') {
    const t = raw.trim();
    if (t.startsWith('[')) {
      try {
        const parsed: unknown = JSON.parse(t);
        if (!Array.isArray(parsed)) throw new Error('not an array');
        list = parsed;
      } catch {
        throw badRequest('"eyes" must be a JSON array such as ["OD","OS"].');
      }
    } else {
      list = t.split(',');
    }
  } else {
    throw badRequest('"eyes" must be a JSON array such as ["OD","OS"].');
  }
  if (list.length !== count) {
    throw badRequest(`"eyes" has ${list.length} entries but ${count} image(s) were uploaded.`);
  }
  return list.map((v, i) => {
    const eye = normaliseEye(v);
    if (!eye) throw badRequest(`"eyes[${i}]" must be OD, OS or unknown.`);
    return eye;
  });
}

/** Optional visit date: yyyy-mm-dd or an ISO date-time, not more than one day in the future. */
export const optionalDate = z.preprocess(
  (v) => (typeof v === 'string' && v.trim() === '' ? undefined : v),
  z
    .string()
    .trim()
    .max(40)
    .transform((s, ctx) => {
      const d = /^\d{4}-\d{2}-\d{2}$/.test(s) ? new Date(`${s}T12:00:00.000Z`) : new Date(s);
      if (Number.isNaN(d.getTime())) {
        ctx.addIssue({ code: 'custom', message: 'date must be yyyy-mm-dd or an ISO date-time' });
        return z.NEVER;
      }
      if (d.getTime() > Date.now() + 24 * 3600 * 1000) {
        ctx.addIssue({ code: 'custom', message: 'date cannot be in the future' });
        return z.NEVER;
      }
      return d;
    })
    .optional(),
);
