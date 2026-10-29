/**
 * Small hand-written request validation helpers (JSON bodies, multipart fields and query strings).
 *
 * A field parser is a function `(value) => parsedValue` that throws `FieldError` with a readable message.
 * `validate(source, { field: parser, ... })` runs all parsers and throws one 400 VALIDATION_ERROR listing
 * every problem as `details: [{ path, message }]`.
 */
import { EYES } from './constants.js';
import { badRequest, validationError } from './errors.js';

/** A field problem; `messages` lists every failed check (the error message is the first one). */
export class FieldError extends Error {
  constructor(messages) {
    const list = Array.isArray(messages) ? messages : [messages];
    super(list[0]);
    this.messages = list;
  }
}

/** Type name as used in messages ("undefined", "null", "array", "NaN", ...). */
export function typeName(v) {
  if (v === null) return 'null';
  if (Array.isArray(v)) return 'array';
  if (typeof v === 'number' && Number.isNaN(v)) return 'NaN';
  return typeof v;
}

const expected = (type, v) => new FieldError(`Invalid input: expected ${type}, received ${typeName(v)}`);

/** Run the parsers over `source` (missing source = {}); returns the parsed values by field name. */
export function validate(source, parsers) {
  const input = source && typeof source === 'object' ? source : {};
  const out = {};
  const issues = [];
  for (const [field, parse] of Object.entries(parsers)) {
    try {
      out[field] = parse(input[field]);
    } catch (err) {
      if (!(err instanceof FieldError)) throw err;
      for (const message of err.messages) issues.push({ path: field, message });
    }
  }
  if (issues.length) throw validationError(issues);
  return out;
}

/**
 * String parser. Options: `optional` (undefined allowed), `trim`, `lowerCase`, `min`, `max`, `pattern`,
 * plus custom messages `typeMessage`, `minMessage`, `maxMessage`, `patternMessage`.
 */
export function string(opts = {}) {
  const { optional = false, trim = true, lowerCase = false, min = 0, max = Infinity, pattern } = opts;
  return (v) => {
    if (v === undefined && optional) return undefined;
    if (typeof v !== 'string') throw opts.typeMessage ? new FieldError(opts.typeMessage) : expected('string', v);
    let s = trim ? v.trim() : v;
    if (lowerCase) s = s.toLowerCase();
    // Every failed check is reported (e.g. a blank code is both "required" and "not matching the pattern").
    const problems = [];
    if (s.length < min) problems.push(opts.minMessage ?? `Too small: expected string to have >=${min} characters`);
    if (s.length > max) problems.push(opts.maxMessage ?? `Too big: expected string to have <=${max} characters`);
    if (pattern && !pattern.test(s)) problems.push(opts.patternMessage ?? `Invalid string: must match pattern ${pattern}`);
    if (problems.length) throw new FieldError(problems);
    return s;
  };
}

/** Accepts anything (the value is checked later, e.g. `eyes`). */
export const anything = (v) => v;

/** "" / null / undefined / "null" / "undefined" mean "not given" for optional multipart fields. */
const isBlank = (v) =>
  v === undefined || v === null || (typeof v === 'string' && ['', 'null', 'undefined'].includes(v.trim()));

/**
 * Optional finite number within [min, max]. Accepts numbers or numeric strings (multipart fields are
 * strings); blanks become `undefined`.
 */
export function optionalNumber(min, max, label) {
  return (v) => {
    if (isBlank(v)) return undefined;
    const n = typeof v === 'string' ? Number(v.trim()) : v;
    if (typeof n !== 'number' || !Number.isFinite(n)) throw new FieldError(`${label} must be a number`);
    if (n < min) throw new FieldError(`${label} must be at least ${min}`);
    if (n > max) throw new FieldError(`${label} must be at most ${max}`);
    return n;
  };
}

/** Optional short code such as a camera name ("retcam3", "neo"). */
export function optionalCode(v) {
  if (v === undefined || (typeof v === 'string' && v.trim() === '')) return undefined;
  return string({
    max: 64,
    pattern: /^[A-Za-z0-9 ._-]+$/,
    patternMessage: 'Only letters, digits, spaces, dots, dashes and underscores are allowed',
  })(v);
}

/** Optional visit date: yyyy-mm-dd (stored as 12:00 UTC) or an ISO date-time, not more than one day in the future. */
export function optionalDate(v) {
  if (v === undefined || (typeof v === 'string' && v.trim() === '')) return undefined;
  const s = string({ max: 40 })(v);
  const dayOnly = /^\d{4}-\d{2}-\d{2}$/.test(s);
  if (dayOnly && !isCalendarDay(s)) throw new FieldError('date must be a real calendar day');
  const d = dayOnly ? new Date(`${s}T12:00:00.000Z`) : new Date(s);
  if (Number.isNaN(d.getTime())) throw new FieldError('date must be yyyy-mm-dd or an ISO date-time');
  if (d.getTime() > Date.now() + 24 * 3600 * 1000) throw new FieldError('date cannot be in the future');
  return d;
}

/** `limit` query parameter: whole number in [1, max], `def` when missing. */
export function limitQuery(def, max) {
  return (v) => {
    if (v === undefined) return def;
    const n = Number(v);
    if (Number.isNaN(n)) throw expected('number', n);
    if (!Number.isInteger(n)) throw new FieldError('Invalid input: expected int, received number');
    if (n < 1) throw new FieldError('Too small: expected number to be >=1');
    if (n > max) throw new FieldError(`Too big: expected number to be <=${max}`);
    return n;
  };
}

/** `offset` query parameter: whole number >= 0, 0 when missing. */
export function offsetQuery(v) {
  if (v === undefined || v === '') return 0;
  if (typeof v !== 'string' || !/^\d{1,9}$/.test(v)) throw new FieldError('offset must be a whole number from 0 to 999999999');
  return Number(v);
}

/** True for a real calendar day written as yyyy-mm-dd (rejects e.g. 2026-02-30, which Date.parse rolls into March). */
function isCalendarDay(s) {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(s)) return false;
  const t = Date.parse(`${s}T00:00:00.000Z`);
  return Number.isFinite(t) && new Date(t).toISOString().slice(0, 10) === s;
}

/**
 * Optional history date filter. Either a calendar day (yyyy-mm-dd, compared as a UTC day) or an ISO date-time with a time
 * zone (an exact instant; the web app sends the viewer's local midnights this way so the filter matches the dates it
 * shows). Returns { day } or { instant } (ISO string), or undefined.
 */
export function optionalDayOrInstant(v) {
  if (v === undefined || v === '') return undefined;
  const s = string({ max: 40 })(v);
  if (isCalendarDay(s)) return { day: s };
  if (/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2}(\.\d{1,3})?)?(Z|[+-]\d{2}:\d{2})$/.test(s) && isCalendarDay(s.slice(0, 10))) {
    const t = Date.parse(s);
    if (Number.isFinite(t)) return { instant: new Date(t).toISOString() };
  }
  throw new FieldError('Use a date in the form yyyy-mm-dd or an ISO date-time with a time zone');
}

/** Route parameter id (1-64 characters); 400 VALIDATION_ERROR otherwise. */
export function parseId(v) {
  try {
    return string({ min: 1, max: 64 })(v);
  } catch (err) {
    if (err instanceof FieldError) throw validationError([{ path: '', message: err.message }]);
    throw err;
  }
}

/** Map "OD", "os", "unknown", "left", "right" ... to OD / OS / UNKNOWN (null when not recognised). */
export function normaliseEye(v) {
  if (v === undefined || v === null || v === '') return 'UNKNOWN';
  if (typeof v !== 'string') return null;
  const t = v.trim().toUpperCase();
  if (EYES.includes(t)) return t;
  if (t === 'RIGHT' || t === 'R') return 'OD';
  if (t === 'LEFT' || t === 'L') return 'OS';
  if (t === 'NA' || t === 'N/A' || t === '?') return 'UNKNOWN';
  return null;
}

/**
 * Parse the `eyes` multipart field: a JSON array aligned with the uploaded files (e.g. `["OD","OS"]`),
 * or a comma-separated list. Missing -> every eye UNKNOWN.
 */
export function parseEyes(raw, count) {
  if (raw === undefined || raw === null || (typeof raw === 'string' && raw.trim() === '')) {
    return Array.from({ length: count }, () => 'UNKNOWN');
  }
  const notArray = () => badRequest('"eyes" must be a JSON array such as ["OD","OS"].');
  let list;
  if (Array.isArray(raw)) {
    list = raw;
  } else if (typeof raw === 'string') {
    const t = raw.trim();
    if (t.startsWith('[')) {
      try {
        list = JSON.parse(t);
      } catch {
        throw notArray();
      }
      if (!Array.isArray(list)) throw notArray();
    } else {
      list = t.split(',');
    }
  } else {
    throw notArray();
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
