/**
 * Helpers for rendering models/model_card.json (via GET /api/model-card) generically. The card is the ONLY source
 * of numbers on the About screen: these functions format what is in the file and never add values.
 */

export type Json = null | boolean | number | string | Json[] | { [k: string]: Json };

/** Top-level keys handled by the page itself, not rendered as sections. */
export const HIDDEN_KEYS = new Set(['trained', 'message', 'disclaimer']);

/** Preferred order of well-known sections; everything else follows in file order. */
export const SECTION_ORDER = [
  'model_version',
  'modelVersion',
  'created',
  'intended_use',
  'intendedUse',
  'out_of_scope',
  'datasets',
  'data',
  'training',
  'metrics',
  'results',
  'calibration',
  'safety',
  'limitations',
  'research_gaps',
  'gaps',
  'objectives',
  'gap_objective_mapping',
  'mapping',
  'research_questions',
];

export function orderedKeys(card: Record<string, unknown>): string[] {
  const keys = Object.keys(card).filter((k) => !HIDDEN_KEYS.has(k));
  const rank = (k: string) => {
    const i = SECTION_ORDER.indexOf(k);
    return i === -1 ? SECTION_ORDER.length : i;
  };
  return keys
    .map((k, i) => ({ k, i }))
    .sort((a, b) => rank(a.k) - rank(b.k) || a.i - b.i)
    .map((x) => x.k);
}

export interface CiValue {
  value: number;
  low: number | null;
  high: number | null;
  n: number | null;
}

const VALUE_KEYS = ['value', 'estimate', 'point', 'mean', 'median', 'auc', 'score'];
const LOW_KEYS = ['ci_low', 'ci_lower', 'lower', 'low', 'lo', 'ci95_low', 'lcl'];
const HIGH_KEYS = ['ci_high', 'ci_upper', 'upper', 'high', 'hi', 'ci95_high', 'ucl'];

function finite(v: unknown): v is number {
  return typeof v === 'number' && Number.isFinite(v);
}

function pick(obj: Record<string, unknown>, keys: string[]): number | null {
  for (const k of keys) if (finite(obj[k])) return obj[k] as number;
  return null;
}

/**
 * Recognise a metric with an optional 95% CI:
 * `0.91`, `{value, ci_low, ci_high}`, `{estimate, ci: [lo, hi]}`, `{mean, lower, upper, n}`.
 * Returns null for anything else.
 */
export function asCiValue(v: unknown): CiValue | null {
  if (finite(v)) return { value: v, low: null, high: null, n: null };
  if (typeof v !== 'object' || v === null || Array.isArray(v)) return null;
  const o = v as Record<string, unknown>;
  const value = pick(o, VALUE_KEYS);
  if (value === null) return null;
  let low = pick(o, LOW_KEYS);
  let high = pick(o, HIGH_KEYS);
  const ci = o.ci ?? o.ci95 ?? o.CI;
  if ((low === null || high === null) && Array.isArray(ci) && ci.length === 2 && finite(ci[0]) && finite(ci[1])) {
    low = ci[0];
    high = ci[1];
  }
  const n = finite(o.n) ? o.n : null;
  // Only plain metric objects: any other non-numeric fields mean this is a nested section, not a metric.
  const known = new Set([...VALUE_KEYS, ...LOW_KEYS, ...HIGH_KEYS, 'ci', 'ci95', 'CI', 'n', 'unit']);
  if (Object.keys(o).some((k) => !known.has(k))) return null;
  return { value, low, high, n };
}

/** Format a number as found in the file: integers as-is, other values with up to 3 decimals (trailing zeros cut). */
export function formatCardNumber(v: number): string {
  if (Number.isInteger(v)) return String(v);
  const s = v.toFixed(3);
  return s.replace(/0+$/, '').replace(/\.$/, '');
}

/** "0.912 (95% CI 0.88–0.94; n = 120)". */
export function formatCi(c: CiValue): string {
  let s = formatCardNumber(c.value);
  const extra: string[] = [];
  if (c.low !== null && c.high !== null) extra.push(`95% CI ${formatCardNumber(c.low)}–${formatCardNumber(c.high)}`);
  if (c.n !== null) extra.push(`n = ${c.n}`);
  if (extra.length) s += ` (${extra.join('; ')})`;
  return s;
}

/** True when every value of the object is a metric (so it can be shown as a two-column metrics table). */
export function isMetricRecord(v: unknown): v is Record<string, unknown> {
  if (typeof v !== 'object' || v === null || Array.isArray(v)) return false;
  const values = Object.values(v);
  return values.length > 0 && values.every((x) => asCiValue(x) !== null || x === null);
}

/** True for an array of flat objects (rendered as a table with the union of keys as columns). */
export function isRecordArray(v: unknown): v is Array<Record<string, unknown>> {
  return (
    Array.isArray(v) &&
    v.length > 0 &&
    v.every(
      (x) =>
        typeof x === 'object' &&
        x !== null &&
        !Array.isArray(x) &&
        Object.values(x).every((y) => y === null || typeof y !== 'object' || asCiValue(y) !== null),
    )
  );
}

export function unionKeys(rows: Array<Record<string, unknown>>): string[] {
  const keys: string[] = [];
  for (const r of rows) for (const k of Object.keys(r)) if (!keys.includes(k)) keys.push(k);
  return keys;
}

/** Scalar to display text (numbers formatted, booleans as yes/no, null as an em dash). */
export function scalarText(v: unknown): string {
  if (v === null || v === undefined) return '—';
  if (typeof v === 'boolean') return v ? 'yes' : 'no';
  if (typeof v === 'number') return Number.isFinite(v) ? formatCardNumber(v) : '—';
  if (typeof v === 'string') return v;
  const ci = asCiValue(v);
  if (ci) return formatCi(ci);
  return JSON.stringify(v);
}
