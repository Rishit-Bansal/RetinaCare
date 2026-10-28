/**
 * Helpers for rendering models/model_card.json (via GET /api/model-card) generically. The card is the ONLY source
 * of numbers on the About screen: these functions format what is in the file and never add values.
 */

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

export function orderedKeys(card) {
  const rank = (k) => {
    const i = SECTION_ORDER.indexOf(k);
    return i === -1 ? SECTION_ORDER.length : i;
  };
  return Object.keys(card)
    .filter((k) => !HIDDEN_KEYS.has(k))
    .map((k, i) => ({ k, i }))
    .sort((a, b) => rank(a.k) - rank(b.k) || a.i - b.i)
    .map((x) => x.k);
}

const VALUE_KEYS = ['value', 'estimate', 'point', 'mean', 'median', 'auc', 'score'];
const LOW_KEYS = ['ci_low', 'ci_lower', 'lower', 'low', 'lo', 'ci95_low', 'lcl'];
const HIGH_KEYS = ['ci_high', 'ci_upper', 'upper', 'high', 'hi', 'ci95_high', 'ucl'];
const METRIC_KEYS = new Set([...VALUE_KEYS, ...LOW_KEYS, ...HIGH_KEYS, 'ci', 'ci95', 'CI', 'n', 'unit']);

function finite(v) {
  return typeof v === 'number' && Number.isFinite(v);
}

function pick(obj, keys) {
  for (const k of keys) if (finite(obj[k])) return obj[k];
  return null;
}

/**
 * Recognise a metric with an optional 95% CI:
 * `0.91`, `{value, ci_low, ci_high}`, `{estimate, ci: [lo, hi]}`, `{mean, lower, upper, n}`.
 * Returns `{ value, low, high, n }` (null where absent), or null for anything else.
 */
export function asCiValue(v) {
  if (finite(v)) return { value: v, low: null, high: null, n: null };
  if (typeof v !== 'object' || v === null || Array.isArray(v)) return null;
  const value = pick(v, VALUE_KEYS);
  if (value === null) return null;
  let low = pick(v, LOW_KEYS);
  let high = pick(v, HIGH_KEYS);
  const ci = v.ci ?? v.ci95 ?? v.CI;
  if ((low === null || high === null) && Array.isArray(ci) && ci.length === 2 && finite(ci[0]) && finite(ci[1])) {
    [low, high] = ci;
  }
  const n = finite(v.n) ? v.n : null;
  // Only plain metric objects: any other field means this is a nested section, not a metric.
  if (Object.keys(v).some((k) => !METRIC_KEYS.has(k))) return null;
  return { value, low, high, n };
}

/** Format a number as found in the file: integers as-is, other values with up to 3 decimals (trailing zeros cut). */
export function formatCardNumber(v) {
  if (Number.isInteger(v)) return String(v);
  return v.toFixed(3).replace(/0+$/, '').replace(/\.$/, '');
}

/** "0.912 (95% CI 0.88–0.94; n = 120)". */
export function formatCi(c) {
  const extra = [];
  if (c.low !== null && c.high !== null) extra.push(`95% CI ${formatCardNumber(c.low)}–${formatCardNumber(c.high)}`);
  if (c.n !== null) extra.push(`n = ${c.n}`);
  const s = formatCardNumber(c.value);
  return extra.length ? `${s} (${extra.join('; ')})` : s;
}

/** True when every value of the object is a metric (so it can be shown as a two-column metrics table). */
export function isMetricRecord(v) {
  if (typeof v !== 'object' || v === null || Array.isArray(v)) return false;
  const values = Object.values(v);
  return values.length > 0 && values.every((x) => asCiValue(x) !== null || x === null);
}

/** True for an array of flat objects (rendered as a table with the union of keys as columns). */
export function isRecordArray(v) {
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

export function unionKeys(rows) {
  const keys = [];
  for (const r of rows) for (const k of Object.keys(r)) if (!keys.includes(k)) keys.push(k);
  return keys;
}

/** Scalar to display text (numbers formatted, booleans as yes/no, null as an em dash). */
export function scalarText(v) {
  if (v === null || v === undefined) return '—';
  if (typeof v === 'boolean') return v ? 'yes' : 'no';
  if (typeof v === 'number') return Number.isFinite(v) ? formatCardNumber(v) : '—';
  if (typeof v === 'string') return v;
  const ci = asCiValue(v);
  if (ci) return formatCi(ci);
  return JSON.stringify(v);
}
