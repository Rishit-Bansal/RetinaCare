/** Display formatting. Missing values render as an em dash so nothing is ever invented. */
import { CAMERAS } from '../api/constants';

export const MISSING = '—';

const isNumber = (v) => typeof v === 'number' && Number.isFinite(v);

export function formatNumber(v, digits = 1) {
  return isNumber(v) ? v.toFixed(digits) : MISSING;
}

/** 0.583 -> "58%". */
export function formatPercent(p, digits = 0) {
  return isNumber(p) ? `${(p * 100).toFixed(digits)}%` : MISSING;
}

export function formatVsi(v) {
  return formatNumber(v, 1);
}

export function formatWeeks(w) {
  if (!isNumber(w)) return MISSING;
  return `${Number.isInteger(w) ? w : w.toFixed(1)} weeks`;
}

export function formatGrams(g) {
  return isNumber(g) ? `${Math.round(g)} g` : MISSING;
}

// Fixed month names: browsers and Node versions disagree on short month names ("Sep" vs "Sept").
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

/** "1 Sep 2026" in the viewer's local time zone. */
export function formatDate(iso) {
  if (!iso) return MISSING;
  const t = Date.parse(iso);
  if (!Number.isFinite(t)) return MISSING;
  const d = new Date(t);
  return `${d.getDate()} ${MONTHS[d.getMonth()]} ${d.getFullYear()}`;
}

/**
 * True for the API's date-only convention: a visit date sent as yyyy-mm-dd is stored at 12:00 UTC, so its time of
 * day carries no information and must not be shown (it would read as e.g. "17:30" in India).
 */
export function isDateOnly(iso) {
  return typeof iso === 'string' && /T12:00:00(\.0+)?Z$/.test(iso);
}

/** "6 Oct 2026, 09:00" in the viewer's local time; just the date for date-only visits (see isDateOnly). */
export function formatDateTime(iso) {
  const day = formatDate(iso);
  if (day === MISSING || isDateOnly(iso) || !/T\d{2}:\d{2}/.test(iso)) return day;
  const d = new Date(iso);
  return `${day}, ${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`;
}

export function cameraLabel(code) {
  if (!code) return MISSING;
  return CAMERAS.find((c) => c.code === code)?.label ?? code;
}

export function eyeLabel(eye) {
  if (eye === 'OD') return 'Right eye (OD)';
  if (eye === 'OS') return 'Left eye (OS)';
  return 'Eye not recorded';
}

/** Today as yyyy-mm-dd in local time. */
export function todayIso(now = new Date()) {
  const y = now.getFullYear();
  const m = String(now.getMonth() + 1).padStart(2, '0');
  const d = String(now.getDate()).padStart(2, '0');
  return `${y}-${m}-${d}`;
}

const ACRONYMS = new Set(['auc', 'ece', 'vsi', 'ci', 'od', 'os', 'ood', 'roc', 'pr', 'qwk', 'lodo', 'id', 'onnx', 'gpu', 'mae']);

/** "tortuosity_top10" -> "Tortuosity top10"; common acronyms upper-cased. */
export function humanizeKey(key) {
  const words = key
    .replace(/([a-z0-9])([A-Z])/g, '$1 $2')
    .replace(/[_-]+/g, ' ')
    .trim()
    .split(/\s+/)
    .filter(Boolean)
    .map((w) => (ACRONYMS.has(w.toLowerCase()) ? w.toUpperCase() : w.toLowerCase()));
  if (words.length === 0) return key;
  const [head, ...rest] = words;
  const first = head === head.toUpperCase() ? head : head.charAt(0).toUpperCase() + head.slice(1);
  return [first, ...rest].join(' ');
}
