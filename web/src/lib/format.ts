/** Display formatting. Missing values render as an em dash so nothing is ever invented. */
import { CAMERAS } from '../api/types';

export const MISSING = '—';

export function formatNumber(v: number | null | undefined, digits = 1): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return MISSING;
  return v.toFixed(digits);
}

/** 0.583 -> "58%". */
export function formatPercent(p: number | null | undefined, digits = 0): string {
  if (p === null || p === undefined || !Number.isFinite(p)) return MISSING;
  return `${(p * 100).toFixed(digits)}%`;
}

export function formatVsi(v: number | null | undefined): string {
  return formatNumber(v, 1);
}

export function formatWeeks(w: number | null | undefined): string {
  if (w === null || w === undefined || !Number.isFinite(w)) return MISSING;
  return `${Number.isInteger(w) ? w : w.toFixed(1)} weeks`;
}

export function formatGrams(g: number | null | undefined): string {
  if (g === null || g === undefined || !Number.isFinite(g)) return MISSING;
  return `${Math.round(g)} g`;
}

const dateFmt = new Intl.DateTimeFormat('en-GB', { day: 'numeric', month: 'short', year: 'numeric' });

export function formatDate(iso: string | null | undefined): string {
  if (!iso) return MISSING;
  const t = Date.parse(iso);
  return Number.isFinite(t) ? dateFmt.format(new Date(t)) : MISSING;
}

export function cameraLabel(code: string | null | undefined): string {
  if (!code) return MISSING;
  return CAMERAS.find((c) => c.code === code)?.label ?? code;
}

export function eyeLabel(eye: string): string {
  if (eye === 'OD') return 'Right eye (OD)';
  if (eye === 'OS') return 'Left eye (OS)';
  return 'Eye not recorded';
}

/** Today as yyyy-mm-dd in local time. */
export function todayIso(now: Date = new Date()): string {
  const y = now.getFullYear();
  const m = String(now.getMonth() + 1).padStart(2, '0');
  const d = String(now.getDate()).padStart(2, '0');
  return `${y}-${m}-${d}`;
}

/** "tortuosity_top10" -> "Tortuosity top10"; common acronyms upper-cased. */
export function humanizeKey(key: string): string {
  const ACR = new Set(['auc', 'ece', 'vsi', 'ci', 'od', 'os', 'ood', 'roc', 'pr', 'qwk', 'lodo', 'id', 'onnx', 'gpu', 'mae']);
  const words = key
    .replace(/([a-z0-9])([A-Z])/g, '$1 $2')
    .replace(/[_-]+/g, ' ')
    .trim()
    .split(/\s+/)
    .map((w) => (ACR.has(w.toLowerCase()) ? w.toUpperCase() : w.toLowerCase()));
  if (words.length === 0) return key;
  const [firstWord, ...rest] = words;
  const head = firstWord && firstWord === firstWord.toUpperCase() ? firstWord : `${firstWord?.charAt(0).toUpperCase() ?? ''}${firstWord?.slice(1) ?? ''}`;
  return [head, ...rest].join(' ');
}
