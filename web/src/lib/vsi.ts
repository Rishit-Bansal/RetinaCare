/**
 * Vascular Severity Index helpers (CLAUDE.md B5.1): VSI = 1 + 4 * expected_rank, expected_rank in [0, 2].
 *
 * Zone boundaries are definitional, not tuned numbers: expected rank 0 (normal) maps to VSI 1, rank 1 (pre-plus)
 * to VSI 5 and rank 2 (plus) to VSI 9. A VSI is placed in the zone of the nearest grade, so the zones split at the
 * half-way ranks 0.5 and 1.5, i.e. VSI 1 + 4 * 0.5 = 3 and 1 + 4 * 1.5 = 7.
 * Referral decisions come from the backend policy (policy.json), never from these zones.
 */
import type { Status } from './decision';

export const VSI_MIN = 1;
export const VSI_MAX = 9;

export type ZoneKey = 'normal' | 'preplus' | 'plus';

export interface VsiZone {
  key: ZoneKey;
  label: string;
  from: number;
  to: number;
  status: Status;
}

export const VSI_ZONES: readonly VsiZone[] = [
  { key: 'normal', label: 'Normal', from: 1, to: 3, status: 'ok' },
  { key: 'preplus', label: 'Pre-plus', from: 3, to: 7, status: 'warn' },
  { key: 'plus', label: 'Plus', from: 7, to: 9, status: 'danger' },
];

export function clampVsi(v: number): number {
  return Math.min(VSI_MAX, Math.max(VSI_MIN, v));
}

/** Zone for a VSI value: [1, 3) normal, [3, 7) pre-plus, [7, 9] plus (values outside 1-9 are clamped). */
export function vsiZone(v: number): VsiZone {
  const c = clampVsi(v);
  if (c < 3) return VSI_ZONES[0] as VsiZone;
  if (c < 7) return VSI_ZONES[1] as VsiZone;
  return VSI_ZONES[2] as VsiZone;
}

/** Fraction along the 1-9 scale (0 at 1, 1 at 9). */
export function vsiFraction(v: number): number {
  return (clampVsi(v) - VSI_MIN) / (VSI_MAX - VSI_MIN);
}
