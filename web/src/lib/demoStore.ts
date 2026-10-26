/**
 * Tiny external store for the global "Demo mode — not trained" banner. Any API response that carries
 * `modelVersion: "STUB"` (anywhere in its top level or nested results) or `demoMode: true` switches demo mode on.
 * The health check can also set it. Read it with `useDemoSignal()` (useSyncExternalStore).
 */
import { useSyncExternalStore } from 'react';

let demoSeen = false;
const listeners = new Set<() => void>();

function emit(): void {
  for (const l of listeners) l();
}

export function setDemoSignal(on: boolean): void {
  if (on && !demoSeen) {
    demoSeen = true;
    emit();
  }
}

export function resetDemoSignal(): void {
  demoSeen = false;
  emit();
}

/** Look for stub markers in a JSON value (bounded depth so big payloads stay cheap). */
export function hasDemoMarker(value: unknown, depth = 0): boolean {
  if (depth > 5 || value === null || typeof value !== 'object') return false;
  if (Array.isArray(value)) return value.slice(0, 50).some((v) => hasDemoMarker(v, depth + 1));
  const rec = value as Record<string, unknown>;
  if (rec.demoMode === true) return true;
  for (const key of ['modelVersion', 'model_version']) {
    const v = rec[key];
    if (typeof v === 'string' && v.trim().toUpperCase() === 'STUB') return true;
  }
  if (rec.mode === 'stub') return true;
  return Object.values(rec).some((v) => typeof v === 'object' && hasDemoMarker(v, depth + 1));
}

export function reportDemoSignal(json: unknown): void {
  if (hasDemoMarker(json)) setDemoSignal(true);
}

function subscribe(cb: () => void): () => void {
  listeners.add(cb);
  return () => listeners.delete(cb);
}

export function useDemoSignal(): boolean {
  return useSyncExternalStore(
    subscribe,
    () => demoSeen,
    () => demoSeen,
  );
}
