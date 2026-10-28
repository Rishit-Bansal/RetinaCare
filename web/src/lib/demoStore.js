/**
 * Tiny external store for the global "Demo mode — not trained" banner. Any API response that carries
 * `modelVersion: "STUB"` (anywhere in its top level or nested results) or `demoMode: true` switches demo mode on.
 * The health check can also set it. Read it with `useDemoSignal()` (useSyncExternalStore).
 */
import { useSyncExternalStore } from 'react';

let demoSeen = false;
const listeners = new Set();

function emit() {
  listeners.forEach((l) => l());
}

export function setDemoSignal(on) {
  if (on && !demoSeen) {
    demoSeen = true;
    emit();
  }
}

export function resetDemoSignal() {
  demoSeen = false;
  emit();
}

/** Look for stub markers in a JSON value (bounded depth so big payloads stay cheap). */
export function hasDemoMarker(value, depth = 0) {
  if (depth > 5 || value === null || typeof value !== 'object') return false;
  if (Array.isArray(value)) return value.slice(0, 50).some((v) => hasDemoMarker(v, depth + 1));
  if (value.demoMode === true) return true;
  for (const key of ['modelVersion', 'model_version']) {
    const v = value[key];
    if (typeof v === 'string' && v.trim().toUpperCase() === 'STUB') return true;
  }
  if (value.mode === 'stub') return true;
  return Object.values(value).some((v) => typeof v === 'object' && hasDemoMarker(v, depth + 1));
}

export function reportDemoSignal(json) {
  if (hasDemoMarker(json)) setDemoSignal(true);
}

function subscribe(cb) {
  listeners.add(cb);
  return () => listeners.delete(cb);
}

export function useDemoSignal() {
  return useSyncExternalStore(
    subscribe,
    () => demoSeen,
    () => demoSeen,
  );
}
