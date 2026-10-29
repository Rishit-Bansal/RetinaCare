import { useEffect, useState } from 'react';

/** Steps shown while a photo is analysed (CLAUDE.md B10 "stepped progress"). */
export const ANALYSIS_STEPS = ['Checking photo', 'Reading vessels', 'Scoring'];

/**
 * Advances through the analysis steps while `active`: one step every `stepMs`, holding on the last step until the
 * request finishes. The API does the whole analysis in one request, so the steps pace the wait; they never claim
 * completion before the response arrives. A new `runKey` (e.g. the photo being analysed) starts again at step 1, so
 * photos analysed one after another each show their own progress.
 */
export function useStagedProgress(active, stepMs = 900, runKey = null) {
  const [step, setStep] = useState(0);
  useEffect(() => {
    setStep(0);
    if (!active) return undefined;
    const timers = ANALYSIS_STEPS.slice(1).map((_, i) => window.setTimeout(() => setStep(i + 1), stepMs * (i + 1)));
    return () => timers.forEach((t) => window.clearTimeout(t));
  }, [active, stepMs, runKey]);
  return step;
}
