import { useEffect, useState } from 'react';

/** Steps shown while a photo is analysed (CLAUDE.md B10 "stepped progress"). */
export const ANALYSIS_STEPS = ['Checking photo', 'Reading vessels', 'Scoring'];

/**
 * Advances through the analysis steps while `active`: one step every `stepMs`, holding on the last step until the
 * request finishes. The API does the whole analysis in one request, so the steps pace the wait; they never claim
 * completion before the response arrives.
 */
export function useStagedProgress(active, stepMs = 900) {
  const [step, setStep] = useState(0);
  useEffect(() => {
    setStep(0);
    if (!active) return undefined;
    const timers = ANALYSIS_STEPS.slice(1).map((_, i) => window.setTimeout(() => setStep(i + 1), stepMs * (i + 1)));
    return () => timers.forEach((t) => window.clearTimeout(t));
  }, [active, stepMs]);
  return step;
}
