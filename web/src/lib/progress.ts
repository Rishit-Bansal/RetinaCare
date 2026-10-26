import { useEffect, useState } from 'react';

/** Steps shown while a photo is analysed (CLAUDE.md B10 "stepped progress"). */
export const ANALYSIS_STEPS = ['Checking photo', 'Reading vessels', 'Scoring'] as const;
export type AnalysisStep = (typeof ANALYSIS_STEPS)[number];

/**
 * Advances through the analysis steps while `active`: one step every `stepMs`, holding on the last step until the
 * request finishes. The API does the whole analysis in one request, so the steps pace the wait; they never claim
 * completion before the response arrives.
 */
export function useStagedProgress(active: boolean, stepMs = 900): number {
  const [step, setStep] = useState(0);
  useEffect(() => {
    setStep(0);
    if (!active) return;
    const timers = ANALYSIS_STEPS.slice(1).map((_, i) => window.setTimeout(() => setStep(i + 1), stepMs * (i + 1)));
    return () => timers.forEach((t) => window.clearTimeout(t));
  }, [active, stepMs]);
  return step;
}
