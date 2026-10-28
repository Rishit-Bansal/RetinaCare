import { ANALYSIS_STEPS } from '../lib/progress';
import { Check, Loader } from './Icons';

/** Stepped progress "Checking photo → Reading vessels → Scoring", announced via aria-live. */
export function AnalysisProgress({ step, title = 'Analysing photos' }) {
  const index = Math.min(step, ANALYSIS_STEPS.length - 1);
  return (
    <div className="card card-pad" data-testid="analysis-progress">
      <p className="strong">{title}</p>
      <p className="sr-only" role="status" aria-live="polite">
        Step {index + 1} of {ANALYSIS_STEPS.length}: {ANALYSIS_STEPS[index]}
      </p>
      <ol className="progress-steps" aria-hidden="true">
        {ANALYSIS_STEPS.map((label, i) => {
          const state = i < step ? 'is-done' : i === step ? 'is-active' : 'is-todo';
          return (
            <li key={label} className={`progress-step ${state}`}>
              <span className="progress-dot">
                {state === 'is-done' ? (
                  <Check className="icon-sm" strokeWidth={3} />
                ) : state === 'is-active' ? (
                  <Loader className="icon-sm spin" />
                ) : (
                  <span className="text-sm strong">{i + 1}</span>
                )}
              </span>
              <span className="progress-label">{label}</span>
              {i < ANALYSIS_STEPS.length - 1 && <span className="progress-line" />}
            </li>
          );
        })}
      </ol>
    </div>
  );
}
