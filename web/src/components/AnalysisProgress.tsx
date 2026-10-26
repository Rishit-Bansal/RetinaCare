import { Check, Loader2 } from 'lucide-react';
import { m } from 'framer-motion';
import { ANALYSIS_STEPS } from '../lib/progress';
import { useMotionSafe } from '../lib/motion';

/** Stepped progress "Checking photo → Reading vessels → Scoring", announced via aria-live. */
export function AnalysisProgress({ step, title = 'Analysing photos' }: { step: number; title?: string }) {
  const { t } = useMotionSafe();
  const current = ANALYSIS_STEPS[Math.min(step, ANALYSIS_STEPS.length - 1)];
  return (
    <div className="card p-4 sm:p-6" data-testid="analysis-progress">
      <p className="font-semibold text-ink">{title}</p>
      <p className="sr-only" role="status" aria-live="polite">
        Step {Math.min(step, ANALYSIS_STEPS.length - 1) + 1} of {ANALYSIS_STEPS.length}: {current}
      </p>
      <ol className="mt-4 flex flex-col gap-3 sm:flex-row sm:items-center sm:gap-2" aria-hidden="true">
        {ANALYSIS_STEPS.map((label, i) => {
          const done = i < step;
          const active = i === step;
          return (
            <li key={label} className="flex items-center gap-2 sm:flex-1">
              <m.span
                initial={false}
                animate={{ scale: active ? 1.08 : 1 }}
                transition={t({ type: 'spring', duration: 0.3, bounce: 0.3 })}
                className={`inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-full border-2 ${
                  done
                    ? 'border-primary bg-primary text-on-primary'
                    : active
                      ? 'border-primary bg-primary-soft text-ink'
                      : 'border-line-strong bg-surface text-muted'
                }`}
              >
                {done ? (
                  <Check className="h-4 w-4" strokeWidth={3} />
                ) : active ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <span className="text-sm font-semibold">{i + 1}</span>
                )}
              </m.span>
              <span className={`text-base ${active ? 'font-semibold text-ink' : done ? 'text-ink' : 'text-muted'}`}>
                {label}
              </span>
              {i < ANALYSIS_STEPS.length - 1 && <span className="hidden h-0.5 flex-1 bg-line sm:block" />}
            </li>
          );
        })}
      </ol>
    </div>
  );
}
