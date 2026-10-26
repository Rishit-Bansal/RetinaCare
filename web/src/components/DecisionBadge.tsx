import { m } from 'framer-motion';
import type { DecisionCode } from '../api/types';
import { decisionMeta, STATUS_CLASSES } from '../lib/decision';
import { useMotionSafe } from '../lib/motion';

export interface DecisionBadgeProps {
  code: DecisionCode;
  size?: 'sm' | 'lg';
  /** Show the "what to do next" line (large badge only). */
  showAdvice?: boolean;
  /** Animate in after the rest of the result (seconds of delay). */
  appearDelay?: number;
  className?: string;
}

/**
 * Decision badge: status colour + icon + words, never colour alone. Words use the main text colour on a soft
 * tint (AA contrast); the status colour is carried by the border and the icon.
 */
export function DecisionBadge({ code, size = 'sm', showAdvice = false, appearDelay, className }: DecisionBadgeProps) {
  const meta = decisionMeta(code);
  const cls = STATUS_CLASSES[meta.status];
  const Icon = meta.icon;
  const { t } = useMotionSafe();
  const animated = appearDelay !== undefined;

  if (size === 'sm') {
    return (
      <span
        className={`inline-flex min-h-[2rem] items-center gap-2 rounded-full border-2 px-3 py-1 text-sm font-semibold text-ink ${cls.soft} ${cls.border} ${className ?? ''}`}
        data-status={meta.status}
        data-decision={code}
      >
        <Icon aria-hidden="true" className={`h-4 w-4 shrink-0 ${cls.icon}`} strokeWidth={2.5} />
        <span>{meta.title}</span>
      </span>
    );
  }

  return (
    <m.div
      initial={animated ? { opacity: 0, scale: 0.96 } : false}
      animate={{ opacity: 1, scale: 1 }}
      transition={t({ type: 'spring', duration: 0.4, bounce: 0.2, delay: appearDelay ?? 0 })}
      className={`flex items-start gap-4 rounded-card border-2 p-4 ${cls.soft} ${cls.border} ${className ?? ''}`}
      data-status={meta.status}
      data-decision={code}
      data-testid="decision-badge"
    >
      <Icon aria-hidden="true" className={`mt-0.5 h-8 w-8 shrink-0 ${cls.icon}`} strokeWidth={2.5} />
      <div>
        <p className="text-xl font-bold text-ink">{meta.title}</p>
        {showAdvice && <p className="mt-1 text-base text-ink">{meta.advice}</p>}
      </div>
    </m.div>
  );
}
