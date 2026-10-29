import { decisionMeta, toneClass } from '../lib/decision';

/**
 * Decision badge: status colour + icon + words, never colour alone. Words use the main text colour; the status
 * colour is carried by the border accent and the icon, on a soft tint.
 *
 * size 'sm' (pill, used in lists and tables) or 'lg' (block with the "what to do next" line when `showAdvice`).
 * `appearDelay` (seconds): the large badge fades in briefly after the rest of the result (no movement; off under
 * prefers-reduced-motion).
 */
export function DecisionBadge({ code, size = 'sm', showAdvice = false, appearDelay, className }) {
  const meta = decisionMeta(code);
  const Icon = meta.icon;
  const tone = toneClass(meta.status);

  if (size === 'sm') {
    return (
      <span className={['badge', tone, className].filter(Boolean).join(' ')} data-status={meta.status} data-decision={code}>
        <Icon className="icon-sm tone-icon" strokeWidth={2.5} />
        <span>{meta.title}</span>
      </span>
    );
  }

  const animated = appearDelay !== undefined;
  return (
    <div
      className={['badge-lg', 'decision-block', tone, animated && 'fade-in-late', className].filter(Boolean).join(' ')}
      style={animated ? { '--appear-delay': `${appearDelay}s` } : undefined}
      data-status={meta.status}
      data-decision={code}
      data-testid="decision-badge"
    >
      <Icon className="icon-md tone-icon decision-block-icon" strokeWidth={2.25} />
      <div className="decision-block-text">
        <p className="badge-lg-title">{meta.title}</p>
        {showAdvice && <p className="badge-lg-advice">{meta.advice}</p>}
      </div>
    </div>
  );
}
