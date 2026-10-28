import { useRef } from 'react';
import { useSettings } from '../app/settings-context';

/**
 * Segmented control: a row of buttons where exactly one is chosen (ARIA radio group pattern).
 * Click/tap or Space/Enter chooses; arrow keys (and Home/End) move to the next enabled option and choose it.
 *
 * options: [{ value, label, ariaLabel?, disabled?, note? }] — `note` is extra text for screen readers only.
 */
export function Segmented({ label, options, value, onChange, disabled = false, className, itemClassName }) {
  const { haptic } = useSettings();
  const refs = useRef([]);
  const enabled = options.map((o, i) => (!disabled && !o.disabled ? i : -1)).filter((i) => i >= 0);

  const choose = (index) => {
    const o = options[index];
    if (!o || o.disabled || disabled) return;
    if (o.value !== value) {
      haptic();
      onChange(o.value);
    }
    refs.current[index]?.focus();
  };

  const onKeyDown = (e, index) => {
    if (enabled.length === 0) return;
    const pos = enabled.indexOf(index);
    let next = null;
    if (e.key === 'ArrowRight' || e.key === 'ArrowDown') next = enabled[(pos + 1) % enabled.length];
    else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') next = enabled[(pos - 1 + enabled.length) % enabled.length];
    else if (e.key === 'Home') next = enabled[0];
    else if (e.key === 'End') next = enabled[enabled.length - 1];
    if (next === null || next === undefined) return;
    e.preventDefault();
    choose(next);
  };

  // One tab stop: the chosen option (or the first enabled one).
  const selectedIndex = options.findIndex((o) => o.value === value);
  const tabStop = enabled.includes(selectedIndex) ? selectedIndex : enabled[0];

  return (
    <div role="radiogroup" aria-label={label} className={['segmented', className].filter(Boolean).join(' ')}>
      {options.map((o, i) => {
        const checked = o.value === value;
        return (
          <button
            key={o.value}
            ref={(el) => {
              refs.current[i] = el;
            }}
            type="button"
            role="radio"
            aria-checked={checked}
            aria-label={o.ariaLabel}
            disabled={disabled || o.disabled}
            tabIndex={i === tabStop ? 0 : -1}
            className={['segmented-item', itemClassName].filter(Boolean).join(' ')}
            onClick={() => choose(i)}
            onKeyDown={(e) => onKeyDown(e, i)}
          >
            {o.label}
            {o.note && <span className="sr-only">{o.note}</span>}
          </button>
        );
      })}
    </div>
  );
}
