import { useId, useState } from 'react';
import { ChevronDown } from './Icons';

/**
 * Show/hide section: a button with aria-expanded; the content is rendered only while open.
 * Uncontrolled by default; pass `open` + `onOpenChange` to control it from the parent.
 */
export function Disclosure({ title, icon, open: openProp, onOpenChange, className, triggerClassName, contentClassName, contentTestId, children }) {
  const [openState, setOpenState] = useState(false);
  const open = openProp ?? openState;
  const id = useId();
  const toggle = () => {
    if (openProp === undefined) setOpenState(!open);
    onOpenChange?.(!open);
  };
  return (
    <div className={className}>
      <button
        type="button"
        className={['disclosure-trigger', triggerClassName].filter(Boolean).join(' ')}
        aria-expanded={open}
        aria-controls={open ? id : undefined}
        onClick={toggle}
      >
        <span className="disclosure-title">
          {icon}
          {title}
        </span>
        <ChevronDown className={`icon disclosure-chevron${open ? ' is-open' : ''}`} />
      </button>
      {open && (
        <div id={id} className={contentClassName} data-testid={contentTestId}>
          {children}
        </div>
      )}
    </div>
  );
}
