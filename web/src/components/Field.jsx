import { cloneElement, isValidElement, useId } from 'react';

/**
 * Labelled form field: wires the label, hint and error to the single control passed as `children`
 * (htmlFor / aria-describedby / aria-invalid).
 */
export function Field({ label, hint, error, optional, children }) {
  const id = useId();
  const hintId = `${id}-hint`;
  const errorId = `${id}-error`;
  const describedBy = [hint ? hintId : null, error ? errorId : null].filter(Boolean).join(' ') || undefined;
  const control = isValidElement(children)
    ? cloneElement(children, { id, 'aria-describedby': describedBy, 'aria-invalid': error ? true : undefined })
    : children;
  return (
    <div>
      <label htmlFor={id} className="field-label">
        {label}
        {optional && <span className="field-optional">(optional)</span>}
      </label>
      {control}
      {hint && (
        <p id={hintId} className="field-hint">
          {hint}
        </p>
      )}
      {error && (
        <p id={errorId} className="field-error">
          {error}
        </p>
      )}
    </div>
  );
}
