import { useEffect, useId, useRef } from 'react';
import { X } from './Icons';
import { RegisterBabyForm } from './RegisterBabyForm';

/**
 * "Register baby" as a modal built on the native <dialog> element (focus trap, Escape and focus return come from
 * the browser). The form is mounted only while open, so it starts empty each time. `onRegistered(patient)` runs
 * after the API created the record; the caller decides where to go next.
 */
export function RegisterBabyDialog({ open, onClose, onRegistered }) {
  const ref = useRef(null);
  const titleId = useId();

  useEffect(() => {
    const dialog = ref.current;
    if (!dialog) return;
    if (open && !dialog.open) {
      if (typeof dialog.showModal === 'function') dialog.showModal();
      else dialog.setAttribute('open', '');
    } else if (!open && dialog.open) {
      if (typeof dialog.close === 'function') dialog.close();
      else dialog.removeAttribute('open');
    }
  }, [open]);

  return (
    <dialog
      ref={ref}
      className="dialog card register-dialog"
      aria-labelledby={titleId}
      onCancel={(e) => {
        e.preventDefault();
        onClose();
      }}
    >
      {open && (
        <>
          <div className="register-dialog-head">
            <h2 id={titleId} className="dialog-title">
              Register baby
            </h2>
            <button type="button" className="icon-button" onClick={onClose} aria-label="Close">
              <X className="icon" />
            </button>
          </div>
          <p className="muted text-sm mt-1">Add a baby to the registry. You can start a screening straight after.</p>
          <div className="mt-3">
            <RegisterBabyForm focusOnMount onCancel={onClose} onRegistered={onRegistered} />
          </div>
        </>
      )}
    </dialog>
  );
}
