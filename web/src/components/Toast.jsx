import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react';
import { CheckCircle, X } from './Icons';

const ToastContext = createContext({ notify: () => undefined });
const TOAST_MS = 5000;

/**
 * Small confirmation toasts ("Photo replaced"), announced politely to screen readers and closed after 5 seconds
 * or with the Dismiss button. `useToast().notify(title, description?)` shows one.
 */
export function ToastProvider({ children }) {
  const [items, setItems] = useState([]);
  const nextId = useRef(1);
  const timers = useRef(new Map());

  const dismiss = useCallback((id) => {
    clearTimeout(timers.current.get(id));
    timers.current.delete(id);
    setItems((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const paused = useRef(false);
  const start = useCallback((id) => timers.current.set(id, setTimeout(() => dismiss(id), TOAST_MS)), [dismiss]);

  const notify = useCallback(
    (title, description) => {
      const id = nextId.current++;
      setItems((prev) => [...prev.slice(-2), { id, title, description }]);
      if (paused.current) timers.current.set(id, undefined);
      else start(id);
    },
    [start],
  );

  // While the pointer or keyboard focus is inside the toast region nothing closes by itself; leaving restarts the timers.
  const pause = useCallback(() => {
    paused.current = true;
    timers.current.forEach((t, id) => {
      clearTimeout(t);
      timers.current.set(id, undefined);
    });
  }, []);
  const resume = useCallback(
    (e) => {
      const region = e?.currentTarget;
      if (e?.relatedTarget instanceof Node && region?.contains(e.relatedTarget)) return; // moved within the region
      if (e?.type === 'mouseleave' && region?.contains(document.activeElement)) return; // keyboard focus still inside
      if (e?.type === 'blur' && region?.matches(':hover')) return; // pointer still over it
      paused.current = false;
      [...timers.current.keys()].forEach((id) => start(id));
    },
    [start],
  );

  useEffect(() => {
    const pending = timers.current;
    return () => pending.forEach((t) => clearTimeout(t));
  }, []);

  const value = useMemo(() => ({ notify }), [notify]);

  return (
    <ToastContext.Provider value={value}>
      {children}
      <div
        className="toast-region"
        role="region"
        aria-label="Notifications"
        aria-live="polite"
        onMouseEnter={pause}
        onMouseLeave={resume}
        onFocus={pause}
        onBlur={resume}
      >
        {items.map((t) => (
          <div key={t.id} className="card toast tone-ok">
            <CheckCircle className="icon tone-icon" strokeWidth={2.5} />
            <div className="toast-body">
              <p className="strong">{t.title}</p>
              {t.description && <p className="text-sm muted">{t.description}</p>}
            </div>
            <button type="button" aria-label="Dismiss" className="icon-button" onClick={() => dismiss(t.id)}>
              <X className="icon" />
            </button>
          </div>
        ))}
      </div>
    </ToastContext.Provider>
  );
}

export function useToast() {
  return useContext(ToastContext);
}
