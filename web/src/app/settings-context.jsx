import { createContext, useCallback, useContext, useEffect, useMemo, useState } from 'react';
import { applySettingsToDocument, loadSettings, saveSettings } from '../lib/settings';

/**
 * Settings shared by the whole app: `{ settings, update(patch), persisted, haptic() }`.
 * `persisted` is false when localStorage refused the last write (settings then last for this visit only).
 * `haptic()` gives a short vibration on tap when the user enabled it and the device supports it.
 */
const SettingsContext = createContext(null);

export function SettingsProvider({ children }) {
  const [settings, setSettings] = useState(() => loadSettings());
  const [persisted, setPersisted] = useState(true);

  useEffect(() => {
    applySettingsToDocument(settings);
    if (settings.theme !== 'system' || typeof window.matchMedia !== 'function') return undefined;
    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    const onChange = () => applySettingsToDocument(settings);
    mq.addEventListener?.('change', onChange);
    return () => mq.removeEventListener?.('change', onChange);
  }, [settings]);

  const update = useCallback((patch) => {
    setSettings((prev) => {
      const next = { ...prev, ...patch };
      setPersisted(saveSettings(next));
      return next;
    });
  }, []);

  const haptic = useCallback(() => {
    if (!settings.vibration) return;
    try {
      if (typeof navigator !== 'undefined' && typeof navigator.vibrate === 'function') navigator.vibrate(10);
    } catch {
      /* vibration is optional */
    }
  }, [settings.vibration]);

  const value = useMemo(() => ({ settings, update, persisted, haptic }), [settings, update, persisted, haptic]);
  return <SettingsContext.Provider value={value}>{children}</SettingsContext.Provider>;
}

export function useSettings() {
  const ctx = useContext(SettingsContext);
  if (!ctx) throw new Error('useSettings must be used inside <SettingsProvider>');
  return ctx;
}
