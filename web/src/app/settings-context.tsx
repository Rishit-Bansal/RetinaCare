import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from 'react';
import { applySettingsToDocument, loadSettings, saveSettings, type Settings } from '../lib/settings';

interface SettingsContextValue {
  settings: Settings;
  update: (patch: Partial<Settings>) => void;
  /** False when localStorage refused the last write (settings then last for this visit only). */
  persisted: boolean;
  /** Short vibration on tap when the user enabled it and the device supports it. */
  haptic: () => void;
}

const SettingsContext = createContext<SettingsContextValue | null>(null);

export function SettingsProvider({ children }: { children: ReactNode }) {
  const [settings, setSettings] = useState<Settings>(() => loadSettings());
  const [persisted, setPersisted] = useState(true);

  useEffect(() => {
    applySettingsToDocument(settings);
    if (settings.theme !== 'system' || typeof window.matchMedia !== 'function') return;
    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    const onChange = () => applySettingsToDocument(settings);
    mq.addEventListener?.('change', onChange);
    return () => mq.removeEventListener?.('change', onChange);
  }, [settings]);

  const update = useCallback((patch: Partial<Settings>) => {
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

// eslint-disable-next-line react-refresh/only-export-components
export function useSettings(): SettingsContextValue {
  const ctx = useContext(SettingsContext);
  if (!ctx) throw new Error('useSettings must be used inside <SettingsProvider>');
  return ctx;
}
