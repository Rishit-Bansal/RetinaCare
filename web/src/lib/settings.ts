/**
 * User settings (Settings screen): theme, vibration, text size. Persisted in localStorage; every access is wrapped
 * in try/catch because storage can be unavailable (private mode, blocked site data) — the app then uses defaults.
 */
export type ThemeSetting = 'system' | 'light' | 'dark';
export type TextSize = 'normal' | 'large' | 'x-large';

export interface Settings {
  theme: ThemeSetting;
  vibration: boolean;
  textSize: TextSize;
}

export const SETTINGS_KEY = 'rop.settings.v1';

export const DEFAULT_SETTINGS: Settings = {
  theme: 'system',
  vibration: false,
  textSize: 'normal',
};

const THEMES: readonly ThemeSetting[] = ['system', 'light', 'dark'];
const SIZES: readonly TextSize[] = ['normal', 'large', 'x-large'];

/** Validate an untrusted parsed value, falling back field by field to defaults. */
export function sanitizeSettings(value: unknown): Settings {
  const v = (typeof value === 'object' && value !== null ? value : {}) as Partial<Record<keyof Settings, unknown>>;
  return {
    theme: THEMES.includes(v.theme as ThemeSetting) ? (v.theme as ThemeSetting) : DEFAULT_SETTINGS.theme,
    vibration: typeof v.vibration === 'boolean' ? v.vibration : DEFAULT_SETTINGS.vibration,
    textSize: SIZES.includes(v.textSize as TextSize) ? (v.textSize as TextSize) : DEFAULT_SETTINGS.textSize,
  };
}

export function loadSettings(storage: Pick<Storage, 'getItem'> | null = safeStorage()): Settings {
  try {
    const raw = storage?.getItem(SETTINGS_KEY);
    return raw ? sanitizeSettings(JSON.parse(raw)) : { ...DEFAULT_SETTINGS };
  } catch {
    return { ...DEFAULT_SETTINGS };
  }
}

/** Returns false when the settings could not be stored. */
export function saveSettings(s: Settings, storage: Pick<Storage, 'setItem'> | null = safeStorage()): boolean {
  try {
    if (!storage) return false;
    storage.setItem(SETTINGS_KEY, JSON.stringify(s));
    return true;
  } catch {
    return false;
  }
}

export function safeStorage(): Storage | null {
  try {
    return typeof window !== 'undefined' ? window.localStorage : null;
  } catch {
    return null;
  }
}

export function resolveTheme(theme: ThemeSetting, prefersDark: boolean): 'light' | 'dark' {
  if (theme === 'system') return prefersDark ? 'dark' : 'light';
  return theme;
}

/** Apply settings to <html> (data-theme, data-text-size). */
export function applySettingsToDocument(s: Settings, doc: Document = document): void {
  const prefersDark =
    typeof window !== 'undefined' && typeof window.matchMedia === 'function'
      ? window.matchMedia('(prefers-color-scheme: dark)').matches
      : false;
  const root = doc.documentElement;
  root.dataset.theme = resolveTheme(s.theme, prefersDark);
  root.dataset.textSize = s.textSize;
}
