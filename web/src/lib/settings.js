/**
 * User settings (Settings screen): theme ('system' | 'light' | 'dark'), vibration (boolean) and text size
 * ('normal' | 'large' | 'x-large'). Persisted in localStorage; every access is wrapped in try/catch because storage
 * can be unavailable (private mode, blocked site data) — the app then uses defaults.
 */
export const SETTINGS_KEY = 'rop.settings.v1';

export const DEFAULT_SETTINGS = {
  theme: 'system',
  vibration: false,
  textSize: 'normal',
};

const THEMES = ['system', 'light', 'dark'];
const SIZES = ['normal', 'large', 'x-large'];

/** Validate an untrusted parsed value, falling back field by field to defaults. */
export function sanitizeSettings(value) {
  const v = typeof value === 'object' && value !== null ? value : {};
  return {
    theme: THEMES.includes(v.theme) ? v.theme : DEFAULT_SETTINGS.theme,
    vibration: typeof v.vibration === 'boolean' ? v.vibration : DEFAULT_SETTINGS.vibration,
    textSize: SIZES.includes(v.textSize) ? v.textSize : DEFAULT_SETTINGS.textSize,
  };
}

export function safeStorage() {
  try {
    return typeof window !== 'undefined' ? window.localStorage : null;
  } catch {
    return null;
  }
}

export function loadSettings(storage = safeStorage()) {
  try {
    const raw = storage?.getItem(SETTINGS_KEY);
    return raw ? sanitizeSettings(JSON.parse(raw)) : { ...DEFAULT_SETTINGS };
  } catch {
    return { ...DEFAULT_SETTINGS };
  }
}

/** Returns false when the settings could not be stored. */
export function saveSettings(s, storage = safeStorage()) {
  try {
    if (!storage) return false;
    storage.setItem(SETTINGS_KEY, JSON.stringify(s));
    return true;
  } catch {
    return false;
  }
}

export function resolveTheme(theme, prefersDark) {
  if (theme === 'system') return prefersDark ? 'dark' : 'light';
  return theme;
}

/** Apply settings to <html> (data-theme, data-text-size). */
export function applySettingsToDocument(s, doc = document) {
  const prefersDark =
    typeof window !== 'undefined' && typeof window.matchMedia === 'function'
      ? window.matchMedia('(prefers-color-scheme: dark)').matches
      : false;
  const root = doc.documentElement;
  root.dataset.theme = resolveTheme(s.theme, prefersDark);
  root.dataset.textSize = s.textSize;
}
