import { describe, expect, it } from 'vitest';
import {
  applySettingsToDocument,
  DEFAULT_SETTINGS,
  loadSettings,
  resolveTheme,
  sanitizeSettings,
  saveSettings,
  SETTINGS_KEY,
} from './settings';

function memoryStorage(initial: Record<string, string> = {}) {
  const data = new Map(Object.entries(initial));
  return {
    getItem: (k: string) => data.get(k) ?? null,
    setItem: (k: string, v: string) => void data.set(k, v),
    data,
  };
}

const throwing = {
  getItem: () => {
    throw new Error('SecurityError');
  },
  setItem: () => {
    throw new Error('QuotaExceededError');
  },
};

describe('settings persistence', () => {
  it('round-trips through storage', () => {
    const s = memoryStorage();
    const next = { theme: 'dark', vibration: true, textSize: 'x-large' } as const;
    expect(saveSettings(next, s)).toBe(true);
    expect(JSON.parse(s.data.get(SETTINGS_KEY) ?? '{}')).toEqual(next);
    expect(loadSettings(s)).toEqual(next);
  });

  it('uses defaults when nothing is stored, the JSON is broken, or storage throws', () => {
    expect(loadSettings(memoryStorage())).toEqual(DEFAULT_SETTINGS);
    expect(loadSettings(memoryStorage({ [SETTINGS_KEY]: '{not json' }))).toEqual(DEFAULT_SETTINGS);
    expect(loadSettings(throwing)).toEqual(DEFAULT_SETTINGS);
    expect(loadSettings(null)).toEqual(DEFAULT_SETTINGS);
  });

  it('reports failure (no throw) when storage refuses writes', () => {
    expect(saveSettings(DEFAULT_SETTINGS, throwing)).toBe(false);
    expect(saveSettings(DEFAULT_SETTINGS, null)).toBe(false);
  });

  it('sanitises unknown values field by field', () => {
    expect(sanitizeSettings({ theme: 'neon', vibration: 'yes', textSize: 'large' })).toEqual({
      theme: 'system',
      vibration: false,
      textSize: 'large',
    });
    expect(sanitizeSettings(null)).toEqual(DEFAULT_SETTINGS);
  });

  it('defaults: system theme, vibration off, normal text', () => {
    expect(DEFAULT_SETTINGS).toEqual({ theme: 'system', vibration: false, textSize: 'normal' });
  });

  it('resolves the system theme from the OS preference', () => {
    expect(resolveTheme('system', true)).toBe('dark');
    expect(resolveTheme('system', false)).toBe('light');
    expect(resolveTheme('light', true)).toBe('light');
    expect(resolveTheme('dark', false)).toBe('dark');
  });

  it('applies theme and text size to <html>', () => {
    applySettingsToDocument({ theme: 'dark', vibration: false, textSize: 'large' });
    expect(document.documentElement.dataset.theme).toBe('dark');
    expect(document.documentElement.dataset.textSize).toBe('large');
    applySettingsToDocument(DEFAULT_SETTINGS);
    expect(document.documentElement.dataset.theme).toBe('light'); // matchMedia stub: not dark
  });
});
