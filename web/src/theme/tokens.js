/**
 * Design tokens (single source of truth; mirrored as CSS custom properties in src/styles/index.css and
 * checked against that file by src/theme/tokens.test.js).
 *
 * RetinaCare palette (CLAUDE.md B10, changed on 2026-10-29 at the project owner's request): deep medical blue
 * primary, muted teal secondary, cool off-white background, restrained green / amber / red status colours.
 * The remaining dark tokens (muted/ok/warn/danger) and the helper tokens (surface-2, soft tints, lines,
 * on-primary, focus) were chosen so that every pair listed in TEXT_PAIRS / UI_PAIRS meets WCAG 2.1 AA
 * (verified by src/theme/tokens.test.js with the maths in src/lib/contrast.js).
 *
 * Usage rules that keep the UI AA-compliant:
 * - Body text is always `text` or `muted`; links and quiet buttons may use `primary`; error text uses `danger`.
 * - `ok` and `warn` are NEVER used as text colours: they colour icons, borders and gauge zones (non-text, >= 3:1),
 *   always next to words in `text`.
 */
export const TOKENS = {
  light: {
    bg: '#F3F5F8',
    surface: '#FFFFFF',
    text: '#1B2733',
    muted: '#53606F',
    primary: '#1D4F86',
    ok: '#2E7D4F',
    warn: '#B26A00',
    danger: '#B42318',
    'surface-2': '#F7F9FB',
    'on-primary': '#FFFFFF',
    'primary-soft': '#E8EFF7',
    line: '#DCE2E9',
    'line-strong': '#7A8695',
    'ok-soft': '#EAF5EE',
    'warn-soft': '#FDF4E3',
    'danger-soft': '#FCEDEB',
    focus: '#1D4F86',
    secondary: '#2A7472',
    'secondary-soft': '#E6F2F1',
  },
  dark: {
    bg: '#0E141B',
    surface: '#151D26',
    text: '#E3E8EE',
    primary: '#86B9EC',
    muted: '#9EABBA',
    ok: '#5BC48A',
    warn: '#E9B04F',
    danger: '#F08A80',
    'surface-2': '#1B2530',
    'on-primary': '#0B1A2A',
    'primary-soft': '#16283C',
    line: '#263241',
    'line-strong': '#6E7D8E',
    'ok-soft': '#13271C',
    'warn-soft': '#2A2213',
    'danger-soft': '#2E1A1A',
    focus: '#8CC0F0',
    secondary: '#64BDB6',
    'secondary-soft': '#12292A',
  },
};

/** Backgrounds that text or icons can sit on. */
export const BACKGROUNDS = ['bg', 'surface', 'surface-2', 'primary-soft', 'ok-soft', 'warn-soft', 'danger-soft'];

/** Text / background pairs used in the UI: WCAG AA normal text needs >= 4.5:1. */
export const TEXT_PAIRS = [
  ...BACKGROUNDS.map((b) => ['text', b]),
  ...BACKGROUNDS.map((b) => ['muted', b]),
  ['primary', 'bg'],
  ['primary', 'surface'],
  ['primary', 'surface-2'],
  ['primary', 'primary-soft'],
  ['secondary', 'surface'],
  ['secondary', 'secondary-soft'],
  ['text', 'secondary-soft'],
  ['danger', 'bg'],
  ['danger', 'surface'],
  ['danger', 'danger-soft'],
  ['on-primary', 'primary'],
];

/** Non-text UI pairs (icons, borders, focus rings, gauge zones): WCAG 1.4.11 needs >= 3:1. */
export const UI_PAIRS = ['ok', 'warn', 'danger', 'primary', 'line-strong', 'focus'].flatMap((fg) =>
  BACKGROUNDS.map((b) => [fg, b]),
);

export const AA_TEXT = 4.5;
export const AA_UI = 3;
