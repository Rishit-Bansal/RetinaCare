/**
 * Design tokens (single source of truth; mirrored as CSS custom properties in src/styles/index.css and
 * checked against that file by src/theme/tokens.test.ts).
 *
 * The first eight light tokens and the first four dark tokens are fixed by CLAUDE.md B10.
 * The remaining dark tokens (muted/ok/warn/danger) and the helper tokens (surface-2, soft tints, lines,
 * on-primary, focus) were chosen so that every pair listed in TEXT_PAIRS / UI_PAIRS meets WCAG 2.1 AA
 * (verified by src/theme/contrast.test.ts).
 *
 * Usage rules that keep the UI AA-compliant:
 * - Body text is always `text` or `muted`; links and quiet buttons may use `primary`; error text uses `danger`.
 * - `ok` and `warn` are NEVER used as text colours: they colour icons, borders and gauge zones (non-text, >= 3:1),
 *   always next to words in `text`.
 */
export type ThemeName = 'light' | 'dark';

export type TokenName =
  | 'bg'
  | 'surface'
  | 'surface-2'
  | 'text'
  | 'muted'
  | 'primary'
  | 'on-primary'
  | 'primary-soft'
  | 'line'
  | 'line-strong'
  | 'ok'
  | 'ok-soft'
  | 'warn'
  | 'warn-soft'
  | 'danger'
  | 'danger-soft'
  | 'focus';

export const TOKENS: Record<ThemeName, Record<TokenName, string>> = {
  light: {
    bg: '#F7F5F2',
    surface: '#FFFFFF',
    text: '#1F2933',
    muted: '#5B6670',
    primary: '#0F766E',
    ok: '#2F855A',
    warn: '#B7791F',
    danger: '#C53030',
    'surface-2': '#F1EEE9',
    'on-primary': '#FFFFFF',
    'primary-soft': '#E3F1EF',
    line: '#E4DFD8',
    'line-strong': '#808A93',
    'ok-soft': '#E9F4EE',
    'warn-soft': '#FBF2E3',
    'danger-soft': '#FCEBEB',
    focus: '#0F766E',
  },
  dark: {
    bg: '#121417',
    surface: '#1B1F24',
    text: '#E6E8EB',
    primary: '#2DD4BF',
    muted: '#A3ADB8',
    ok: '#5CC98A',
    warn: '#F0B44C',
    danger: '#F28B82',
    'surface-2': '#242A31',
    'on-primary': '#0B1F1C',
    'primary-soft': '#12302C',
    line: '#2E353D',
    'line-strong': '#717D89',
    'ok-soft': '#15291E',
    'warn-soft': '#2B2313',
    'danger-soft': '#311B1B',
    focus: '#5EEAD4',
  },
};

/** Backgrounds that text or icons can sit on. */
export const BACKGROUNDS: TokenName[] = [
  'bg',
  'surface',
  'surface-2',
  'primary-soft',
  'ok-soft',
  'warn-soft',
  'danger-soft',
];

/** Text / background pairs used in the UI: WCAG AA normal text needs >= 4.5:1. */
export const TEXT_PAIRS: Array<[TokenName, TokenName]> = [
  ...BACKGROUNDS.map((b) => ['text', b] as [TokenName, TokenName]),
  ...BACKGROUNDS.map((b) => ['muted', b] as [TokenName, TokenName]),
  ['primary', 'bg'],
  ['primary', 'surface'],
  ['primary', 'surface-2'],
  ['primary', 'primary-soft'],
  ['danger', 'bg'],
  ['danger', 'surface'],
  ['danger', 'danger-soft'],
  ['on-primary', 'primary'],
];

/** Non-text UI pairs (icons, borders, focus rings, gauge zones): WCAG 1.4.11 needs >= 3:1. */
export const UI_PAIRS: Array<[TokenName, TokenName]> = (
  ['ok', 'warn', 'danger', 'primary', 'line-strong', 'focus'] as TokenName[]
).flatMap((fg) => BACKGROUNDS.map((b) => [fg, b] as [TokenName, TokenName]));

export const AA_TEXT = 4.5;
export const AA_UI = 3;
