import type { Config } from 'tailwindcss';

/**
 * Tailwind maps every colour to a CSS custom property defined in src/styles/index.css, so the
 * light/dark themes (CLAUDE.md B10 tokens) switch without rebuilding classes.
 * Spacing follows an 8-pt grid: use even steps (2 = 8 px, 4 = 16 px, 6 = 24 px ...); `11` (44 px) and
 * `12` (48 px) are the minimum touch-target sizes.
 */
const withVar = (name: string) => `var(--${name})`;

export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  darkMode: ['selector', '[data-theme="dark"]'],
  theme: {
    extend: {
      colors: {
        bg: withVar('bg'),
        surface: withVar('surface'),
        'surface-2': withVar('surface-2'),
        ink: withVar('text'),
        muted: withVar('muted'),
        line: withVar('line'),
        'line-strong': withVar('line-strong'),
        primary: withVar('primary'),
        'primary-soft': withVar('primary-soft'),
        'on-primary': withVar('on-primary'),
        ok: withVar('ok'),
        'ok-soft': withVar('ok-soft'),
        warn: withVar('warn'),
        'warn-soft': withVar('warn-soft'),
        danger: withVar('danger'),
        'danger-soft': withVar('danger-soft'),
        focus: withVar('focus'),
      },
      fontFamily: {
        sans: ['"Inter Variable"', 'Inter', 'system-ui', '-apple-system', 'Segoe UI', 'Roboto', 'sans-serif'],
      },
      borderRadius: {
        card: '1rem',
      },
      boxShadow: {
        card: '0 1px 2px rgb(0 0 0 / 0.04), 0 2px 8px rgb(0 0 0 / 0.04)',
        lift: '0 8px 24px rgb(0 0 0 / 0.12)',
      },
      minHeight: {
        touch: '2.75rem',
      },
      minWidth: {
        touch: '2.75rem',
      },
    },
  },
  plugins: [],
} satisfies Config;
