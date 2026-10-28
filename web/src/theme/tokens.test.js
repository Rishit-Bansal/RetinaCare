import { describe, expect, it } from 'vitest';
import css from '../styles/index.css?raw';
import { AA_TEXT, AA_UI, TEXT_PAIRS, TOKENS, UI_PAIRS } from './tokens';
import { contrastRatio } from '../lib/contrast';

/** Extract `--name: value;` declarations from the first CSS block matching `selector`. */
function cssVars(selector) {
  const start = css.indexOf(selector);
  expect(start, `selector ${selector} not found`).toBeGreaterThanOrEqual(0);
  const open = css.indexOf('{', start);
  const close = css.indexOf('}', open);
  const block = css.slice(open + 1, close);
  const out = {};
  for (const m of block.matchAll(/--([a-z0-9-]+):\s*([^;]+);/gi)) out[m[1]] = m[2].trim().toUpperCase();
  return out;
}

describe('design tokens', () => {
  it('uses exactly the CLAUDE.md B10 values for the specified tokens', () => {
    expect(TOKENS.light).toMatchObject({
      bg: '#F7F5F2',
      surface: '#FFFFFF',
      text: '#1F2933',
      muted: '#5B6670',
      primary: '#0F766E',
      ok: '#2F855A',
      warn: '#B7791F',
      danger: '#C53030',
    });
    expect(TOKENS.dark).toMatchObject({ bg: '#121417', surface: '#1B1F24', text: '#E6E8EB', primary: '#2DD4BF' });
  });

  it('CSS custom properties mirror tokens.js in light, dark and system-dark blocks', () => {
    const blocks = [
      ['light', ':root {'],
      ['dark', ":root[data-theme='dark']"],
      ['dark', ":root:not([data-theme='light'])"],
    ];
    for (const [theme, selector] of blocks) {
      const vars = cssVars(selector);
      for (const [name, value] of Object.entries(TOKENS[theme])) {
        expect(vars[name], `${selector} --${name}`).toBe(value.toUpperCase());
      }
    }
  });

  it('every status colour used in the CSS is a token (no stray hex colours outside the token blocks)', () => {
    // Allowed outside the token blocks: black photo backgrounds (#000) only.
    const outside = css.replace(/:root[^{]*\{[^}]*\}/g, '');
    const hexes = [...outside.matchAll(/#[0-9a-f]{3,8}\b/gi)].map((m) => m[0].toLowerCase());
    expect(hexes.filter((h) => h !== '#000')).toEqual([]);
  });

  for (const theme of ['light', 'dark']) {
    const t = TOKENS[theme];
    const ratio = ([fg, bg]) => contrastRatio(t[fg], t[bg]);

    it(`${theme}: every text/background pair meets WCAG AA (>= 4.5:1)`, () => {
      const failures = TEXT_PAIRS.filter((p) => ratio(p) < AA_TEXT).map((p) => `${p[0]} on ${p[1]}: ${ratio(p).toFixed(2)}`);
      expect(failures).toEqual([]);
    });

    it(`${theme}: icons, borders, focus ring and gauge colours meet 3:1 (WCAG 1.4.11)`, () => {
      const failures = UI_PAIRS.filter((p) => ratio(p) < AA_UI).map((p) => `${p[0]} on ${p[1]}: ${ratio(p).toFixed(2)}`);
      expect(failures).toEqual([]);
    });
  }
});
