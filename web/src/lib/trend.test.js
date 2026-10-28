import { describe, expect, it } from 'vitest';
import { dateTicks, MARGIN, trendGeometry, weekTicks } from './trend';

const point = (screeningId, pmaWeeks, vsi, extra = {}) => ({ screeningId, pmaWeeks, vsi, date: '2026-09-01T00:00:00Z', demo: false, ...extra });

describe('VSI trend chart geometry', () => {
  it('maps VSI 9 to the top and VSI 1 to the bottom of the plot, with zone bands 1-3 / 3-7 / 7-9', () => {
    // plot height = 256 - 12 - 48 = 196; y(v) = 12 + (9 - v) / 8 * 196
    const g = trendGeometry([point('a', 31, 5)], 400, 256);
    expect(g.plot.height).toBe(196);
    expect(g.yTicks.map((t) => t.label)).toEqual(['1', '3', '5', '7', '9']);
    expect(g.yTicks[0].y).toBeCloseTo(12 + 196, 6); // VSI 1
    expect(g.yTicks[4].y).toBeCloseTo(12, 6); // VSI 9
    expect(g.dots[0].cy).toBeCloseTo(12 + 98, 6); // VSI 5 is half-way: 12 + 4/8 * 196
    const plus = g.bands.find((b) => b.key === 'plus');
    expect(plus.y).toBeCloseTo(12, 6);
    expect(plus.height).toBeCloseTo((2 / 8) * 196, 6); // 7..9 is a quarter of the scale
    expect(g.bands.map((b) => b.status)).toEqual(['ok', 'warn', 'danger']);
  });

  it('uses PMA on the x axis when every visit has one (domain padded by 1 week), with a straight line between visits', () => {
    // domain [31 - 1, 35 + 1] = [30, 36]; plot width = 400 - 52 - 24 = 324; x(31) = 52 + 1/6 * 324 = 106
    const g = trendGeometry([point('a', 31, 2), point('b', 35, 4)], 400, 256);
    expect(g.byPma).toBe(true);
    expect(g.xLabel).toBe('PMA (weeks)');
    expect(g.dots[0].cx).toBeCloseTo(MARGIN.left + 324 / 6, 6);
    expect(g.dots[1].cx).toBeCloseTo(MARGIN.left + (5 / 6) * 324, 6);
    expect(g.path.startsWith('M ')).toBe(true);
    expect(g.path.split(' L ')).toHaveLength(2);
    expect(g.xTicks.map((t) => t.label)).toEqual(['30w', '32w', '34w', '36w']);
    expect(g.dots[0].label).toBe('PMA 31 weeks: VSI 2.0');
  });

  it('falls back to the visit date when a PMA is missing, and never plots demo (STUB) points', () => {
    const g = trendGeometry(
      [
        point('a', null, 2, { date: '2026-09-01T12:00:00Z' }),
        point('b', 33, 3, { date: '2026-09-15T12:00:00Z' }),
        point('stub', 35, 8, { date: '2026-09-29T00:00:00Z', demo: true }),
      ],
      600,
      256,
    );
    expect(g.byPma).toBe(false);
    expect(g.xLabel).toBe('Visit date');
    expect(g.dots.map((d) => d.id)).toEqual(['a', 'b']);
    expect(g.dots[0].cx).toBeLessThan(g.dots[1].cx);
    expect(g.xTicks[0].label).toBe('1 Sep 2026');
  });

  it('draws nothing for no points', () => {
    const g = trendGeometry([], 400, 256);
    expect(g.dots).toEqual([]);
    expect(g.path).toBe('');
    expect(g.xTicks).toEqual([]);
  });

  it('tick helpers', () => {
    expect(weekTicks(29.5, 36.5)).toEqual([30, 32, 34, 36]); // step = ceil(7 / 5) = 2
    expect(weekTicks(30, 32)).toEqual([30, 31, 32]);
    expect(dateTicks(5, 5, 4)).toEqual([5]);
    expect(dateTicks(0, 30, 3)).toEqual([0, 15, 30]);
    expect(dateTicks(0, 30, 9)).toEqual([0, 10, 20, 30]); // at most four
  });
});
