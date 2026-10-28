/**
 * Geometry of the VSI trend chart (pure functions, unit-tested). The x axis is the PMA in weeks when every point has
 * one, otherwise the visit date; the y axis is the VSI from 1 to 9 with the definitional zone bands.
 */
import { formatDate } from './format';
import { VSI_MAX, VSI_MIN, VSI_ZONES } from './vsi';

export const MARGIN = { top: 12, right: 24, bottom: 48, left: 52 };
const DAY_MS = 864e5;

/** Up to about five round tick values between lo and hi (integers for weeks). */
export function weekTicks(lo, hi) {
  const step = Math.max(1, Math.ceil((hi - lo) / 5));
  const ticks = [];
  for (let v = Math.ceil(lo); v <= Math.floor(hi); v += step) ticks.push(v);
  return ticks;
}

/** 2-4 evenly spaced date ticks from the first to the last visit (one tick when there is one visit). */
export function dateTicks(first, last, count) {
  if (!(last > first)) return [first];
  const n = Math.min(4, Math.max(2, count));
  return Array.from({ length: n }, (_, i) => first + ((last - first) * i) / (n - 1));
}

/**
 * Chart geometry for `points` ([{ date, pmaWeeks, vsi, screeningId, demo }]) in a `width` x `height` box.
 * Demo (STUB-model) points are never plotted.
 */
export function trendGeometry(allPoints, width, height) {
  const points = allPoints.filter((p) => !p.demo);
  const byPma = points.length > 0 && points.every((p) => p.pmaWeeks !== null);
  const data = points.map((p, i) => ({
    x: byPma ? p.pmaWeeks : p.date ? Date.parse(p.date) : i,
    vsi: Math.round(p.vsi * 10) / 10,
    point: p,
  }));
  const xs = data.map((d) => d.x);
  const pad = byPma ? 1 : 3 * DAY_MS;
  const [x0, x1] = xs.length ? [Math.min(...xs) - pad, Math.max(...xs) + pad] : [0, 1];

  const plotW = Math.max(1, width - MARGIN.left - MARGIN.right);
  const plotH = Math.max(1, height - MARGIN.top - MARGIN.bottom);
  const sx = (x) => MARGIN.left + ((x - x0) / (x1 - x0)) * plotW;
  const sy = (v) => MARGIN.top + ((VSI_MAX - v) / (VSI_MAX - VSI_MIN)) * plotH;

  const xTickValues = byPma ? weekTicks(x0, x1) : dateTicks(Math.min(...xs), Math.max(...xs), Math.floor(plotW / 110));
  const xTicks = (xs.length ? xTickValues : []).map((v) => ({
    x: sx(v),
    label: byPma ? `${Math.round(v)}w` : formatDate(new Date(v).toISOString()),
  }));
  const yTicks = [1, 3, 5, 7, 9].map((v) => ({ y: sy(v), label: String(v) }));
  const bands = VSI_ZONES.map((z) => ({ key: z.key, status: z.status, y: sy(z.to), height: sy(z.from) - sy(z.to) }));
  const dots = data.map((d) => ({
    cx: sx(d.x),
    cy: sy(d.vsi),
    label: `${byPma ? `PMA ${d.point.pmaWeeks} weeks` : formatDate(d.point.date)}: VSI ${d.vsi.toFixed(1)}`,
    id: d.point.screeningId,
  }));
  const path = dots.map((d, i) => `${i === 0 ? 'M' : 'L'} ${d.cx.toFixed(1)} ${d.cy.toFixed(1)}`).join(' ');

  return {
    byPma,
    xLabel: byPma ? 'PMA (weeks)' : 'Visit date',
    plot: { left: MARGIN.left, top: MARGIN.top, width: plotW, height: plotH },
    xTicks,
    yTicks,
    bands,
    dots,
    path,
  };
}
