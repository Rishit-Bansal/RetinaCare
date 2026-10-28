import { useLayoutEffect, useRef, useState } from 'react';
import { trendGeometry } from '../../lib/trend';
import { toneClass } from '../../lib/decision';

const HEIGHT = 256;

/** Width of an element, kept up to date with ResizeObserver (so the SVG is drawn at its real pixel size). */
function useWidth(ref, initial = 640) {
  const [width, setWidth] = useState(initial);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return undefined;
    const measure = () => {
      const w = Math.round(el.getBoundingClientRect().width);
      if (w > 0) setWidth(w);
    };
    measure();
    if (typeof ResizeObserver !== 'function') return undefined;
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, [ref]);
  return width;
}

/**
 * VSI trend over PMA (weeks) when every point has a PMA, otherwise over the visit date, drawn as a plain SVG line
 * chart. Zone bands use the definitional VSI zones (normal 1-3, pre-plus 3-7, plus 7-9). Decorative (aria-hidden):
 * the accessible equivalent is the data table rendered next to it. Demo (STUB-model) points are never plotted.
 */
export default function VsiTrendChart({ points }) {
  const ref = useRef(null);
  const width = useWidth(ref);
  const g = trendGeometry(points, width, HEIGHT);
  const { plot } = g;

  return (
    <div ref={ref} className="trend-chart" aria-hidden="true" data-testid="vsi-trend-chart">
      <svg width={width} height={HEIGHT} viewBox={`0 0 ${width} ${HEIGHT}`} focusable="false">
        {g.bands.map((b) => (
          <rect key={b.key} x={plot.left} y={b.y} width={plot.width} height={b.height} className={`trend-band ${toneClass(b.status)}`} />
        ))}
        {g.yTicks.map((t) => (
          <g key={t.label}>
            <line x1={plot.left} x2={plot.left + plot.width} y1={t.y} y2={t.y} className="trend-grid" />
            <text x={plot.left - 8} y={t.y + 4} textAnchor="end" className="trend-tick">
              {t.label}
            </text>
          </g>
        ))}
        {g.xTicks.map((t) => (
          <g key={`${t.label}-${t.x}`}>
            <line x1={t.x} x2={t.x} y1={plot.top} y2={plot.top + plot.height} className="trend-grid" />
            <text x={t.x} y={plot.top + plot.height + 20} textAnchor="middle" className="trend-tick">
              {t.label}
            </text>
          </g>
        ))}
        <line x1={plot.left} x2={plot.left} y1={plot.top} y2={plot.top + plot.height} className="trend-axis" />
        <line x1={plot.left} x2={plot.left + plot.width} y1={plot.top + plot.height} y2={plot.top + plot.height} className="trend-axis" />
        <text x={plot.left + plot.width / 2} y={HEIGHT - 6} textAnchor="middle" className="trend-axis-label">
          {g.xLabel}
        </text>
        <text x={14} y={plot.top + plot.height / 2} textAnchor="middle" className="trend-axis-label" transform={`rotate(-90 14 ${plot.top + plot.height / 2})`}>
          VSI
        </text>
        {g.path && <path d={g.path} className="trend-line" />}
        {g.dots.map((d) => (
          <circle key={`${d.id}-${d.cx}`} cx={d.cx} cy={d.cy} r={5} className="trend-dot">
            <title>{d.label}</title>
          </circle>
        ))}
      </svg>
    </div>
  );
}
