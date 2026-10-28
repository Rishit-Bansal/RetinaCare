import { formatVsi } from '../lib/format';
import { VSI_MAX, VSI_MIN, VSI_ZONES, vsiFraction, vsiZone } from '../lib/vsi';
import { STATUS_ICON, toneClass } from '../lib/decision';
import { arcPath, arcPoint, CX, CY, needleAngle, R, STROKE } from '../lib/gauge';

const NEEDLE_LENGTH = R - STROKE / 2 - 10;

/**
 * VSI gauge (1-9) with normal / pre-plus / plus zones. Exposed to assistive technology as role="meter"
 * with aria-valuenow/min/max and a text alternative; the SVG itself is decorative.
 * The needle sweeps from 1 to the value (CSS animation, off under prefers-reduced-motion).
 */
export function VsiGauge({ value, emptyText = 'No score for this photo', className }) {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return (
      <div className={['gauge-empty', className].filter(Boolean).join(' ')}>
        <p>{emptyText}</p>
      </div>
    );
  }

  const zone = vsiZone(value);
  const f = vsiFraction(value);
  const marker = arcPoint(f);
  const Icon = STATUS_ICON[zone.status];
  const text = `${formatVsi(value)} of ${VSI_MAX}, ${zone.label.toLowerCase()} zone`;

  return (
    <div
      role="meter"
      aria-label="Vascular severity index (VSI)"
      aria-valuemin={VSI_MIN}
      aria-valuemax={VSI_MAX}
      aria-valuenow={Number(value.toFixed(2))}
      aria-valuetext={text}
      data-zone={zone.key}
      className={['gauge', className].filter(Boolean).join(' ')}
    >
      <svg viewBox="0 0 240 140" className="gauge-svg" aria-hidden="true" focusable="false">
        {VSI_ZONES.map((z) => (
          <path
            key={z.key}
            d={arcPath(vsiFraction(z.from), vsiFraction(z.to))}
            className={`gauge-arc ${toneClass(z.status)} ${z.key === zone.key ? 'is-current' : 'is-dimmed'}`}
            strokeWidth={STROKE}
            fill="none"
            data-zone-arc={z.key}
          />
        ))}
        {/* Zone boundaries and end labels */}
        {[1, 3, 5, 7, 9].map((v) => {
          const p = arcPoint(vsiFraction(v), R + STROKE / 2 + 9);
          return (
            <text key={v} x={p.x} y={p.y + 4} textAnchor="middle" className="gauge-label">
              {v}
            </text>
          );
        })}
        {/* Drawn pointing at VSI 1 and turned to the value by CSS (`--needle-angle`). */}
        <line
          x1={CX}
          y1={CY}
          x2={CX - NEEDLE_LENGTH}
          y2={CY}
          className="gauge-needle"
          style={{ '--needle-angle': `${needleAngle(f)}deg` }}
          strokeWidth={4}
          strokeLinecap="round"
        />
        <circle cx={CX} cy={CY} r={7} className="gauge-hub" />
        <circle cx={marker.x} cy={marker.y} r={8} className="gauge-marker" strokeWidth={3} />
      </svg>
      <div className="gauge-readout">
        <p className="gauge-value">
          {formatVsi(value)}
          <span className="gauge-max">/ {VSI_MAX}</span>
        </p>
        <p className={`gauge-zone ${toneClass(zone.status)}`}>
          <Icon className="icon tone-icon" strokeWidth={2.5} />
          {zone.label} zone
        </p>
      </div>
    </div>
  );
}
