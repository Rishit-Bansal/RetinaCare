import { formatVsi } from '../lib/format';
import { VSI_MAX, VSI_MIN, VSI_ZONES, vsiFraction, vsiZone } from '../lib/vsi';
import { STATUS_ICON, toneClass } from '../lib/decision';
import { arcPath, arcPoint, CX, CY, R } from '../lib/gauge';

/* A thinner arc than the geometry default keeps the gauge quiet; labels sit just outside it. */
const ARC_STROKE = 12;
const LABEL_RADIUS = R + ARC_STROKE / 2 + 10;
const NEEDLE_LENGTH = R - ARC_STROKE / 2 - 12;

/**
 * VSI gauge (1-9) with normal / pre-plus / plus zones and a zone scale underneath. Exposed to assistive technology
 * as role="meter" with aria-valuenow/min/max and a text alternative; the SVG itself is decorative. No animation:
 * the needle is drawn at the value. `showScale` adds the zone ranges (definitional VSI zones, see lib/vsi.js).
 */
export function VsiGauge({ value, emptyText = 'No score for this photo', className, showScale = true }) {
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
  const tip = arcPoint(f, NEEDLE_LENGTH);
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
      <svg viewBox="0 0 240 136" className="gauge-svg" aria-hidden="true" focusable="false">
        {VSI_ZONES.map((z) => (
          <path
            key={z.key}
            d={arcPath(vsiFraction(z.from), vsiFraction(z.to))}
            className={`gauge-arc ${toneClass(z.status)} ${z.key === zone.key ? 'is-current' : 'is-dimmed'}`}
            strokeWidth={ARC_STROKE}
            fill="none"
            data-zone-arc={z.key}
          />
        ))}
        {[1, 3, 5, 7, 9].map((v) => {
          const p = arcPoint(vsiFraction(v), LABEL_RADIUS);
          return (
            <text key={v} x={p.x} y={p.y + 4} textAnchor="middle" className="gauge-label">
              {v}
            </text>
          );
        })}
        <line x1={CX} y1={CY} x2={tip.x} y2={tip.y} className="gauge-needle" strokeWidth={3} strokeLinecap="round" />
        <circle cx={CX} cy={CY} r={5} className="gauge-hub" />
        <circle cx={marker.x} cy={marker.y} r={7} className="gauge-marker" strokeWidth={2.5} />
      </svg>
      <div className="gauge-readout">
        <p className="gauge-value">
          {formatVsi(value)}
          <span className="gauge-max">/ {VSI_MAX}</span>
        </p>
        <p className={`gauge-zone ${toneClass(zone.status)}`}>
          <Icon className="icon-sm tone-icon" strokeWidth={2.5} />
          {zone.label} zone
        </p>
      </div>
      {showScale && (
        <ul className="gauge-scale" aria-hidden="true">
          {VSI_ZONES.map((z) => (
            <li key={z.key} className={`gauge-scale-item ${toneClass(z.status)}${z.key === zone.key ? ' is-current' : ''}`}>
              <span className="gauge-scale-swatch" />
              <span className="gauge-scale-name">{z.label}</span>
              <span className="gauge-scale-range tabular">
                {z.from}–{z.to}
              </span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
