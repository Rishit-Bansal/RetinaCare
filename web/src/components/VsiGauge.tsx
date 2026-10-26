import { AlertOctagon, AlertTriangle, CheckCircle2, type LucideIcon } from 'lucide-react';
import { m } from 'framer-motion';
import { formatVsi } from '../lib/format';
import { VSI_MAX, VSI_MIN, VSI_ZONES, vsiFraction, vsiZone } from '../lib/vsi';
import { STATUS_CLASSES, type Status } from '../lib/decision';
import { useMotionSafe } from '../lib/motion';
import { arcPath, arcPoint, CX, CY, R, STROKE } from '../lib/gauge';

const ZONE_ICON: Record<Status, LucideIcon> = { ok: CheckCircle2, warn: AlertTriangle, danger: AlertOctagon };
const ZONE_STROKE: Record<Status, string> = { ok: 'stroke-ok', warn: 'stroke-warn', danger: 'stroke-danger' };

export interface VsiGaugeProps {
  value: number | null;
  /** Shown instead of the score when there is none (e.g. the photo must be retaken). */
  emptyText?: string;
  className?: string;
}

/**
 * VSI gauge (1-9) with normal / pre-plus / plus zones. Exposed to assistive technology as role="meter"
 * with aria-valuenow/min/max and a text alternative; the SVG itself is decorative.
 */
export function VsiGauge({ value, emptyText = 'No score for this photo', className }: VsiGaugeProps) {
  const { t } = useMotionSafe();

  if (value === null || !Number.isFinite(value)) {
    return (
      <div className={`rounded-card border border-dashed border-line-strong p-6 text-center ${className ?? ''}`}>
        <p className="text-base font-medium text-ink">{emptyText}</p>
      </div>
    );
  }

  const zone = vsiZone(value);
  const f = vsiFraction(value);
  const tip = arcPoint(f, R - STROKE / 2 - 10);
  const marker = arcPoint(f);
  const Icon = ZONE_ICON[zone.status];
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
      className={`flex flex-col items-center ${className ?? ''}`}
    >
      <svg viewBox="0 0 240 140" className="w-full max-w-[18rem]" aria-hidden="true" focusable="false">
        {VSI_ZONES.map((z) => (
          <path
            key={z.key}
            d={arcPath(vsiFraction(z.from), vsiFraction(z.to))}
            className={`${ZONE_STROKE[z.status]} ${z.key === zone.key ? 'opacity-100' : 'opacity-35'}`}
            strokeWidth={STROKE}
            fill="none"
            data-zone-arc={z.key}
          />
        ))}
        {/* Zone boundaries and end labels */}
        {[1, 3, 5, 7, 9].map((v) => {
          const p = arcPoint(vsiFraction(v), R + STROKE / 2 + 9);
          return (
            <text key={v} x={p.x} y={p.y + 4} textAnchor="middle" className="fill-[var(--muted)] text-[11px] font-medium">
              {v}
            </text>
          );
        })}
        <m.line
          x1={CX}
          y1={CY}
          initial={{ x2: arcPoint(0, R - STROKE / 2 - 10).x, y2: arcPoint(0, R - STROKE / 2 - 10).y }}
          animate={{ x2: tip.x, y2: tip.y }}
          transition={t({ type: 'spring', duration: 0.8, bounce: 0.15 })}
          className="stroke-[var(--text)]"
          strokeWidth={4}
          strokeLinecap="round"
        />
        <circle cx={CX} cy={CY} r={7} className="fill-[var(--text)]" />
        <circle cx={marker.x} cy={marker.y} r={8} className="fill-[var(--surface)] stroke-[var(--text)]" strokeWidth={3} />
      </svg>
      <div className="-mt-4 text-center">
        <p className="text-4xl font-bold tabular-nums text-ink">
          {formatVsi(value)}
          <span className="ml-1 text-base font-medium text-muted">/ {VSI_MAX}</span>
        </p>
        <p className="mt-1 inline-flex items-center gap-2 text-base font-semibold text-ink">
          <Icon aria-hidden="true" className={`h-5 w-5 ${STATUS_CLASSES[zone.status].icon}`} strokeWidth={2.5} />
          {zone.label} zone
        </p>
      </div>
    </div>
  );
}
