import { CartesianGrid, Line, LineChart, ReferenceArea, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import type { VsiPoint } from '../../api/types';
import { formatDate } from '../../lib/format';
import { VSI_MAX, VSI_MIN, VSI_ZONES } from '../../lib/vsi';

const ZONE_FILL = { ok: 'var(--ok-soft)', warn: 'var(--warn-soft)', danger: 'var(--danger-soft)' } as const;

/**
 * VSI trend over PMA (weeks) when every point has a PMA, otherwise over the visit date. Zone bands use the
 * definitional VSI zones (normal 1-3, pre-plus 3-7, plus 7-9). Loaded lazily (Recharts chunk); the accessible
 * equivalent is the data table rendered next to it. Demo (STUB-model) points are never plotted.
 */
export default function VsiTrendChart({ points: all }: { points: VsiPoint[] }) {
  const points = all.filter((p) => !p.demo);
  const byPma = points.length > 0 && points.every((p) => p.pmaWeeks !== null);
  const data = points.map((p, i) => ({
    x: byPma ? (p.pmaWeeks as number) : p.date ? Date.parse(p.date) : i,
    vsi: Math.round(p.vsi * 10) / 10,
    date: p.date,
  }));
  const xs = data.map((d) => d.x);
  const pad = byPma ? 1 : 3 * 864e5;
  const domain: [number, number] = xs.length ? [Math.min(...xs) - pad, Math.max(...xs) + pad] : [0, 1];

  return (
    <div className="h-64 w-full" aria-hidden="true" data-testid="vsi-trend-chart">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 8, right: 24, bottom: 16, left: 0 }}>
          {VSI_ZONES.map((z) => (
            <ReferenceArea key={z.key} y1={z.from} y2={z.to} fill={ZONE_FILL[z.status]} fillOpacity={1} ifOverflow="hidden" />
          ))}
          <CartesianGrid stroke="var(--line)" strokeDasharray="3 3" />
          <XAxis
            type="number"
            dataKey="x"
            domain={domain}
            tickFormatter={(v: number) => (byPma ? `${Math.round(v)}w` : formatDate(new Date(v).toISOString()))}
            stroke="var(--line-strong)"
            tickMargin={8}
            height={44}
            label={{ value: byPma ? 'PMA (weeks)' : 'Visit date', position: 'insideBottom', offset: -8 }}
          />
          <YAxis
            domain={[VSI_MIN, VSI_MAX]}
            ticks={[1, 3, 5, 7, 9]}
            width={44}
            tickMargin={4}
            stroke="var(--line-strong)"
            label={{ value: 'VSI', angle: -90, position: 'insideLeft', offset: 8 }}
          />
          <Tooltip
            formatter={(v: number) => [v.toFixed(1), 'VSI']}
            labelFormatter={(v: number) => (byPma ? `PMA ${v} weeks` : formatDate(new Date(v).toISOString()))}
            contentStyle={{ background: 'var(--surface)', border: '1px solid var(--line)', color: 'var(--text)' }}
          />
          <Line
            type="monotone"
            dataKey="vsi"
            stroke="var(--primary)"
            strokeWidth={3}
            dot={{ r: 5, fill: 'var(--surface)', stroke: 'var(--primary)', strokeWidth: 3 }}
            isAnimationActive={false}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
