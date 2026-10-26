import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, XAxis, YAxis, LabelList } from 'recharts';
import type { ClassProbs } from '../../api/types';

/** Class probabilities (normal / pre-plus / plus) as a horizontal bar chart. Loaded lazily (Recharts chunk). */
export default function ProbabilityChart({ probs }: { probs: ClassProbs }) {
  const data = [
    { name: 'Normal', value: probs.normal, color: 'var(--ok)' },
    { name: 'Pre-plus', value: probs.preplus, color: 'var(--warn)' },
    { name: 'Plus', value: probs.plus, color: 'var(--danger)' },
  ].map((d) => ({ ...d, pct: Math.round(d.value * 1000) / 10 }));

  return (
    <div className="h-40 w-full" aria-hidden="true">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} layout="vertical" margin={{ top: 4, right: 48, bottom: 4, left: 8 }}>
          <CartesianGrid horizontal={false} stroke="var(--line)" />
          <XAxis type="number" domain={[0, 100]} tickFormatter={(v: number) => `${v}%`} stroke="var(--line-strong)" />
          <YAxis type="category" dataKey="name" width={72} stroke="var(--line-strong)" />
          <Bar dataKey="pct" radius={[0, 6, 6, 0]} isAnimationActive={false}>
            {data.map((d) => (
              <Cell key={d.name} fill={d.color} />
            ))}
            <LabelList dataKey="pct" position="right" formatter={(v: number) => `${v}%`} className="fill-[var(--text)]" />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
