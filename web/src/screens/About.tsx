import { FlaskConical } from 'lucide-react';
import { useModelCard } from '../api/queries';
import { Callout, Disclaimer, ErrorState, PageHeading, PageSkeleton, ScrollRegion } from '../components/ui';
import { humanizeKey } from '../lib/format';
import {
  asCiValue,
  formatCi,
  isMetricRecord,
  isRecordArray,
  orderedKeys,
  scalarText,
  unionKeys,
} from '../lib/modelCard';

const MAX_DEPTH = 5;

function headingTag(level: number): 'h2' | 'h3' | 'h4' | 'h5' {
  return (['h2', 'h3', 'h4', 'h5'] as const)[Math.min(level, 3)] ?? 'h5';
}

function MetricsTable({ data, caption }: { data: Record<string, unknown>; caption: string }) {
  return (
    <ScrollRegion label={caption}>
      <table className="w-full text-left text-sm">
        <caption className="sr-only">{caption}</caption>
        <thead>
          <tr className="border-b border-line text-muted">
            <th scope="col" className="py-2 pr-4 font-medium">
              Metric
            </th>
            <th scope="col" className="py-2 font-medium">
              Value (95% CI where reported)
            </th>
          </tr>
        </thead>
        <tbody>
          {Object.entries(data).map(([k, v]) => {
            const ci = asCiValue(v);
            return (
              <tr key={k} className="border-b border-line last:border-0">
                <th scope="row" className="py-2 pr-4 font-medium text-ink">
                  {humanizeKey(k)}
                </th>
                <td className="py-2 tabular-nums text-ink">{ci ? formatCi(ci) : scalarText(v)}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </ScrollRegion>
  );
}

function RecordTable({ rows, caption }: { rows: Array<Record<string, unknown>>; caption: string }) {
  const cols = unionKeys(rows);
  return (
    <ScrollRegion label={caption}>
      <table className="w-full text-left text-sm">
        <caption className="sr-only">{caption}</caption>
        <thead>
          <tr className="border-b border-line text-muted">
            {cols.map((c) => (
              <th key={c} scope="col" className="py-2 pr-4 font-medium">
                {humanizeKey(c)}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i} className="border-b border-line last:border-0">
              {cols.map((c) => (
                <td key={c} className="py-2 pr-4 tabular-nums text-ink">
                  {scalarText(r[c])}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </ScrollRegion>
  );
}

/** Renders any JSON value from the model card: text, lists, metric tables (with CIs), tables or subsections. */
function CardValue({ name, value, level }: { name: string; value: unknown; level: number }) {
  if (value === null || typeof value !== 'object') {
    return <p className="whitespace-pre-line text-ink">{scalarText(value)}</p>;
  }
  if (Array.isArray(value)) {
    if (value.length === 0) return <p className="text-muted">None listed.</p>;
    if (isRecordArray(value)) return <RecordTable rows={value} caption={humanizeKey(name)} />;
    return (
      <ul className="list-disc space-y-1 pl-5 text-ink">
        {value.map((item, i) => (
          <li key={i}>
            {item !== null && typeof item === 'object' && level < MAX_DEPTH ? (
              <CardValue name={`${name} ${i + 1}`} value={item} level={level + 1} />
            ) : (
              scalarText(item)
            )}
          </li>
        ))}
      </ul>
    );
  }
  const ci = asCiValue(value);
  if (ci) return <p className="tabular-nums text-ink">{formatCi(ci)}</p>;
  if (isMetricRecord(value)) return <MetricsTable data={value} caption={humanizeKey(name)} />;
  if (level >= MAX_DEPTH) return <pre className="overflow-x-auto text-sm text-ink">{JSON.stringify(value, null, 2)}</pre>;
  const entries = Object.entries(value as Record<string, unknown>);
  const simple = entries.every(([, v]) => v === null || typeof v !== 'object');
  if (simple) {
    return (
      <dl className="grid gap-x-4 gap-y-1 sm:grid-cols-[minmax(10rem,auto)_1fr]">
        {entries.map(([k, v]) => (
          <div key={k} className="contents">
            <dt className="font-medium text-muted">{humanizeKey(k)}</dt>
            <dd className="whitespace-pre-line text-ink">{scalarText(v)}</dd>
          </div>
        ))}
      </dl>
    );
  }
  const Sub = headingTag(level + 1);
  return (
    <div className="space-y-4">
      {entries.map(([k, v]) => (
        <div key={k} className="space-y-2">
          <Sub className="font-semibold text-ink">{humanizeKey(k)}</Sub>
          <CardValue name={k} value={v} level={level + 1} />
        </div>
      ))}
    </div>
  );
}

/** Screen 8 — About the model: rendered only from GET /api/model-card (models/model_card.json). */
export default function About() {
  const card = useModelCard();

  return (
    <div className="mx-auto max-w-3xl space-y-6">
      <PageHeading title="About the model" subtitle="Everything on this page comes from the model card file written by the evaluation scripts.">
        About the model
      </PageHeading>
      <Disclaimer />

      {card.isPending ? (
        <PageSkeleton label="Loading the model card" />
      ) : card.isError ? (
        <ErrorState title="Could not load the model card" error={card.error} onRetry={() => void card.refetch()} />
      ) : !card.data.trained ? (
        <Callout status="warn" icon={FlaskConical} title="Not trained yet" role="status">
          <p data-testid="not-trained">
            {card.data.message && card.data.message.toLowerCase() !== 'not trained yet'
              ? card.data.message
              : 'The models have not been trained and evaluated yet, so there are no results to show. The app runs in demo mode with placeholder models.'}
          </p>
        </Callout>
      ) : (
        <div className="space-y-6" data-testid="model-card">
          {orderedKeys(card.data.raw).map((key) => (
            <section key={key} className="card space-y-3 p-4 sm:p-6" aria-labelledby={`mc-${key}`}>
              <h2 id={`mc-${key}`} className="text-xl font-semibold text-ink">
                {humanizeKey(key)}
              </h2>
              <CardValue name={key} value={card.data.raw[key]} level={0} />
            </section>
          ))}
        </div>
      )}
    </div>
  );
}
