import { useModelCard } from '../api/hooks';
import { FlaskConical } from '../components/Icons';
import { Callout, Disclaimer, ErrorState, PageHeading, PageSkeleton, ScrollRegion } from '../components/ui';
import { humanizeKey } from '../lib/format';
import { asCiValue, formatCi, isMetricRecord, isRecordArray, orderedKeys, scalarText, unionKeys } from '../lib/modelCard';

const MAX_DEPTH = 5;

function headingTag(level) {
  return ['h2', 'h3', 'h4', 'h5'][Math.min(level, 3)];
}

function MetricsTable({ data, caption }) {
  return (
    <ScrollRegion label={caption}>
      <table className="table">
        <caption className="sr-only">{caption}</caption>
        <thead>
          <tr>
            <th scope="col">Metric</th>
            <th scope="col">Value (95% CI where reported)</th>
          </tr>
        </thead>
        <tbody>
          {Object.entries(data).map(([k, v]) => {
            const ci = asCiValue(v);
            return (
              <tr key={k}>
                <th scope="row">{humanizeKey(k)}</th>
                <td className="tabular">{ci ? formatCi(ci) : scalarText(v)}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </ScrollRegion>
  );
}

function RecordTable({ rows, caption }) {
  const cols = unionKeys(rows);
  return (
    <ScrollRegion label={caption}>
      <table className="table">
        <caption className="sr-only">{caption}</caption>
        <thead>
          <tr>
            {cols.map((c) => (
              <th key={c} scope="col">
                {humanizeKey(c)}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>
              {cols.map((c) => (
                <td key={c} className="tabular">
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
function CardValue({ name, value, level }) {
  if (value === null || typeof value !== 'object') {
    return <p className="pre-line">{scalarText(value)}</p>;
  }
  if (Array.isArray(value)) {
    if (value.length === 0) return <p className="muted">None listed.</p>;
    if (isRecordArray(value)) return <RecordTable rows={value} caption={humanizeKey(name)} />;
    return (
      <ul className="bullets">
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
  if (ci) return <p className="tabular">{formatCi(ci)}</p>;
  if (isMetricRecord(value)) return <MetricsTable data={value} caption={humanizeKey(name)} />;
  if (level >= MAX_DEPTH) return <pre className="card-json">{JSON.stringify(value, null, 2)}</pre>;
  const entries = Object.entries(value);
  const simple = entries.every(([, v]) => v === null || typeof v !== 'object');
  if (simple) {
    return (
      <dl className="key-values">
        {entries.map(([k, v]) => (
          <div key={k} className="key-value">
            <dt className="medium muted">{humanizeKey(k)}</dt>
            <dd className="pre-line">{scalarText(v)}</dd>
          </div>
        ))}
      </dl>
    );
  }
  const Sub = headingTag(level + 1);
  return (
    <div className="stack">
      {entries.map(([k, v]) => (
        <div key={k} className="stack-sm">
          <Sub className="strong">{humanizeKey(k)}</Sub>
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
    <div className="page-md stack-lg">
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
        <div className="stack-lg" data-testid="model-card">
          {orderedKeys(card.data.raw).map((key) => (
            <section key={key} className="card card-pad stack-md" aria-labelledby={`mc-${key}`}>
              <h2 id={`mc-${key}`} className="section-heading">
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
