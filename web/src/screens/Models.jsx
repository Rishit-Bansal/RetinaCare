import { useHealth, useModelCard } from '../api/hooks';
import { DECISION_PRIORITY } from '../api/constants';
import { HEALTH_COMPONENTS } from '../api/normalize';
import { CircleDashed, FlaskConical } from '../components/Icons';
import { Callout, Disclaimer, ErrorState, PageHeader, Panel, ScrollRegion, Skeleton, StatusLine } from '../components/ui';
import { DECISION_META } from '../lib/decision';
import { humanizeKey, MISSING } from '../lib/format';
import { asCiValue, formatCi, isMetricRecord, isRecordArray, orderedKeys, scalarText, unionKeys } from '../lib/modelCard';
import '../styles/forms.css';

const MAX_DEPTH = 5;

/** Plain names of the pipeline components the ML service reports in GET /health. */
const COMPONENT_LABELS = {
  severity: 'Severity model (plus-disease score)',
  vessel: 'Vessel segmentation',
  disc: 'Optic disc locator',
  ridge: 'Ridge detector (stage evidence)',
  ood: 'Unusual-image check',
  bleeding: 'Bleeding probe',
};

function headingTag(level) {
  return ['h4', 'h5', 'h6'][Math.min(level, 2)];
}

function MetricsTable({ data, caption }) {
  return (
    <ScrollRegion label={caption}>
      <table className="data-table">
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
                <th scope="row" className="cell-label">
                  {humanizeKey(k)}
                </th>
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
      <table className="data-table">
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
  const Sub = headingTag(level);
  return (
    <div className="stack">
      {entries.map(([k, v]) => (
        <div key={k} className="stack-sm">
          <Sub className="card-subheading">{humanizeKey(k)}</Sub>
          <CardValue name={k} value={v} level={level + 1} />
        </div>
      ))}
    </div>
  );
}

function modeText(mode) {
  if (mode === 'real') return 'Real models';
  if (mode === 'stub') return 'Demo — placeholder (stub) models, not trained';
  return MISSING;
}

/** The one analysis pipeline as reported by GET /api/health: version, mode and the components it loaded. */
function ModelInUse({ health }) {
  if (health.isPending) {
    return (
      <Panel title="Analysis model in use">
        <div className="stack-sm" role="status" aria-live="polite">
          <span className="sr-only">Loading the service status…</span>
          <Skeleton width="60%" />
          <Skeleton width="40%" />
        </div>
      </Panel>
    );
  }
  if (health.isError) {
    return (
      <Panel title="Analysis model in use">
        <ErrorState title="Could not reach the service status" error={health.error} onRetry={() => void health.refetch()} />
      </Panel>
    );
  }
  const h = health.data;
  const components = h.components ? HEALTH_COMPONENTS.filter((k) => k in h.components) : [];
  const stubs = new Set(h.stubComponents ?? []);
  return (
    <Panel title="Analysis model in use">
      <div className="stack">
        <dl className="kv" data-testid="model-in-use">
          <div className="kv-item">
            <dt>Severity model version</dt>
            <dd className="model-version">{h.modelVersion ?? MISSING}</dd>
          </div>
          <div className="kv-item">
            <dt>Service mode</dt>
            <dd>{modeText(h.mode)}</dd>
          </div>
          {h.mlReachable !== null && (
            <div className="kv-item">
              <dt>Analysis service</dt>
              <dd>{h.mlReachable ? 'Reachable' : 'Not reachable'}</dd>
            </div>
          )}
          {h.calibrated !== null && (
            <div className="kv-item">
              <dt>Probabilities calibrated</dt>
              <dd>{h.calibrated ? 'Yes' : 'No'}</dd>
            </div>
          )}
          {h.thresholds.qualityTunedOn && (
            <div className="kv-item">
              <dt>Quality thresholds tuned on</dt>
              <dd>{h.thresholds.qualityTunedOn}</dd>
            </div>
          )}
          {h.thresholds.policyTunedOn && (
            <div className="kv-item">
              <dt>Decision thresholds tuned on</dt>
              <dd>{h.thresholds.policyTunedOn}</dd>
            </div>
          )}
        </dl>
        <p className="text-sm muted">
          One analysis pipeline reads every photo; there is no model to choose. Each result records the model version
          that produced it.
        </p>
        {components.length > 0 && (
          <div className="stack-sm">
            <h3 className="subsection-title">Components loaded</h3>
            <ul className="component-list" data-testid="model-components">
              {components.map((k) =>
                h.components[k] && !stubs.has(k) ? (
                  <li key={k}>
                    <StatusLine status="ok">{COMPONENT_LABELS[k]}: released model loaded</StatusLine>
                  </li>
                ) : (
                  <li key={k}>
                    <StatusLine status="warn" icon={CircleDashed}>
                      {COMPONENT_LABELS[k]}: placeholder, no released model
                    </StatusLine>
                  </li>
                ),
              )}
            </ul>
          </div>
        )}
      </div>
    </Panel>
  );
}

/** What the pipeline is for, what it reads and what it returns (fixed facts of this system, not results). */
function TaskPanel() {
  return (
    <Panel title="Task, input and outputs">
      <dl className="spec-list">
        <div className="spec-item">
          <dt>Intended task</dt>
          <dd>ROP plus-disease severity scoring and referral support. Screening support only, not a diagnosis.</dd>
        </div>
        <div className="spec-item">
          <dt>Input</dt>
          <dd>
            One retinal photo (JPEG or PNG). Gestational age, birth weight, PMA and camera are stored for the record and
            report only; they do not change the AI result.
          </dd>
        </div>
        <div className="spec-item">
          <dt>Outputs</dt>
          <dd>
            <ul className="bullets">
              <li>Decision: {DECISION_PRIORITY.map((c) => DECISION_META[c].title).join('; ')}</li>
              <li>Signs of ROP (ridge or demarcation line) with a rough stage estimate</li>
              <li>Plus disease: vascular severity index (VSI) from 1 to 9</li>
              <li>Plus status probabilities: normal, pre-plus, plus</li>
              <li>Vessel measurements: tortuosity, width, density, branches</li>
              <li>Image overlays: vessels, ridge, heatmap</li>
              <li>Checks: photo quality, unusual image, bleeding</li>
            </ul>
          </dd>
        </div>
      </dl>
    </Panel>
  );
}

/** Models: the analysis pipeline in use (GET /api/health) and its evaluation (GET /api/model-card only). */
export default function Models() {
  const health = useHealth();
  const card = useModelCard();

  return (
    <div className="stack-lg">
      <PageHeader title="Models" subtitle="The analysis model in use and its evaluation, read from the model card" />

      <div className="grid-2">
        <ModelInUse health={health} />
        <TaskPanel />
      </div>

      <section className="stack" aria-labelledby="model-card-heading">
        <div className="stack-xs">
          <h2 id="model-card-heading" className="section-heading">
            Evaluation (model card)
          </h2>
          <p className="text-sm muted">
            Everything below comes from the model card file written by the evaluation scripts. Nothing is added or
            rounded beyond what the file contains.
          </p>
        </div>
        {card.isPending ? (
          <div className="stack-sm" role="status" aria-live="polite">
            <span className="sr-only">Loading the model card…</span>
            <Skeleton height="6rem" />
            <Skeleton height="6rem" />
          </div>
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
          <div className="model-card stack" data-testid="model-card">
            {orderedKeys(card.data.raw).map((key) => (
              <section key={key} className="panel" aria-labelledby={`mc-${key}`}>
                <div className="panel-header">
                  <h3 id={`mc-${key}`} className="panel-title">
                    {humanizeKey(key)}
                  </h3>
                </div>
                <div className="panel-body">
                  <CardValue name={key} value={card.data.raw[key]} level={0} />
                </div>
              </section>
            ))}
          </div>
        )}
      </section>

      <Disclaimer />
    </div>
  );
}
