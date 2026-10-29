import { lazy, Suspense } from 'react';
import { useParams } from 'react-router-dom';
import { isApiError } from '../api/client';
import { usePatient } from '../api/hooks';
import { ButtonLink } from '../components/Button';
import { ArrowLeft, ClipboardList, Plus } from '../components/Icons';
import { ScreeningList } from '../components/ScreeningList';
import { DemoTag, Disclaimer, EmptyState, ErrorState, PageHeader, PageSkeleton, Panel, Skeleton } from '../components/ui';
import { formatDate, formatGrams, formatVsi, formatWeeks, MISSING } from '../lib/format';
import { vsiZone } from '../lib/vsi';
import '../styles/patients.css';

/* The SVG chart is its own chunk: babies without a plotted score never download it. */
const VsiTrendChart = lazy(() => import('../components/charts/VsiTrendChart'));

const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;

function RecordMeta({ p }) {
  const screenings = p.screeningCount ?? p.screenings.length;
  const photos = p.imageCount ?? p.screenings.reduce((n, s) => n + s.images.length, 0);
  const items = [
    ['GA at birth', formatWeeks(p.gaWeeks)],
    ['Birth weight', formatGrams(p.bwGrams)],
    ['Registered', formatDate(p.createdAt)],
    ['Screenings', String(screenings)],
    ['Photos', String(photos)],
  ];
  return (
    <dl className="record-meta" data-testid="record-meta">
      {items.map(([label, value]) => (
        <div key={label} className="record-meta-item">
          <dt>{label}</dt>
          <dd>{value}</dd>
        </div>
      ))}
    </dl>
  );
}

/**
 * VSI over the visits. Demo (STUB-model) scores are not real model outputs: they are listed in the table with a tag
 * and never plotted. Real scores from different model versions are plotted together with a note saying so.
 */
function TrendPanel({ p }) {
  const trend = p.vsiTrend;
  const plotted = trend.filter((t) => !t.demo);
  const demoCount = trend.length - plotted.length;
  const versionOf = new Map(p.screenings.map((s) => [s.id, s.modelVersion]));
  const versions = [...new Set(plotted.map((t) => versionOf.get(t.screeningId)).filter(Boolean))];

  return (
    <Panel title="Vascular severity index over time">
      <div className="stack">
        {plotted.length > 0 && (
          <>
            <Suspense fallback={<Skeleton height="16rem" />}>
              <VsiTrendChart points={plotted} />
            </Suspense>
            <p className="text-sm muted">
              Shaded bands: normal (1–3), pre-plus (3–7) and plus (7–9) zones of the index. Each point is the highest VSI
              among the readable photos of that session.
            </p>
          </>
        )}
        {versions.length > 1 && (
          <p className="text-sm muted" data-testid="trend-version-note">
            The plotted scores come from {versions.length} model versions ({versions.join(', ')}). Compare them with care.
          </p>
        )}
        {demoCount > 0 && (
          <p className="text-sm muted" data-testid="trend-demo-note">
            {demoCount === 1 ? '1 visit has' : `${demoCount} visits have`} demo results from untrained (stub) models. They
            are listed below with a “Demo — not trained” tag and are not plotted.
          </p>
        )}
        <div className="record-trend-table" role="region" aria-label="VSI by visit" tabIndex={0}>
          <table className="data-table" data-testid="trend-table">
            <caption className="sr-only">VSI by visit</caption>
            <thead>
              <tr>
                <th scope="col">Visit date</th>
                <th scope="col">PMA</th>
                <th scope="col">VSI</th>
                <th scope="col" className="col-md">
                  Model
                </th>
              </tr>
            </thead>
            <tbody>
              {trend.map((t, i) => (
                <tr key={`${t.screeningId ?? i}`}>
                  <td>{formatDate(t.date)}</td>
                  <td>{formatWeeks(t.pmaWeeks)}</td>
                  <td className="tabular">
                    <span className="strong">{formatVsi(t.vsi)}</span>{' '}
                    <span className="muted">({vsiZone(t.vsi).label.toLowerCase()} zone)</span>
                    {t.demo && <DemoTag className="ml-2" />}
                  </td>
                  <td className="col-md cell-muted">{versionOf.get(t.screeningId) ?? MISSING}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </Panel>
  );
}

/** Baby record: details, VSI trend and every screening session with its per-photo results. */
export default function PatientRecord() {
  const { id = '' } = useParams();
  const patient = usePatient(id);
  const p = patient.data;
  const notFound = patient.isError && isApiError(patient.error) && patient.error.status === 404;
  const screenTo = `/patients/${encodeURIComponent(id)}/screen`;

  const header = (
    <PageHeader
      title={p ? p.babyCode : notFound ? 'Baby not found' : 'Baby record'}
      docTitle={p ? `${p.babyCode} · Baby record` : undefined}
      breadcrumbs={[{ label: 'Babies', to: '/patients' }, { label: p ? p.babyCode : 'Baby record' }]}
      meta={p ? <RecordMeta p={p} /> : undefined}
      actions={
        p ? (
          <ButtonLink to={screenTo} icon={<Plus className="icon" />}>
            New screening
          </ButtonLink>
        ) : undefined
      }
    />
  );

  let content;
  if (patient.isPending) {
    content = <PageSkeleton label="Loading the baby record" />;
  } else if (notFound) {
    content = (
      <EmptyState
        title="We could not find that baby"
        action={
          <ButtonLink to="/patients" variant="secondary" icon={<ArrowLeft className="icon" />}>
            Back to babies
          </ButtonLink>
        }
      >
        The link may be out of date, or the baby was registered under a different code.
      </EmptyState>
    );
  } else if (patient.isError) {
    content = <ErrorState title="Could not load this baby" error={patient.error} onRetry={() => void patient.refetch()} />;
  } else {
    const n = p.screenings.length;
    content = (
      <>
        {p.vsiTrend.length > 0 && <TrendPanel p={p} />}
        <Panel title="Screening sessions" actions={n > 0 && <span className="text-sm muted">{plural(n, 'session')}, newest first</span>}>
          {n === 0 ? (
            <EmptyState
              title="No screenings yet"
              icon={<ClipboardList className="icon" />}
              action={
                <ButtonLink to={screenTo} icon={<Plus className="icon" />}>
                  Start the first screening
                </ButtonLink>
              }
            >
              Results and the VSI trend appear here after the first screening.
            </EmptyState>
          ) : (
            <ScreeningList screenings={p.screenings} />
          )}
        </Panel>
        <Disclaimer />
      </>
    );
  }

  return (
    <div className="stack-lg">
      {header}
      {content}
    </div>
  );
}
