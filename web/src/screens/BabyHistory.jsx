import { useParams } from 'react-router-dom';
import { usePatient } from '../api/hooks';
import { ButtonLink } from '../components/Button';
import VsiTrendChart from '../components/charts/VsiTrendChart';
import { Plus } from '../components/Icons';
import { ScreeningList } from '../components/ScreeningList';
import { DemoTag, EmptyState, ErrorState, PageHeading, PageSkeleton, ScrollRegion } from '../components/ui';
import { formatDate, formatGrams, formatVsi, formatWeeks } from '../lib/format';
import { vsiZone } from '../lib/vsi';

/** Screen 6 — Baby history: VSI trend over PMA/date and the list of screenings. */
export default function BabyHistory() {
  const { id = '' } = useParams();
  const patient = usePatient(id);

  if (patient.isPending) {
    return (
      <div className="stack-lg">
        <PageHeading title="Baby history">Baby history</PageHeading>
        <PageSkeleton label="Loading the history" />
      </div>
    );
  }
  if (patient.isError) {
    return (
      <div className="stack-lg">
        <PageHeading title="Baby history">Baby history</PageHeading>
        <ErrorState title="Could not load this baby" error={patient.error} onRetry={() => void patient.refetch()} />
      </div>
    );
  }

  const p = patient.data;
  const trend = p.vsiTrend;
  // Demo (STUB-model) scores are not real model outputs: list them in the table with a tag, never plot them.
  const plotted = trend.filter((t) => !t.demo);
  const demoCount = trend.length - plotted.length;

  return (
    <div className="stack-xl">
      <PageHeading title={`History · ${p.babyCode}`} subtitle={`GA at birth ${formatWeeks(p.gaWeeks)} · birth weight ${formatGrams(p.bwGrams)}`}>
        {p.babyCode}
      </PageHeading>

      <section aria-labelledby="trend-heading" className="card card-pad stack">
        <h2 id="trend-heading" className="section-heading">
          VSI over time
        </h2>
        {trend.length === 0 ? (
          <EmptyState title="No scores yet">A trend appears after the first readable screening.</EmptyState>
        ) : (
          <>
            {plotted.length > 0 && (
              <>
                <VsiTrendChart points={plotted} />
                <p className="text-sm muted">
                  Shaded bands: normal (1–3), pre-plus (3–7) and plus (7–9) zones of the index. Each point is the highest
                  VSI among the readable photos of that visit.
                </p>
              </>
            )}
            {demoCount > 0 && (
              <p className="text-sm muted" data-testid="trend-demo-note">
                {demoCount === 1 ? '1 visit has' : `${demoCount} visits have`} demo results from untrained (stub) models.
                They are listed below with a “Demo — not trained” tag and are not plotted.
              </p>
            )}
            <ScrollRegion label="VSI by visit">
              <table className="table" data-testid="trend-table">
                <caption className="sr-only">VSI by visit</caption>
                <thead>
                  <tr>
                    <th scope="col">Visit date</th>
                    <th scope="col">PMA</th>
                    <th scope="col">VSI</th>
                  </tr>
                </thead>
                <tbody>
                  {trend.map((t, i) => (
                    <tr key={`${t.screeningId ?? i}`}>
                      <td>{formatDate(t.date)}</td>
                      <td>{formatWeeks(t.pmaWeeks)}</td>
                      <td className="strong tabular">
                        {formatVsi(t.vsi)} <span className="normal-weight muted">({vsiZone(t.vsi).label.toLowerCase()} zone)</span>
                        {t.demo && <DemoTag className="ml-2" />}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </ScrollRegion>
          </>
        )}
      </section>

      <section aria-labelledby="screenings-heading" className="stack">
        <h2 id="screenings-heading" className="section-heading">
          Screenings
        </h2>
        {p.screenings.length === 0 ? <EmptyState title="No screenings yet" /> : <ScreeningList screenings={p.screenings} showBaby={false} />}
      </section>

      <div className="actions-end">
        <ButtonLink to={`/screenings/new?patient=${encodeURIComponent(p.id)}`} size="lg" icon={<Plus className="icon" />}>
          New screening for {p.babyCode}
        </ButtonLink>
      </div>
    </div>
  );
}
