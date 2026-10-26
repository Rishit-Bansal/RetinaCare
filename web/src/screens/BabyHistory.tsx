import { lazy, Suspense } from 'react';
import { useParams } from 'react-router-dom';
import { Plus } from 'lucide-react';
import { usePatient } from '../api/queries';
import { ButtonLink } from '../components/Button';
import { ScreeningList } from '../components/ScreeningList';
import { DemoTag, EmptyState, ErrorState, PageHeading, PageSkeleton, ScrollRegion, Skeleton } from '../components/ui';
import { formatDate, formatGrams, formatVsi, formatWeeks } from '../lib/format';
import { vsiZone } from '../lib/vsi';

const VsiTrendChart = lazy(() => import('../components/charts/VsiTrendChart'));

/** Screen 6 — Baby history: VSI trend over PMA/date and the list of screenings. */
export default function BabyHistory() {
  const { id = '' } = useParams();
  const patient = usePatient(id);

  if (patient.isPending) {
    return (
      <div className="space-y-6">
        <PageHeading title="Baby history">Baby history</PageHeading>
        <PageSkeleton label="Loading the history" />
      </div>
    );
  }
  if (patient.isError) {
    return (
      <div className="space-y-6">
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
    <div className="space-y-8">
      <PageHeading title={`History · ${p.babyCode}`} subtitle={`GA at birth ${formatWeeks(p.gaWeeks)} · birth weight ${formatGrams(p.bwGrams)}`}>
        {p.babyCode}
      </PageHeading>

      <section aria-labelledby="trend-heading" className="card space-y-4 p-4 sm:p-6">
        <h2 id="trend-heading" className="text-xl font-semibold text-ink">
          VSI over time
        </h2>
        {trend.length === 0 ? (
          <EmptyState title="No scores yet">A trend appears after the first readable screening.</EmptyState>
        ) : (
          <>
            {plotted.length > 0 && (
              <>
                <Suspense fallback={<Skeleton className="h-64 w-full" />}>
                  <VsiTrendChart points={plotted} />
                </Suspense>
                <p className="text-sm text-muted">
                  Shaded bands: normal (1–3), pre-plus (3–7) and plus (7–9) zones of the index. Each point is the highest
                  VSI among the readable photos of that visit.
                </p>
              </>
            )}
            {demoCount > 0 && (
              <p className="text-sm text-muted" data-testid="trend-demo-note">
                {demoCount === 1 ? '1 visit has' : `${demoCount} visits have`} demo results from untrained (stub) models.
                They are listed below with a “Demo — not trained” tag and are not plotted.
              </p>
            )}
            <ScrollRegion label="VSI by visit">
              <table className="w-full text-left text-sm" data-testid="trend-table">
                <caption className="sr-only">VSI by visit</caption>
                <thead>
                  <tr className="border-b border-line text-muted">
                    <th scope="col" className="py-2 pr-4 font-medium">
                      Visit date
                    </th>
                    <th scope="col" className="py-2 pr-4 font-medium">
                      PMA
                    </th>
                    <th scope="col" className="py-2 font-medium">
                      VSI
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {trend.map((t, i) => (
                    <tr key={`${t.screeningId ?? i}`} className="border-b border-line last:border-0">
                      <td className="py-2 pr-4 text-ink">{formatDate(t.date)}</td>
                      <td className="py-2 pr-4 text-ink">{formatWeeks(t.pmaWeeks)}</td>
                      <td className="py-2 font-semibold tabular-nums text-ink">
                        {formatVsi(t.vsi)} <span className="font-normal text-muted">({vsiZone(t.vsi).label.toLowerCase()} zone)</span>
                        {t.demo && <DemoTag className="ml-2 align-middle" />}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </ScrollRegion>
          </>
        )}
      </section>

      <section aria-labelledby="screenings-heading" className="space-y-4">
        <h2 id="screenings-heading" className="text-xl font-semibold text-ink">
          Screenings
        </h2>
        {p.screenings.length === 0 ? (
          <EmptyState title="No screenings yet" />
        ) : (
          <ScreeningList screenings={p.screenings} showBaby={false} />
        )}
      </section>

      <div className="flex justify-end">
        <ButtonLink to={`/screenings/new?patient=${encodeURIComponent(p.id)}`} size="lg" icon={<Plus aria-hidden="true" className="h-5 w-5" />}>
          New screening for {p.babyCode}
        </ButtonLink>
      </div>
    </div>
  );
}
