import { Plus } from 'lucide-react';
import { useMe, useRecentScreenings } from '../api/queries';
import { ButtonLink } from '../components/Button';
import { ScreeningList } from '../components/ScreeningList';
import { EmptyState, ErrorState, PageHeading, Skeleton } from '../components/ui';

/** Screen 2 — Home: one primary action ("New screening") and the recent screenings. */
export default function Home() {
  const me = useMe();
  const recent = useRecentScreenings(10);
  const name = me.data?.name?.split(' ')[0];

  return (
    <div className="space-y-8">
      <PageHeading title="Home" subtitle="Start a screening or open a recent one.">
        {name ? `Hello, ${name}` : 'Screenings'}
      </PageHeading>

      <section className="card p-6" aria-label="Start">
        <ButtonLink to="/screenings/new" size="lg" block icon={<Plus aria-hidden="true" className="h-6 w-6" />}>
          New screening
        </ButtonLink>
        <p className="mt-3 text-center text-sm text-muted">Baby → visit → photos. About two minutes.</p>
      </section>

      <section aria-labelledby="recent-heading" className="space-y-4">
        <h2 id="recent-heading" className="text-xl font-semibold text-ink">
          Recent screenings
        </h2>
        {recent.isPending ? (
          <div className="space-y-2" role="status" aria-live="polite">
            <span className="sr-only">Loading recent screenings…</span>
            {[0, 1, 2].map((i) => (
              <Skeleton key={i} className="h-[4.5rem] w-full rounded-card" />
            ))}
          </div>
        ) : recent.isError ? (
          <ErrorState title="Could not load recent screenings" error={recent.error} onRetry={() => void recent.refetch()} />
        ) : recent.data.length === 0 ? (
          <EmptyState title="No screenings yet">Your screenings will appear here.</EmptyState>
        ) : (
          <ScreeningList screenings={recent.data} />
        )}
      </section>
    </div>
  );
}
