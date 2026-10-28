import { useMe, useRecentScreenings } from '../api/hooks';
import { ButtonLink } from '../components/Button';
import { Plus } from '../components/Icons';
import { ScreeningList } from '../components/ScreeningList';
import { EmptyState, ErrorState, PageHeading, Skeleton } from '../components/ui';

/** Screen 2 — Home: one primary action ("New screening") and the recent screenings. */
export default function Home() {
  const me = useMe();
  const recent = useRecentScreenings(10);
  const name = me.data?.name?.split(' ')[0];

  return (
    <div className="stack-xl">
      <PageHeading title="Home" subtitle="Start a screening or open a recent one.">
        {name ? `Hello, ${name}` : 'Screenings'}
      </PageHeading>

      <section className="card card-pad-lg" aria-label="Start">
        <ButtonLink to="/screenings/new" size="lg" block icon={<Plus className="icon-md" />}>
          New screening
        </ButtonLink>
        <p className="text-sm muted center mt-3">Baby → visit → photos. About two minutes.</p>
      </section>

      <section aria-labelledby="recent-heading" className="stack">
        <h2 id="recent-heading" className="section-heading">
          Recent screenings
        </h2>
        {recent.isPending ? (
          <div className="stack-sm" role="status" aria-live="polite">
            <span className="sr-only">Loading recent screenings…</span>
            {[0, 1, 2].map((i) => (
              <Skeleton key={i} height="4.5rem" className="skeleton-card" />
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
