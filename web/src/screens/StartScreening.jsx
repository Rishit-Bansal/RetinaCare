import { useEffect, useId, useState } from 'react';
import { Navigate, useNavigate, useSearchParams } from 'react-router-dom';
import { usePatientPage } from '../api/hooks';
import { Button, ButtonLink } from '../components/Button';
import { RegisterBabyForm } from '../components/RegisterBabyForm';
import { EmptyState, ErrorState, PageHeader, Panel, Skeleton } from '../components/ui';
import { formatDate, formatGrams, formatWeeks } from '../lib/format';
import '../styles/patients.css';

const SHOWN = 10;
const screenPath = (id) => `/patients/${encodeURIComponent(id)}/screen`;

/** `value`, updated only after it stopped changing for `ms`. */
function useDebounced(value, ms) {
  const [debounced, setDebounced] = useState(value);
  useEffect(() => {
    const t = setTimeout(() => setDebounced(value), ms);
    return () => clearTimeout(t);
  }, [value, ms]);
  return debounced;
}

function FindBaby() {
  const [query, setQuery] = useState('');
  const debounced = useDebounced(query, 250);
  const term = debounced.trim();
  // The API sorts every baby by latest screening, so the first page is the most recently screened.
  const search = usePatientPage({ query: term, limit: SHOWN, offset: 0 });
  const searchId = useId();
  const shown = search.data?.patients ?? [];
  const total = search.data?.total ?? 0;
  const babies = shown;

  let list;
  if (search.isError && !search.data) {
    list = <ErrorState title="Could not load the babies" error={search.error} onRetry={() => void search.refetch()} />;
  } else if (search.isPending) {
    list = (
      <div className="stack-sm" aria-hidden="true">
        <Skeleton height="3.5rem" />
        <Skeleton height="3.5rem" />
        <Skeleton height="3.5rem" />
      </div>
    );
  } else if (babies.length === 0) {
    list = (
      <EmptyState
        title={term ? `No baby matches “${term}”` : 'No babies registered yet'}
        action={
          term ? (
            <Button variant="secondary" onClick={() => setQuery('')}>
              Clear search
            </Button>
          ) : undefined
        }
      >
        {term ? 'Check the code, or register the baby with the form on this page.' : 'Register the first baby with the form on this page.'}
      </EmptyState>
    );
  } else {
    list = (
      <>
        <ul className="pick-list" data-testid="baby-pick-list">
          {shown.map((p) => (
            <li key={p.id} className="pick-item">
              <div className="pick-text">
                <p className="strong truncate">{p.babyCode}</p>
                <p className="text-sm muted">
                  GA {formatWeeks(p.gaWeeks)} · BW {formatGrams(p.bwGrams)} ·{' '}
                  {p.latestScreening ? `last screened ${formatDate(p.latestScreening.date)}` : 'Not screened yet'}
                </p>
              </div>
              <ButtonLink to={screenPath(p.id)} variant="secondary" className="btn-compact">
                Screen this baby<span className="sr-only"> ({p.babyCode})</span>
              </ButtonLink>
            </li>
          ))}
        </ul>
        {total > SHOWN && (
          <p className="text-sm muted">
            Showing {SHOWN} of {total} babies. Search by code to find others.
          </p>
        )}
      </>
    );
  }

  return (
    <Panel title="Find a registered baby" className="start-option">
      <div className="stack">
        <div>
          <label htmlFor={searchId} className="field-label">
            Search by baby code
          </label>
          <input
            id={searchId}
            type="search"
            className="field-input"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            autoComplete="off"
            spellCheck={false}
          />
          <p className="field-hint">Most recently screened babies first.</p>
        </div>
        <p className="sr-only" role="status" aria-live="polite">
          {search.isPending ? 'Loading babies…' : search.data ? `${total} found` : ''}
        </p>
        {list}
      </div>
    </Panel>
  );
}

/** New screening: choose a registered baby or register a new one, then continue in the screening workspace. */
export default function StartScreening() {
  const [params] = useSearchParams();
  const navigate = useNavigate();
  const preselected = params.get('patient');

  // Old links (/screenings/new?patient=<id>) go straight to that baby's workspace.
  if (preselected) return <Navigate replace to={screenPath(preselected)} />;

  return (
    <div className="stack-lg">
      <PageHeader
        title="New screening"
        subtitle="Choose the baby to screen. You can add as many photos as you need on the next page."
      />
      <div className="start-grid">
        <FindBaby />
        <Panel title="Register a new baby" className="start-option">
          <div className="stack">
            <p className="text-sm muted">First screening for this baby? Register them, then add photos straight away.</p>
            <RegisterBabyForm
              submitLabel="Register and start screening"
              onRegistered={(patient) => navigate(screenPath(patient.id))}
            />
          </div>
        </Panel>
      </div>
    </div>
  );
}
