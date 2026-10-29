import { useEffect, useId, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { usePatientPage } from '../api/hooks';
import { Button, ButtonLink } from '../components/Button';
import { DecisionBadge } from '../components/DecisionBadge';
import { Plus, Search, UserPlus } from '../components/Icons';
import { RegisterBabyDialog } from '../components/RegisterBabyDialog';
import { useToast } from '../components/Toast';
import { DemoTag, Disclaimer, EmptyState, ErrorState, PageHeader, Panel, ScrollRegion, Skeleton } from '../components/ui';
import { formatDate, formatGrams, formatWeeks, MISSING } from '../lib/format';
import '../styles/patients.css';

/** `value`, updated only after it stopped changing for `ms` (search as you type without a request per key). */
function useDebounced(value, ms) {
  const [debounced, setDebounced] = useState(value);
  useEffect(() => {
    const t = setTimeout(() => setDebounced(value), ms);
    return () => clearTimeout(t);
  }, [value, ms]);
  return debounced;
}

const PAGE_SIZE = 25;
const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;
const countLabel = (n, term) => {
  if (term) return n === 1 ? '1 match' : `${n} matches`;
  return n === 1 ? '1 baby' : `${n} babies`;
};
const count = (n) => (typeof n === 'number' ? n : MISSING);
const recordPath = (p) => `/patients/${encodeURIComponent(p.id)}`;
const screenPath = (p) => `/patients/${encodeURIComponent(p.id)}/screen`;

function SkeletonRows() {
  return Array.from({ length: 4 }, (_, i) => (
    <tr key={i}>
      <td>
        <Skeleton width="6rem" />
      </td>
      <td className="col-md">
        <Skeleton width="4rem" />
      </td>
      <td className="col-md registry-col-wide">
        <Skeleton width="3.5rem" />
      </td>
      <td className="col-md">
        <Skeleton width="2rem" />
      </td>
      <td className="col-lg">
        <Skeleton width="2rem" />
      </td>
      <td className="col-sm">
        <Skeleton width="5rem" />
      </td>
      <td className="col-sm">
        <Skeleton width="8rem" height="1.75rem" />
      </td>
      <td>
        <Skeleton width="7rem" height="2.5rem" />
      </td>
    </tr>
  ));
}

function LatestResult({ screening }) {
  if (!screening?.summaryDecision) return <span className="muted">{MISSING}</span>;
  return (
    <span className="registry-result">
      <DecisionBadge code={screening.summaryDecision} />
      {screening.demoMode && <DemoTag />}
    </span>
  );
}

function PatientRow({ p }) {
  const latest = p.latestScreening;
  return (
    <tr>
      <th scope="row" className="registry-code">
        <Link to={recordPath(p)} className="row-link">
          {p.babyCode}
        </Link>
        {/* Phones: the hidden columns fold into a short summary under the code. */}
        <span className="registry-sub">
          <span className="muted">
            {plural(p.screeningCount ?? 0, 'screening')} · {latest ? `last ${formatDate(latest.date)}` : 'Not screened yet'}
          </span>
          {latest?.summaryDecision && <LatestResult screening={latest} />}
        </span>
      </th>
      <td className="col-md tabular">{formatWeeks(p.gaWeeks)}</td>
      <td className="col-md registry-col-wide tabular">{formatGrams(p.bwGrams)}</td>
      <td className="col-md cell-num">{count(p.screeningCount)}</td>
      <td className="col-lg cell-num">{count(p.imageCount)}</td>
      <td className="col-sm">
        {latest ? <time dateTime={latest.date ?? undefined}>{formatDate(latest.date)}</time> : <span className="muted">Not screened yet</span>}
      </td>
      <td className="col-sm">
        <LatestResult screening={latest} />
      </td>
      <td className="registry-actions-cell">
        <div className="registry-actions">
          <ButtonLink to={recordPath(p)} variant="secondary" className="btn-compact">
            Open record<span className="sr-only"> of {p.babyCode}</span>
          </ButtonLink>
          <ButtonLink to={screenPath(p)} variant="ghost" className="btn-compact">
            New screening<span className="sr-only"> for {p.babyCode}</span>
          </ButtonLink>
        </div>
      </td>
    </tr>
  );
}

/** Babies registry: search by baby code, counts, last screening and latest result; register a new baby. */
export default function Patients() {
  const navigate = useNavigate();
  const { notify } = useToast();
  const [query, setQuery] = useState('');
  const debounced = useDebounced(query, 250);
  const [offset, setOffset] = useState(0);
  const [lastTerm, setLastTerm] = useState('');
  const term = debounced.trim();
  // A new search starts again at the first page.
  if (term !== lastTerm) {
    setLastTerm(term);
    setOffset(0);
  }
  const search = usePatientPage({ query: term, limit: PAGE_SIZE, offset: term === lastTerm ? offset : 0 });
  const [registering, setRegistering] = useState(false);
  const searchId = useId();

  const patients = search.data?.patients ?? [];
  const total = search.data?.total ?? 0;
  const openRegister = () => setRegistering(true);

  const onRegistered = (patient) => {
    setRegistering(false);
    notify(`${patient.babyCode} registered`, 'Use “New screening” to add photos for this baby.');
    navigate(recordPath(patient));
  };

  let body;
  if (search.isError && !search.data) {
    body = (
      <div className="panel-body">
        <ErrorState title="Could not load the babies" error={search.error} onRetry={() => void search.refetch()} />
      </div>
    );
  } else if (!search.isPending && patients.length === 0) {
    body = (
      <div className="panel-body">
        {term ? (
          <EmptyState
            title={`No baby matches “${term}”`}
            icon={<Search className="icon" />}
            action={
              <Button variant="secondary" onClick={() => setQuery('')}>
                Clear search
              </Button>
            }
          >
            Check the code on the NICU chart, or register the baby if this is their first screening.
          </EmptyState>
        ) : (
          <EmptyState
            title="No babies registered yet"
            icon={<UserPlus className="icon" />}
            action={
              <Button onClick={openRegister} icon={<Plus className="icon" />}>
                Register baby
              </Button>
            }
          >
            Register a baby with the code used on the NICU chart to start screening.
          </EmptyState>
        )}
      </div>
    );
  } else {
    body = (
      <ScrollRegion label="Registered babies">
        <table className="data-table registry-table" aria-busy={search.isPending || undefined}>
          <caption className="sr-only">Registered babies{term ? ` matching “${term}”` : ''}</caption>
          <thead>
            <tr>
              <th scope="col">Baby code</th>
              <th scope="col" className="col-md">
                GA at birth
              </th>
              <th scope="col" className="col-md registry-col-wide">
                Birth weight
              </th>
              <th scope="col" className="col-md cell-num">
                Screenings
              </th>
              <th scope="col" className="col-lg cell-num">
                Photos
              </th>
              <th scope="col" className="col-sm">
                Last screening
              </th>
              <th scope="col" className="col-sm">
                Latest result
              </th>
              <th scope="col">
                <span className="sr-only">Actions</span>
              </th>
            </tr>
          </thead>
          <tbody>{search.isPending ? <SkeletonRows /> : patients.map((p) => <PatientRow key={p.id} p={p} />)}</tbody>
        </table>
      </ScrollRegion>
    );
  }

  return (
    <div className="stack-lg">
      <PageHeader
        title="Babies"
        subtitle="Registered babies and their screening history"
        actions={
          <Button onClick={openRegister} icon={<Plus className="icon" />}>
            Register baby
          </Button>
        }
      />

      <Panel
        title={term ? 'Search results' : 'All babies'}
        flush
        actions={
          search.data && (
            <span className="text-sm muted" data-testid="registry-count">
              {countLabel(total, term)}
            </span>
          )
        }
      >
        <div className="toolbar">
          <div className="toolbar-field toolbar-grow">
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
          </div>
        </div>
        <p className="sr-only" role="status" aria-live="polite">
          {search.isPending ? 'Loading babies…' : search.data ? `${total} found` : ''}
        </p>
        {body}
        {total > PAGE_SIZE && patients.length > 0 && (
          <div className="table-footer" data-testid="registry-pager">
            <span>
              Showing {offset + 1}–{offset + patients.length} of {total}
            </span>
            <span className="registry-pager-buttons">
              <Button variant="secondary" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}>
                Previous
              </Button>
              <Button variant="secondary" disabled={offset + PAGE_SIZE >= total} onClick={() => setOffset(offset + PAGE_SIZE)}>
                Next
              </Button>
            </span>
          </div>
        )}
      </Panel>

      <Disclaimer />

      <RegisterBabyDialog open={registering} onClose={() => setRegistering(false)} onRegistered={onRegistered} />
    </div>
  );
}
