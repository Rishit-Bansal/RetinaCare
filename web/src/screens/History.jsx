import { useEffect, useId, useState, useSyncExternalStore } from 'react';
import { Link } from 'react-router-dom';
import { DECISION_PRIORITY } from '../api/constants';
import { keys, useScreeningHistory } from '../api/hooks';
import { useQueryStore } from '../api/store';
import { Button, ButtonLink } from '../components/Button';
import { DecisionBadge } from '../components/DecisionBadge';
import { ChevronLeft, ChevronRight, ClipboardList, Loader, Plus, Search, X } from '../components/Icons';
import { Disclaimer, EmptyState, ErrorState, PageHeader, Panel, ScrollRegion, Skeleton } from '../components/ui';
import { decisionMeta } from '../lib/decision';
import { formatDateTime, MISSING, todayIso } from '../lib/format';
import '../styles/history.css';

const PAGE_SIZE = 20;
const SEARCH_DELAY_MS = 250;
const NO_DATES = { from: '', to: '' };

/** True while the cache is fetching `filters` (the previous page stays on screen meanwhile). */
function useIsRefreshing(filters) {
  const store = useQueryStore();
  const key = keys.history(filters);
  return useSyncExternalStore(store.subscribe, () => store.get(key).status === 'loading');
}

function HistoryTable({ rows }) {
  return (
    <ScrollRegion label="Screening sessions">
      <table className="data-table history-table" data-testid="history-table">
        <thead>
          <tr>
            <th scope="col">Date &amp; time</th>
            <th scope="col">Baby</th>
            <th scope="col" className="cell-num col-sm">
              Photos
            </th>
            <th scope="col">Result</th>
            <th scope="col" className="col-md">
              Operator
            </th>
            <th scope="col" className="col-lg">
              Model
            </th>
            <th scope="col" className="cell-actions">
              <span className="sr-only">Actions</span>
            </th>
          </tr>
        </thead>
        <tbody>
          {rows.map((s) => {
            const code = s.patient?.babyCode || MISSING;
            const patientId = s.patient?.id ?? s.patientId;
            const when = formatDateTime(s.date);
            const context = ` ${code}, ${when}`;
            return (
              <tr key={s.id}>
                <td className="tabular">{s.date ? <time dateTime={s.date}>{when}</time> : MISSING}</td>
                <td className="cell-strong">
                  {patientId ? (
                    <Link className="row-link" to={`/patients/${encodeURIComponent(patientId)}`}>
                      {code}
                    </Link>
                  ) : (
                    code
                  )}
                </td>
                <td className="cell-num col-sm">{s.images.length}</td>
                <td>
                  {s.summaryDecision ? <DecisionBadge code={s.summaryDecision} /> : <span className="muted">{MISSING}</span>}
                </td>
                <td className="col-md cell-muted">{s.operator || MISSING}</td>
                <td className="col-lg">
                  <span className="mono">{s.modelVersion || MISSING}</span>
                </td>
                <td className="cell-actions">
                  <Link className="row-link" to={`/screenings/${encodeURIComponent(s.id)}`}>
                    Open<span className="sr-only">{` session${context}`}</span>
                  </Link>
                  <Link className="row-link col-md" to={`/screenings/${encodeURIComponent(s.id)}/report`}>
                    Report<span className="sr-only">{` for${context}`}</span>
                  </Link>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </ScrollRegion>
  );
}

/**
 * Screening history: saved sessions (most recent first) with filters for baby code, result and dates, paged 20 at a
 * time. Opening a session shows its stored results; nothing is re-analysed.
 */
export default function History() {
  const ids = useId();
  const [search, setSearch] = useState('');
  const [query, setQuery] = useState('');
  const [decision, setDecision] = useState('');
  const [dates, setDates] = useState(NO_DATES);
  const [applied, setApplied] = useState(NO_DATES);
  const [page, setPage] = useState(0);
  const today = todayIso();

  // Debounce the baby-code search; a new search starts again at page 1.
  useEffect(() => {
    const next = search.trim();
    if (next === query) return undefined;
    const t = setTimeout(() => {
      setQuery(next);
      setPage(0);
    }, SEARCH_DELAY_MS);
    return () => clearTimeout(t);
  }, [search, query]);

  const rangeInvalid = Boolean(dates.from && dates.to && dates.from > dates.to);
  const filters = { limit: PAGE_SIZE, offset: page * PAGE_SIZE, query, decision, from: applied.from, to: applied.to };
  const history = useScreeningHistory(filters);
  const refreshing = useIsRefreshing(filters) && !history.isPending;
  const filtersActive = Boolean(search.trim() || decision || dates.from || dates.to);

  function changeDate(which, value) {
    const next = { ...dates, [which]: value };
    setDates(next);
    // An inverted range is shown as an error and not sent; the last valid range stays applied.
    if (!next.from || !next.to || next.from <= next.to) {
      setApplied(next);
      setPage(0);
    }
  }

  function clearFilters() {
    setSearch('');
    setQuery('');
    setDecision('');
    setDates(NO_DATES);
    setApplied(NO_DATES);
    setPage(0);
  }

  const rows = history.data?.screenings ?? [];
  const total = history.data?.total ?? 0;
  const start = total === 0 ? 0 : page * PAGE_SIZE + 1;
  const end = Math.min(total, page * PAGE_SIZE + rows.length);
  const anyFilterApplied = Boolean(query || decision || applied.from || applied.to);

  let body;
  if (history.isPending) {
    body = (
      <div className="panel-body stack-sm" role="status" aria-live="polite">
        <span className="sr-only">Loading screening sessions…</span>
        {[0, 1, 2, 3, 4].map((i) => (
          <Skeleton key={i} height="2.25rem" />
        ))}
      </div>
    );
  } else if (history.isError) {
    body = (
      <div className="panel-body">
        <ErrorState title="Could not load screening history" error={history.error} onRetry={() => void history.refetch()} />
      </div>
    );
  } else if (rows.length === 0 && !anyFilterApplied) {
    body = (
      <div className="panel-body">
        <EmptyState
          title="No screenings saved yet"
          icon={<ClipboardList className="icon" />}
          action={
            <ButtonLink to="/screenings/new" icon={<Plus className="icon" />}>
              Start new screening
            </ButtonLink>
          }
        >
          Saved screening sessions will be listed here, most recent first.
        </EmptyState>
      </div>
    );
  } else if (rows.length === 0) {
    body = (
      <div className="panel-body">
        <EmptyState
          title="No sessions match these filters"
          icon={<Search className="icon" />}
          action={
            <Button variant="secondary" icon={<X className="icon" />} onClick={clearFilters}>
              Clear filters
            </Button>
          }
        >
          Try another baby code, result or date range.
        </EmptyState>
      </div>
    );
  } else {
    body = (
      <div className={refreshing ? 'history-results is-refreshing' : 'history-results'}>
        <HistoryTable rows={rows} />
        <div className="table-footer">
          <span className="tabular" data-testid="history-range">
            Showing {start}–{end} of {total}
          </span>
          <nav aria-label="Pagination" className="history-pager">
            <Button
              variant="secondary"
              icon={<ChevronLeft className="icon" />}
              disabled={page === 0}
              onClick={() => setPage((p) => Math.max(0, p - 1))}
            >
              Previous
            </Button>
            <Button variant="secondary" disabled={end >= total} onClick={() => setPage((p) => p + 1)}>
              Next
              <ChevronRight className="icon" />
            </Button>
          </nav>
        </div>
      </div>
    );
  }

  let summary = null;
  if (history.data && !history.isError) {
    const noun = total === 1 ? 'session' : 'sessions';
    summary = anyFilterApplied ? `${total} ${noun} ${total === 1 ? 'matches' : 'match'}` : `${total} ${noun}`;
  }
  // Live status in the panel header: a subtle loading indicator while the previous rows stay visible.
  const status = (
    <p className="history-status text-sm muted" role="status" aria-live="polite">
      {refreshing ? (
        <>
          <Loader className="icon-sm spin" />
          <span>Updating results…</span>
        </>
      ) : (
        summary && <span>{summary}</span>
      )}
    </p>
  );

  return (
    <div className="history stack-lg">
      <PageHeader
        title="Screening history"
        subtitle="Saved screening sessions. Opening one shows its saved photos and results; nothing is re-analysed."
      />

      <Panel title="Screening sessions" flush actions={status}>
        <form className="toolbar" role="search" aria-label="Filter screening sessions" onSubmit={(e) => e.preventDefault()}>
          <div className="toolbar-field toolbar-grow">
            <label className="field-label" htmlFor={`${ids}-q`}>
              Baby code
            </label>
            <div className="history-search">
              <Search className="icon-sm history-search-icon" aria-hidden="true" />
              <input
                id={`${ids}-q`}
                className="field-input"
                type="search"
                autoComplete="off"
                spellCheck={false}
                placeholder="Search by baby code"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
              />
            </div>
          </div>
          <div className="toolbar-field history-field-result">
            <label className="field-label" htmlFor={`${ids}-d`}>
              Result
            </label>
            <select
              id={`${ids}-d`}
              className="field-input"
              value={decision}
              onChange={(e) => {
                setDecision(e.target.value);
                setPage(0);
              }}
            >
              <option value="">All results</option>
              {DECISION_PRIORITY.map((code) => (
                <option key={code} value={code}>
                  {decisionMeta(code).title}
                </option>
              ))}
            </select>
          </div>
          <div className="toolbar-field history-field-date">
            <label className="field-label" htmlFor={`${ids}-from`}>
              From
            </label>
            <input
              id={`${ids}-from`}
              className="field-input"
              type="date"
              max={dates.to && dates.to < today ? dates.to : today}
              value={dates.from}
              onChange={(e) => changeDate('from', e.target.value)}
            />
          </div>
          <div className="toolbar-field history-field-date">
            <label className="field-label" htmlFor={`${ids}-to`}>
              To
            </label>
            <input
              id={`${ids}-to`}
              className="field-input"
              type="date"
              min={dates.from || undefined}
              max={today}
              value={dates.to}
              aria-invalid={rangeInvalid || undefined}
              aria-describedby={rangeInvalid ? `${ids}-range-error` : undefined}
              onChange={(e) => changeDate('to', e.target.value)}
            />
          </div>
          {filtersActive && (
            <div className="toolbar-field">
              <Button variant="ghost" icon={<X className="icon" />} onClick={clearFilters}>
                Clear filters
              </Button>
            </div>
          )}
          {rangeInvalid && (
            <p id={`${ids}-range-error`} className="field-error history-range-error" role="alert">
              “To” must be the same as or after “From”. The previous date range is still applied.
            </p>
          )}
        </form>
        {body}
      </Panel>

      <Disclaimer />
    </div>
  );
}
