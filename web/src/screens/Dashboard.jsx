import { Link } from 'react-router-dom';
import { DECISION_PRIORITY } from '../api/constants';
import { usePatientSearch, useScreeningHistory, useStats } from '../api/hooks';
import { ButtonLink } from '../components/Button';
import { DecisionBadge } from '../components/DecisionBadge';
import { ArrowRight, ClipboardList, History, Plus, UserPlus, Users } from '../components/Icons';
import { Disclaimer, EmptyState, ErrorState, PageHeader, Panel, ScrollRegion, Skeleton } from '../components/ui';
import { decisionMeta, toneClass } from '../lib/decision';
import { formatDate, formatDateTime, MISSING } from '../lib/format';
import '../styles/dashboard.css';

const RECENT_LIMIT = 8;
const RECENT_BABIES = 5;
/** Session results that need a specialist (the "Referred or not sure" tile). */
const NEEDS_SPECIALIST = ['REFER_URGENT', 'REFER_REVIEW', 'NOT_SURE'];

const isNumber = (v) => typeof v === 'number' && Number.isFinite(v);
const count = (v) => (isNumber(v) ? v.toLocaleString() : MISSING);

/** Latest result as a compact chip (icon + words), or a dash when the session has no result. */
function ResultChip({ code }) {
  const meta = code ? decisionMeta(code) : null;
  if (!meta) return <span className="muted">{MISSING}</span>;
  const Icon = meta.icon;
  return (
    <span className={`chip ${toneClass(meta.status)}`} data-decision={code}>
      <Icon className="icon-sm tone-icon" strokeWidth={2.5} />
      <span>{meta.title}</span>
    </span>
  );
}

function Metric({ label, value, note, testId }) {
  return (
    <div className="stat" data-testid={testId}>
      <dt className="stat-label">{label}</dt>
      <dd className="stat-value">{value}</dd>
      {note && <dd className="stat-note">{note}</dd>}
    </div>
  );
}

/** The four headline counts, straight from GET /stats. */
function Metrics({ stats }) {
  if (stats.isPending) {
    return (
      <div className="stats" role="status" aria-live="polite">
        <span className="sr-only">Loading summary figures…</span>
        {[0, 1, 2, 3].map((i) => (
          <div key={i} className="stat" aria-hidden="true">
            <Skeleton width="60%" height="1rem" />
            <Skeleton width="35%" height="2rem" />
            <Skeleton width="80%" height="0.75rem" />
          </div>
        ))}
      </div>
    );
  }
  if (stats.isError) {
    return <ErrorState title="Could not load the summary figures" error={stats.error} onRetry={() => void stats.refetch()} />;
  }
  const s = stats.data;
  const referred = NEEDS_SPECIALIST.reduce((n, code) => n + (s.byDecision?.[code] ?? 0), 0);
  return (
    <dl className="stats">
      <Metric testId="stat-patients" label="Babies registered" value={count(s.patients)} />
      <Metric
        testId="stat-screenings"
        label="Screening sessions"
        value={count(s.screenings)}
        note={isNumber(s.screeningsLast7Days) ? `${s.screeningsLast7Days.toLocaleString()} in the last 7 days` : null}
      />
      <Metric
        testId="stat-images"
        label="Photos analysed"
        value={count(s.images)}
        note="Current photos, retakes counted once"
      />
      <Metric
        testId="stat-referred"
        label="Referred or not sure"
        value={count(referred)}
        note="Sessions whose most urgent photo needs a specialist"
      />
    </dl>
  );
}

function LoadingRows({ label }) {
  return (
    <div className="panel-body stack-sm" role="status" aria-live="polite">
      <span className="sr-only">{label}…</span>
      {[0, 1, 2, 3].map((i) => (
        <Skeleton key={i} height="2.25rem" />
      ))}
    </div>
  );
}

/** The latest sessions with their saved summary result. */
function RecentSessions() {
  const recent = useScreeningHistory({ limit: RECENT_LIMIT });
  const rows = recent.data?.screenings ?? [];

  let body;
  if (recent.isPending) body = <LoadingRows label="Loading recent screening sessions" />;
  else if (recent.isError) {
    body = (
      <div className="panel-body">
        <ErrorState
          title="Could not load recent screening sessions"
          error={recent.error}
          onRetry={() => void recent.refetch()}
        />
      </div>
    );
  } else if (rows.length === 0) {
    body = (
      <div className="panel-body">
        <EmptyState
          title="No screening sessions yet"
          icon={<ClipboardList className="icon" />}
          action={
            <ButtonLink to="/screenings/new" icon={<Plus className="icon" />}>
              Start new screening
            </ButtonLink>
          }
        >
          Saved sessions and their results will appear here.
        </EmptyState>
      </div>
    );
  } else {
    body = (
      <>
        <ScrollRegion label="Recent screening sessions">
          <table className="data-table dash-table" data-testid="recent-sessions">
            <thead>
              <tr>
                <th scope="col">Baby</th>
                <th scope="col" className="col-sm">
                  Date &amp; time
                </th>
                <th scope="col" className="cell-num col-sm">
                  Photos
                </th>
                <th scope="col" className="col-lg">
                  Model
                </th>
                <th scope="col">Result</th>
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
                return (
                  <tr key={s.id}>
                    <td className="cell-strong">
                      {patientId ? (
                        <Link className="row-link" to={`/patients/${encodeURIComponent(patientId)}`}>
                          {code}
                        </Link>
                      ) : (
                        code
                      )}
                      <span className="dash-sub-date">{when}</span>
                    </td>
                    <td className="col-sm tabular">
                      {s.date ? <time dateTime={s.date}>{when}</time> : MISSING}
                    </td>
                    <td className="cell-num col-sm">{s.images.length}</td>
                    <td className="col-lg">
                      <span className="mono">{s.modelVersion || MISSING}</span>
                    </td>
                    <td>{s.summaryDecision ? <DecisionBadge code={s.summaryDecision} /> : <span className="muted">{MISSING}</span>}</td>
                    <td className="cell-actions">
                      <Link className="row-link" to={`/screenings/${encodeURIComponent(s.id)}`}>
                        View results<span className="sr-only">{` for ${code}, ${when}`}</span>
                      </Link>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </ScrollRegion>
        <div className="table-footer">
          <span>
            Showing the latest {rows.length} of {count(recent.data.total)} sessions
          </span>
          <Link className="row-link dash-footer-link" to="/history">
            View all screening history
            <ArrowRight className="icon-sm" />
          </Link>
        </div>
      </>
    );
  }

  return (
    <Panel title="Recent screening sessions" flush>
      {body}
    </Panel>
  );
}

function QuickActions() {
  return (
    <Panel title="Quick actions">
      <div className="dash-actions">
        <ButtonLink to="/screenings/new" block icon={<Plus className="icon" />}>
          Start new screening
        </ButtonLink>
        <ButtonLink to="/patients" variant="secondary" block icon={<Users className="icon" />}>
          Open baby registry
        </ButtonLink>
        <ButtonLink to="/history" variant="secondary" block icon={<History className="icon" />}>
          View screening history
        </ButtonLink>
      </div>
    </Panel>
  );
}

/** Session counts per summary decision (most urgent first), from GET /stats. A list, not a chart. */
function ResultsByDecision({ stats }) {
  let body;
  if (stats.isPending) body = <Skeleton height="9rem" />;
  else if (stats.isError) body = <p className="muted text-sm">Unavailable — the summary figures could not be loaded.</p>;
  else {
    body = (
      <ul className="dash-decisions" data-testid="results-by-decision">
        {DECISION_PRIORITY.map((code) => {
          const meta = decisionMeta(code);
          const Icon = meta.icon;
          return (
            <li key={code} className={`dash-decision ${toneClass(meta.status)}`} data-decision={code}>
              <Icon className="icon-sm tone-icon" strokeWidth={2.5} />
              <span className="dash-decision-title">{meta.title}</span>
              <span className="dash-decision-count tabular">{count(stats.data.byDecision?.[code])}</span>
            </li>
          );
        })}
      </ul>
    );
  }
  return (
    <Panel title="Results by decision">
      <p className="muted text-sm dash-panel-intro">Screening sessions by their most urgent photo result.</p>
      {body}
    </Panel>
  );
}

/** The five babies screened most recently (the API sorts most-recently-screened first). */
function RecentBabies() {
  const patients = usePatientSearch('');
  const babies = (patients.data ?? []).filter((p) => p.latestScreening).slice(0, RECENT_BABIES);

  let body;
  if (patients.isPending) body = <LoadingRows label="Loading recently screened babies" />;
  else if (patients.isError) {
    body = (
      <div className="panel-body">
        <ErrorState title="Could not load babies" error={patients.error} onRetry={() => void patients.refetch()} />
      </div>
    );
  } else if (babies.length === 0) {
    body = (
      <div className="panel-body">
        <p className="muted text-sm">No baby has a saved screening yet.</p>
      </div>
    );
  } else {
    body = (
      <ul className="dash-babies" data-testid="recent-babies">
        {babies.map((p) => (
          <li key={p.id} className="dash-baby">
            <div className="dash-baby-main">
              <Link className="row-link" to={`/patients/${encodeURIComponent(p.id)}`}>
                {p.babyCode || MISSING}
              </Link>
              <span className="muted text-sm">Last screened {formatDate(p.latestScreening.date)}</span>
            </div>
            <ResultChip code={p.latestScreening.summaryDecision} />
          </li>
        ))}
      </ul>
    );
  }
  return (
    <Panel title="Recently screened babies" flush>
      {body}
    </Panel>
  );
}

/** Dashboard: headline counts, the latest sessions, quick actions and results by decision — all from the API. */
export default function Dashboard() {
  const stats = useStats();
  const firstRun = stats.data?.patients === 0;

  return (
    <div className="dashboard stack-lg">
      <PageHeader title="Dashboard" subtitle="Overview of babies, screening sessions and results" />

      <section aria-labelledby="dash-summary-heading">
        <h2 id="dash-summary-heading" className="sr-only">
          Summary
        </h2>
        <Metrics stats={stats} />
      </section>

      {firstRun ? (
        <EmptyState
          className="dash-first-run"
          title="No babies registered yet"
          icon={<UserPlus className="icon" />}
          action={
            <ButtonLink to="/screenings/new" icon={<Plus className="icon" />}>
              Register a baby and start a screening
            </ButtonLink>
          }
        >
          Screening sessions, results and recently screened babies will appear here once the first baby is screened.
        </EmptyState>
      ) : (
        <div className="grid-2">
          <div className="stack-lg dash-main">
            <RecentSessions />
            <Disclaimer />
          </div>
          <div className="stack-lg dash-side">
            <QuickActions />
            <ResultsByDecision stats={stats} />
            <RecentBabies />
          </div>
        </div>
      )}
    </div>
  );
}
