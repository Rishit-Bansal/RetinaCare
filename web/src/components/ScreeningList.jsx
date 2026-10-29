import { cameraLabel, eyeLabel, formatDate, formatWeeks, isDateOnly, MISSING } from '../lib/format';
import { decisionMeta, toneClass } from '../lib/decision';
import { ButtonLink } from './Button';
import { DecisionBadge } from './DecisionBadge';
import { CircleDashed, FileText } from './Icons';
import { DemoTag } from './ui';

/* Short words for the per-photo chip (the session keeps the full badge). Always shown with the decision icon. */
const PHOTO_LABEL = {
  NO_REFERRAL: 'No referral',
  REFER_REVIEW: 'Specialist review',
  REFER_URGENT: 'Urgent referral',
  NOT_SURE: 'Not sure',
  RETAKE: 'Retake photo',
};

const pad = (n) => String(n).padStart(2, '0');

/** "09:30" (local time) when the timestamp has a time of day; null for a bare or date-only visit date. */
function formatTime(iso) {
  if (!iso || isDateOnly(iso) || !/T\d{2}:\d{2}/.test(iso)) return null;
  const d = new Date(iso);
  return Number.isFinite(d.getTime()) ? `${pad(d.getHours())}:${pad(d.getMinutes())}` : null;
}

/** Compact per-photo decision: icon + words, tinted by status. A photo without a result says so. */
export function PhotoDecisionChip({ result }) {
  const meta = result ? decisionMeta(result.decision.code) : null;
  if (!meta) {
    return (
      <span className="chip" data-decision="none">
        <CircleDashed className="icon-sm" />
        <span>No result</span>
      </span>
    );
  }
  const Icon = meta.icon;
  return (
    <span className={`chip photo-chip ${toneClass(meta.status)}`} data-decision={meta.code}>
      <Icon className="icon-sm tone-icon" strokeWidth={2.5} />
      <span>{PHOTO_LABEL[meta.code] ?? meta.title}</span>
    </span>
  );
}

function SessionPhotos({ images }) {
  if (images.length === 0) return <p className="text-sm muted">No photos in this session.</p>;
  return (
    <div className="session-photos">
      {images.map((im, i) => (
        <figure key={im.id} className="session-photo">
          {/* "Photo n" is the photo's number in the session (as in the workspace and report), not a description. */}
          {/* eslint-disable-next-line jsx-a11y/img-redundant-alt */}
          <img src={im.url} alt={`Photo ${i + 1}, ${eyeLabel(im.eye)}`} className="thumb-sm" loading="lazy" decoding="async" />
          <figcaption className="session-photo-caption">
            <span className="text-sm">
              Photo {i + 1} · {im.eye === 'unknown' ? 'Eye not recorded' : im.eye}
            </span>
            <span>
              <span className="sr-only">Photo result: </span>
              <PhotoDecisionChip result={im.result} />
            </span>
          </figcaption>
        </figure>
      ))}
    </div>
  );
}

/**
 * Screening sessions of one baby, newest first (as given). Each session shows when it happened, the visit details,
 * the overall session result (the highest-priority photo decision) and, separately, every photo with its own result.
 * Results from the untrained STUB models carry a "Demo — not trained" tag next to the session badge.
 */
export function ScreeningList({ screenings }) {
  return (
    <ol className="session-list" data-testid="screening-list">
      {screenings.map((s) => {
        const time = formatTime(s.date);
        const n = s.images.length;
        return (
          <li key={s.id} className="session">
            <div className="session-head">
              <h3 className="session-title">
                <time dateTime={s.date ?? undefined}>
                  {formatDate(s.date)}
                  {time && <span className="muted normal-weight">, {time}</span>}
                </time>
              </h3>
              <div className="session-result">
                <span className="session-label">Session result</span>
                {s.summaryDecision ? <DecisionBadge code={s.summaryDecision} /> : <span className="text-sm muted">No result yet</span>}
                {s.demoMode && <DemoTag />}
              </div>
            </div>
            <dl className="kv session-facts">
              <div className="kv-item">
                <dt>PMA</dt>
                <dd>{formatWeeks(s.pmaWeeks)}</dd>
              </div>
              <div className="kv-item">
                <dt>Camera</dt>
                <dd>{cameraLabel(s.camera)}</dd>
              </div>
              <div className="kv-item">
                <dt>Operator</dt>
                <dd className="truncate">{s.operator ?? MISSING}</dd>
              </div>
              <div className="kv-item">
                <dt>Photos</dt>
                <dd>{n}</dd>
              </div>
            </dl>
            <div className="session-photos-block">
              <p className="session-label">Result per photo</p>
              <SessionPhotos images={s.images} />
            </div>
            <div className="session-actions">
              <ButtonLink to={`/screenings/${encodeURIComponent(s.id)}`} variant="secondary" className="btn-compact">
                Open screening<span className="sr-only"> of {formatDate(s.date)}</span>
              </ButtonLink>
              <ButtonLink
                to={`/screenings/${encodeURIComponent(s.id)}/report`}
                variant="ghost"
                className="btn-compact"
                icon={<FileText className="icon-sm" />}
              >
                Report<span className="sr-only"> of {formatDate(s.date)}</span>
              </ButtonLink>
            </div>
          </li>
        );
      })}
    </ol>
  );
}
