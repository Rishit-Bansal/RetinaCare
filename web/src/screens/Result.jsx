import { useId, useRef, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { useScreening } from '../api/hooks';
import { ButtonLink } from '../components/Button';
import { DecisionBadge } from '../components/DecisionBadge';
import { Camera, FileText, History } from '../components/Icons';
import { ImageResultView } from '../components/ResultDetails';
import { DemoResultNotice, Disclaimer, ErrorState, PageHeading, PageSkeleton } from '../components/ui';
import { decisionMeta, toneClass } from '../lib/decision';
import { cameraLabel, eyeLabel, formatDate, formatWeeks } from '../lib/format';

/**
 * One tab per photo (ARIA tabs pattern): arrow keys / Home / End move between tabs and show that photo.
 * Only the chosen photo's panel is rendered.
 */
function PhotoTabs({ images }) {
  const [selected, setSelected] = useState(0);
  const tabs = useRef([]);
  const baseId = useId();
  const tabId = (i) => `${baseId}-tab-${i}`;
  const panelId = (i) => `${baseId}-panel-${i}`;

  const select = (i) => {
    setSelected(i);
    tabs.current[i]?.focus();
  };

  const onKeyDown = (e) => {
    const last = images.length - 1;
    const next =
      e.key === 'ArrowRight' ? (selected + 1) % images.length
      : e.key === 'ArrowLeft' ? (selected - 1 + images.length) % images.length
      : e.key === 'Home' ? 0
      : e.key === 'End' ? last
      : null;
    if (next === null) return;
    e.preventDefault();
    select(next);
  };

  const image = images[selected];
  return (
    <div className="stack">
      <div role="tablist" aria-label="Photos" className="tabs">
        {images.map((im, i) => {
          const meta = im.result ? decisionMeta(im.result.decision.code) : null;
          const Icon = meta?.icon;
          return (
            <button
              key={im.id}
              ref={(el) => {
                tabs.current[i] = el;
              }}
              type="button"
              role="tab"
              id={tabId(i)}
              aria-selected={i === selected}
              aria-controls={i === selected ? panelId(i) : undefined}
              tabIndex={i === selected ? 0 : -1}
              className={`tab${meta ? ` ${toneClass(meta.status)}` : ''}`}
              onClick={() => select(i)}
              onKeyDown={onKeyDown}
            >
              {Icon && <Icon className="icon-sm tone-icon" />}
              Photo {i + 1} · {eyeLabel(im.eye)}
              {meta && <span className="sr-only">: {meta.title}</span>}
            </button>
          );
        })}
      </div>
      <div role="tabpanel" id={panelId(selected)} aria-labelledby={tabId(selected)} tabIndex={0} className="tab-panel">
        <ImageResultView key={image.id} image={image} index={selected} badgeDelay={0.3} />
      </div>
    </div>
  );
}

/** Screen 5 — Result: summary decision (appears last), per-photo tabs with gauge, overlays and explanations. */
export default function Result() {
  const { id = '' } = useParams();
  const screening = useScreening(id);

  if (screening.isPending) {
    return (
      <div className="stack-lg">
        <PageHeading title="Result">Result</PageHeading>
        <PageSkeleton label="Loading the result" />
      </div>
    );
  }
  if (screening.isError) {
    return (
      <div className="stack-lg">
        <PageHeading title="Result">Result</PageHeading>
        <ErrorState title="Could not load this screening" error={screening.error} onRetry={() => void screening.refetch()} />
      </div>
    );
  }

  const s = screening.data;
  const images = s.images;
  const anyRetake = images.some((im) => im.result?.decision.code === 'RETAKE');
  const summary = s.summaryDecision;
  // The summary badge appears after the per-photo results have slid up.
  const summaryDelay = 0.6;
  const babyCode = s.patient?.babyCode ?? 'Baby';

  return (
    <div className="stack-lg">
      <PageHeading
        title={`Result · ${babyCode}`}
        subtitle={
          <>
            {formatDate(s.date)} · PMA {formatWeeks(s.pmaWeeks)} · {cameraLabel(s.camera)}
          </>
        }
      >
        Result for {babyCode}
      </PageHeading>

      {s.demoMode && <DemoResultNotice />}

      {summary && (
        <section aria-labelledby="summary-heading" className="stack-sm">
          <h2 id="summary-heading" className="eyebrow">
            Overall {images.length > 1 ? `(most urgent of ${images.length} photos)` : ''}
          </h2>
          <DecisionBadge code={summary} size="lg" showAdvice appearDelay={summaryDelay} />
        </section>
      )}

      {anyRetake && (
        <p>
          Some photos could not be read.{' '}
          <Link to={`/screenings/${encodeURIComponent(s.id)}/quality`} className="link link-touch">
            <Camera className="icon-sm" />
            Retake photos
          </Link>
        </p>
      )}

      {images.length === 0 ? (
        <p className="muted">This screening has no photos.</p>
      ) : images.length === 1 ? (
        <ImageResultView image={images[0]} index={0} badgeDelay={0.3} />
      ) : (
        <PhotoTabs images={images} />
      )}

      <Disclaimer />

      <div className="actions-row">
        {s.patientId ? (
          <Link to={`/babies/${encodeURIComponent(s.patientId)}`} className="link link-touch">
            <History className="icon" />
            {babyCode} history
          </Link>
        ) : (
          <span />
        )}
        <ButtonLink to={`/screenings/${encodeURIComponent(s.id)}/report`} size="lg" icon={<FileText className="icon" />}>
          View report
        </ButtonLink>
      </div>
    </div>
  );
}
