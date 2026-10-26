import { useParams, Link } from 'react-router-dom';
import * as Tabs from '@radix-ui/react-tabs';
import { Camera, FileText, History } from 'lucide-react';
import { useScreening } from '../api/queries';
import type { DecisionCode } from '../api/types';
import { ButtonLink } from '../components/Button';
import { DecisionBadge } from '../components/DecisionBadge';
import { ImageResultView } from '../components/ResultDetails';
import { DemoResultNotice, Disclaimer, ErrorState, PageHeading, PageSkeleton } from '../components/ui';
import { decisionMeta, STATUS_CLASSES } from '../lib/decision';
import { cameraLabel, eyeLabel, formatDate, formatWeeks } from '../lib/format';

/** Screen 5 — Result: summary decision (appears last), per-photo tabs with gauge, overlays and explanations. */
export default function Result() {
  const { id = '' } = useParams();
  const screening = useScreening(id);

  if (screening.isPending) {
    return (
      <div className="space-y-6">
        <PageHeading title="Result">Result</PageHeading>
        <PageSkeleton label="Loading the result" />
      </div>
    );
  }
  if (screening.isError) {
    return (
      <div className="space-y-6">
        <PageHeading title="Result">Result</PageHeading>
        <ErrorState title="Could not load this screening" error={screening.error} onRetry={() => void screening.refetch()} />
      </div>
    );
  }

  const s = screening.data;
  const images = s.images;
  const anyRetake = images.some((im) => im.result?.decision.code === 'RETAKE');
  const summary: DecisionCode | null = s.summaryDecision;
  // The summary badge appears after the per-photo results have slid up.
  const summaryDelay = 0.6;
  const babyCode = s.patient?.babyCode ?? 'Baby';

  return (
    <div className="space-y-6">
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
        <section aria-labelledby="summary-heading" className="space-y-2">
          <h2 id="summary-heading" className="text-sm font-semibold uppercase tracking-wide text-muted">
            Overall {images.length > 1 ? `(most urgent of ${images.length} photos)` : ''}
          </h2>
          <DecisionBadge code={summary} size="lg" showAdvice appearDelay={summaryDelay} />
        </section>
      )}

      {anyRetake && (
        <p className="text-base text-ink">
          Some photos could not be read.{' '}
          <Link to={`/screenings/${encodeURIComponent(s.id)}/quality`} className="link inline-flex min-h-[2.75rem] items-center gap-1">
            <Camera aria-hidden="true" className="h-4 w-4" />
            Retake photos
          </Link>
        </p>
      )}

      {images.length === 0 ? (
        <p className="text-muted">This screening has no photos.</p>
      ) : images.length === 1 && images[0] ? (
        <ImageResultView image={images[0]} index={0} badgeDelay={0.3} />
      ) : (
        <Tabs.Root defaultValue={images[0]?.id} className="space-y-4">
          <Tabs.List aria-label="Photos" className="flex gap-2 overflow-x-auto pb-1">
            {images.map((im, i) => {
              const code = im.result?.decision.code;
              const meta = code ? decisionMeta(code) : null;
              const Icon = meta?.icon;
              return (
                <Tabs.Trigger
                  key={im.id}
                  value={im.id}
                  className="inline-flex min-h-[2.75rem] shrink-0 items-center gap-2 rounded-xl border-2 border-line bg-surface px-3 text-sm font-semibold text-muted data-[state=active]:border-primary data-[state=active]:bg-primary-soft data-[state=active]:text-ink"
                >
                  {Icon && meta && <Icon aria-hidden="true" className={`h-4 w-4 ${STATUS_CLASSES[meta.status].icon}`} />}
                  Photo {i + 1} · {eyeLabel(im.eye)}
                  {meta && <span className="sr-only">: {meta.title}</span>}
                </Tabs.Trigger>
              );
            })}
          </Tabs.List>
          {images.map((im, i) => (
            <Tabs.Content key={im.id} value={im.id} className="focus-visible:outline-none">
              <ImageResultView image={im} index={i} badgeDelay={0.3} />
            </Tabs.Content>
          ))}
        </Tabs.Root>
      )}

      <Disclaimer />

      <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
        {s.patientId ? (
          <Link
            to={`/babies/${encodeURIComponent(s.patientId)}`}
            className="link inline-flex min-h-[2.75rem] items-center gap-2"
          >
            <History aria-hidden="true" className="h-5 w-5" />
            {babyCode} history
          </Link>
        ) : (
          <span />
        )}
        <ButtonLink to={`/screenings/${encodeURIComponent(s.id)}/report`} size="lg" icon={<FileText aria-hidden="true" className="h-5 w-5" />}>
          View report
        </ButtonLink>
      </div>
    </div>
  );
}
