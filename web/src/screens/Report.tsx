import { useState, type MouseEvent } from 'react';
import { Link, useParams } from 'react-router-dom';
import { m } from 'framer-motion';
import { ArrowLeft, Download, Loader2 } from 'lucide-react';
import { useScreening } from '../api/queries';
import { fetchReportPdf, reportPdfPath } from '../api/client';
import { DISCLAIMER, type Screening } from '../api/types';
import { buttonClasses } from '../components/buttonStyles';
import { DecisionBadge } from '../components/DecisionBadge';
import { Callout, DemoResultNotice, Disclaimer, ErrorState, PageHeading, PageSkeleton, ScrollRegion } from '../components/ui';
import { decisionMeta } from '../lib/decision';
import { cameraLabel, eyeLabel, formatDate, formatGrams, formatNumber, formatPercent, formatVsi, formatWeeks, MISSING } from '../lib/format';
import { PRESS_SCALE, PRESS_TRANSITION } from '../lib/motion';
import { vsiZone } from '../lib/vsi';
import { useSettings } from '../app/settings-context';

function reportFileName(s: Screening): string {
  const code = (s.patient?.babyCode ?? 'baby').replace(/[^A-Za-z0-9_-]+/g, '-');
  const date = s.date ? s.date.slice(0, 10) : 'undated';
  return `rop-screening-${code}-${date}.pdf`;
}

/** The HTML preview of the report (mirrors the PDF content produced by the API). */
function ReportPreview({ s }: { s: Screening }) {
  return (
    <article className="card space-y-6 p-4 sm:p-8" aria-labelledby="report-title" data-testid="report-preview">
      <header className="space-y-2 border-b border-line pb-4">
        <h2 id="report-title" className="text-xl font-bold text-ink">
          ROP screening support report
        </h2>
        <p className="font-semibold text-ink">{DISCLAIMER}</p>
      </header>

      <section aria-labelledby="report-baby" className="grid gap-4 sm:grid-cols-2">
        <div>
          <h3 id="report-baby" className="mb-2 text-sm font-semibold uppercase tracking-wide text-muted">
            Baby
          </h3>
          <dl className="space-y-1 text-ink">
            <div className="flex gap-2">
              <dt className="text-muted">Code:</dt>
              <dd className="font-semibold">{s.patient?.babyCode ?? MISSING}</dd>
            </div>
            <div className="flex gap-2">
              <dt className="text-muted">GA at birth:</dt>
              <dd>{formatWeeks(s.patient?.gaWeeks)}</dd>
            </div>
            <div className="flex gap-2">
              <dt className="text-muted">Birth weight:</dt>
              <dd>{formatGrams(s.patient?.bwGrams)}</dd>
            </div>
          </dl>
        </div>
        <div>
          <h3 className="mb-2 text-sm font-semibold uppercase tracking-wide text-muted">Visit</h3>
          <dl className="space-y-1 text-ink">
            <div className="flex gap-2">
              <dt className="text-muted">Date:</dt>
              <dd>{formatDate(s.date)}</dd>
            </div>
            <div className="flex gap-2">
              <dt className="text-muted">PMA:</dt>
              <dd>{formatWeeks(s.pmaWeeks)}</dd>
            </div>
            <div className="flex gap-2">
              <dt className="text-muted">Camera:</dt>
              <dd>{cameraLabel(s.camera)}</dd>
            </div>
            {s.operator && (
              <div className="flex gap-2">
                <dt className="text-muted">Screened by:</dt>
                <dd>{s.operator}</dd>
              </div>
            )}
          </dl>
        </div>
      </section>

      {s.summaryDecision && (
        <section aria-labelledby="report-summary" className="space-y-2">
          <h3 id="report-summary" className="text-sm font-semibold uppercase tracking-wide text-muted">
            Overall suggestion
          </h3>
          <DecisionBadge code={s.summaryDecision} size="lg" showAdvice />
        </section>
      )}

      <section aria-labelledby="report-photos" className="space-y-2">
        <h3 id="report-photos" className="text-sm font-semibold uppercase tracking-wide text-muted">
          Photos
        </h3>
        <ScrollRegion label="Photos in this report">
          <table className="w-full min-w-[32rem] text-left text-sm">
            <thead>
              <tr className="border-b border-line text-muted">
                <th scope="col" className="py-2 pr-3 font-medium">
                  Photo
                </th>
                <th scope="col" className="py-2 pr-3 font-medium">
                  Suggestion
                </th>
                <th scope="col" className="py-2 pr-3 font-medium">
                  VSI (1–9)
                </th>
                <th scope="col" className="py-2 pr-3 font-medium">
                  Tortuosity (top 10)
                </th>
                <th scope="col" className="py-2 font-medium">
                  Checks
                </th>
              </tr>
            </thead>
            <tbody>
              {s.images.map((im, i) => {
                const r = im.result;
                const retake = r?.decision.code === 'RETAKE';
                return (
                  <tr key={im.id} className="border-b border-line align-top last:border-0">
                    <th scope="row" className="py-2 pr-3 font-medium text-ink">
                      {i + 1}. {eyeLabel(im.eye)}
                    </th>
                    <td className="py-2 pr-3 text-ink">{r ? decisionMeta(r.decision.code).title : MISSING}</td>
                    <td className="py-2 pr-3 tabular-nums text-ink">
                      {r && !retake && r.vsi !== null ? `${formatVsi(r.vsi)} (${vsiZone(r.vsi).label.toLowerCase()})` : MISSING}
                    </td>
                    <td className="py-2 pr-3 tabular-nums text-ink">
                      {formatNumber(r?.evidence.vesselFeatures?.tortuosityTop10, 2)}
                    </td>
                    <td className="py-2 text-ink">
                      {r ? (
                        <>
                          Quality {r.quality.ok ? 'passed' : 'failed'}; unusual image {r.ood.flag ? 'flagged' : 'not flagged'}
                          {r.bleeding.available && r.bleeding.prob !== null && `; bleeding ${formatPercent(r.bleeding.prob)}`}
                        </>
                      ) : (
                        MISSING
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </ScrollRegion>
        {s.images.some((im) => im.result?.decision.reasons.length) && (
          <ul className="list-disc space-y-1 pl-5 text-sm text-ink">
            {s.images.flatMap((im, i) =>
              (im.result?.decision.reasons ?? []).map((reason) => (
                <li key={`${im.id}-${reason}`}>
                  Photo {i + 1}: {reason}
                </li>
              )),
            )}
          </ul>
        )}
      </section>

      <footer className="border-t border-line pt-4 text-sm text-muted">
        Model version: <span className="font-medium text-ink">{s.modelVersion ?? MISSING}</span>
        {s.demoMode && ' (demo — models not trained)'}
      </footer>
    </article>
  );
}

/** Screen 7 — Report preview + "Download PDF" (GET /api/screenings/:id/report.pdf). */
export default function Report() {
  const { id = '' } = useParams();
  const screening = useScreening(id);
  const { haptic } = useSettings();
  const [downloading, setDownloading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (screening.isPending) {
    return (
      <div className="space-y-6">
        <PageHeading title="Report">Report</PageHeading>
        <PageSkeleton label="Loading the report" />
      </div>
    );
  }
  if (screening.isError) {
    return (
      <div className="space-y-6">
        <PageHeading title="Report">Report</PageHeading>
        <ErrorState title="Could not load this report" error={screening.error} onRetry={() => void screening.refetch()} />
      </div>
    );
  }

  const s = screening.data;
  const fileName = reportFileName(s);

  // The link works on its own (same-origin cookie); the click handler fetches it as a blob so the download also
  // works behind the mock service worker and errors can be shown in place.
  const onDownload = async (e: MouseEvent<HTMLAnchorElement>) => {
    e.preventDefault();
    haptic();
    setError(null);
    setDownloading(true);
    try {
      const blob = await fetchReportPdf(s.id);
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = fileName;
      document.body.appendChild(a);
      a.click();
      a.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 10_000);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Please try again.');
    } finally {
      setDownloading(false);
    }
  };

  return (
    <div className="mx-auto max-w-3xl space-y-6">
      <PageHeading title={`Report · ${s.patient?.babyCode ?? ''}`} subtitle="Check the report, then download the PDF.">
        Report preview
      </PageHeading>
      {s.demoMode && <DemoResultNotice />}
      <Disclaimer />
      <ReportPreview s={s} />
      {error && (
        <Callout status="danger" title="The PDF could not be downloaded" role="alert">
          {error}
        </Callout>
      )}
      <div className="flex flex-col-reverse gap-2 sm:flex-row sm:items-center sm:justify-between">
        <Link to={`/screenings/${encodeURIComponent(s.id)}`} className="link inline-flex min-h-[2.75rem] items-center gap-2">
          <ArrowLeft aria-hidden="true" className="h-5 w-5" />
          Back to result
        </Link>
        <m.a
          href={reportPdfPath(s.id)}
          download={fileName}
          onClick={(e) => void onDownload(e)}
          whileTap={{ scale: PRESS_SCALE }}
          transition={PRESS_TRANSITION}
          className={buttonClasses('primary', 'lg')}
          aria-busy={downloading || undefined}
          data-testid="download-pdf"
        >
          {downloading ? <Loader2 aria-hidden="true" className="h-5 w-5 animate-spin" /> : <Download aria-hidden="true" className="h-5 w-5" />}
          Download PDF
        </m.a>
      </div>
    </div>
  );
}
