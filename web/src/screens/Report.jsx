import { useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { useScreening } from '../api/hooks';
import { fetchReportPdf, reportPdfPath } from '../api/client';
import { DISCLAIMER } from '../api/constants';
import { useSettings } from '../app/settings-context';
import { buttonClass } from '../components/Button';
import { DecisionBadge } from '../components/DecisionBadge';
import { ArrowLeft, Download, Loader } from '../components/Icons';
import { Callout, DemoResultNotice, Disclaimer, ErrorState, PageHeading, PageSkeleton, ScrollRegion } from '../components/ui';
import { decisionMeta } from '../lib/decision';
import { cameraLabel, eyeLabel, formatDate, formatGrams, formatNumber, formatPercent, formatVsi, formatWeeks, MISSING } from '../lib/format';
import { vsiZone } from '../lib/vsi';

function reportFileName(s) {
  const code = (s.patient?.babyCode ?? 'baby').replace(/[^A-Za-z0-9_-]+/g, '-');
  const date = s.date ? s.date.slice(0, 10) : 'undated';
  return `rop-screening-${code}-${date}.pdf`;
}

/** A label/value pair of the report's baby and visit blocks. */
function Item({ label, children }) {
  return (
    <div className="report-item">
      <dt className="muted">{label}:</dt>
      <dd>{children}</dd>
    </div>
  );
}

/** The HTML preview of the report (mirrors the PDF content produced by the API). */
function ReportPreview({ s }) {
  return (
    <article className="card report" aria-labelledby="report-title" data-testid="report-preview">
      <header className="report-header stack-sm">
        <h2 id="report-title" className="report-title">
          ROP screening support report
        </h2>
        <p className="strong">{DISCLAIMER}</p>
      </header>

      <section aria-labelledby="report-baby" className="report-columns">
        <div>
          <h3 id="report-baby" className="eyebrow mb-2">
            Baby
          </h3>
          <dl className="stack-xs">
            <Item label="Code">
              <span className="strong">{s.patient?.babyCode ?? MISSING}</span>
            </Item>
            <Item label="GA at birth">{formatWeeks(s.patient?.gaWeeks)}</Item>
            <Item label="Birth weight">{formatGrams(s.patient?.bwGrams)}</Item>
          </dl>
        </div>
        <div>
          <h3 className="eyebrow mb-2">Visit</h3>
          <dl className="stack-xs">
            <Item label="Date">{formatDate(s.date)}</Item>
            <Item label="PMA">{formatWeeks(s.pmaWeeks)}</Item>
            <Item label="Camera">{cameraLabel(s.camera)}</Item>
            {s.operator && <Item label="Screened by">{s.operator}</Item>}
          </dl>
        </div>
      </section>

      {s.summaryDecision && (
        <section aria-labelledby="report-summary" className="stack-sm">
          <h3 id="report-summary" className="eyebrow">
            Overall suggestion
          </h3>
          <DecisionBadge code={s.summaryDecision} size="lg" showAdvice />
        </section>
      )}

      <section aria-labelledby="report-photos" className="stack-sm">
        <h3 id="report-photos" className="eyebrow">
          Photos
        </h3>
        <ScrollRegion label="Photos in this report">
          <table className="table table-wide">
            <thead>
              <tr>
                <th scope="col">Photo</th>
                <th scope="col">Suggestion</th>
                <th scope="col">VSI (1–9)</th>
                <th scope="col">Tortuosity (top 10)</th>
                <th scope="col">Checks</th>
              </tr>
            </thead>
            <tbody>
              {s.images.map((im, i) => {
                const r = im.result;
                const retake = r?.decision.code === 'RETAKE';
                return (
                  <tr key={im.id} className="align-top">
                    <th scope="row">
                      {i + 1}. {eyeLabel(im.eye)}
                    </th>
                    <td>{r ? decisionMeta(r.decision.code).title : MISSING}</td>
                    <td className="tabular">{r && !retake && r.vsi !== null ? `${formatVsi(r.vsi)} (${vsiZone(r.vsi).label.toLowerCase()})` : MISSING}</td>
                    <td className="tabular">{formatNumber(r?.evidence.vesselFeatures?.tortuosityTop10, 2)}</td>
                    <td>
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
          <ul className="bullets text-sm">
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

      <footer className="report-footer text-sm muted">
        Model version: <span className="model-version">{s.modelVersion ?? MISSING}</span>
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
  const [error, setError] = useState(null);

  if (screening.isPending) {
    return (
      <div className="stack-lg">
        <PageHeading title="Report">Report</PageHeading>
        <PageSkeleton label="Loading the report" />
      </div>
    );
  }
  if (screening.isError) {
    return (
      <div className="stack-lg">
        <PageHeading title="Report">Report</PageHeading>
        <ErrorState title="Could not load this report" error={screening.error} onRetry={() => void screening.refetch()} />
      </div>
    );
  }

  const s = screening.data;
  const fileName = reportFileName(s);

  // The link works on its own (same-origin cookie); the click handler fetches it as a blob so the download also
  // works with the in-memory mock API and errors can be shown in place.
  const onDownload = async (e) => {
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
    <div className="page-md stack-lg">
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
      <div className="actions-row actions-row-reverse">
        <Link to={`/screenings/${encodeURIComponent(s.id)}`} className="link link-touch">
          <ArrowLeft className="icon" />
          Back to result
        </Link>
        <a
          href={reportPdfPath(s.id)}
          download={fileName}
          onClick={(e) => void onDownload(e)}
          className={buttonClass({ size: 'lg' })}
          aria-busy={downloading || undefined}
          data-testid="download-pdf"
        >
          {downloading ? <Loader className="icon spin" /> : <Download className="icon" />}
          Download PDF
        </a>
      </div>
    </div>
  );
}
