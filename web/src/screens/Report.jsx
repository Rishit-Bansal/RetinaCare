import { useState } from 'react';
import { useParams } from 'react-router-dom';
import { useScreening } from '../api/hooks';
import { fetchReportPdf, reportPdfPath } from '../api/client';
import { DISCLAIMER } from '../api/constants';
import { useSettings } from '../app/settings-context';
import { buttonClass, ButtonLink } from '../components/Button';
import { DecisionBadge } from '../components/DecisionBadge';
import { ArrowLeft, Download, Loader } from '../components/Icons';
import { APP_NAME, Callout, DemoResultNotice, Disclaimer, ErrorState, PageHeader, PageSkeleton } from '../components/ui';
import { decisionMeta } from '../lib/decision';
import { cameraLabel, eyeLabel, formatDate, formatGrams, formatNumber, formatPercent, formatVsi, formatWeeks, MISSING } from '../lib/format';
import { ropSignsSummary } from '../lib/rop';
import { vsiZone } from '../lib/vsi';
import '../styles/forms.css';

function reportFileName(s) {
  const code = (s.patient?.babyCode ?? 'baby').replace(/[^A-Za-z0-9_-]+/g, '-');
  const date = s.date ? s.date.slice(0, 10) : 'undated';
  return `rop-screening-${code}-${date}.pdf`;
}

/** A label/value pair of the report's baby and visit blocks. */
function Item({ label, children }) {
  return (
    <div className="kv-item">
      <dt>{label}</dt>
      <dd>{children}</dd>
    </div>
  );
}

/** The HTML preview of the report (mirrors the PDF content produced by the API). */
function ReportPreview({ s }) {
  return (
    <article className="report" aria-labelledby="report-title" data-testid="report-preview">
      <header className="report-header">
        <div>
          <h2 id="report-title" className="report-title">
            ROP screening support report
          </h2>
          <p className="report-brand">{APP_NAME}</p>
        </div>
        <p className="report-disclaimer">{DISCLAIMER}</p>
      </header>

      <div className="report-columns">
        <section aria-labelledby="report-baby">
          <h3 id="report-baby" className="report-section-title">
            Baby
          </h3>
          <dl className="kv">
            <Item label="Code">{s.patient?.babyCode ?? MISSING}</Item>
            <Item label="GA at birth">{formatWeeks(s.patient?.gaWeeks)}</Item>
            <Item label="Birth weight">{formatGrams(s.patient?.bwGrams)}</Item>
          </dl>
        </section>
        <section aria-labelledby="report-visit">
          <h3 id="report-visit" className="report-section-title">
            Visit
          </h3>
          <dl className="kv">
            <Item label="Date">{formatDate(s.date)}</Item>
            <Item label="PMA">{formatWeeks(s.pmaWeeks)}</Item>
            <Item label="Camera">{cameraLabel(s.camera)}</Item>
            {s.operator && <Item label="Screened by">{s.operator}</Item>}
          </dl>
        </section>
      </div>

      {s.summaryDecision && (
        <section aria-labelledby="report-summary">
          <h3 id="report-summary" className="report-section-title">
            Overall suggestion
          </h3>
          <DecisionBadge code={s.summaryDecision} size="lg" showAdvice />
        </section>
      )}

      <section aria-labelledby="report-photos">
        <h3 id="report-photos" className="report-section-title">
          Photos
        </h3>
        {s.images.length === 0 ? (
          <p className="muted">No photos are stored for this session.</p>
        ) : (
          <div className="report-table" role="region" aria-label="Photos in this report" tabIndex={0}>
            <table className="data-table">
              <caption className="sr-only">Photos in this report</caption>
              <thead>
                <tr>
                  <th scope="col">Photo</th>
                  <th scope="col">Suggestion</th>
                  <th scope="col">Signs of ROP (stage evidence)</th>
                  <th scope="col">Plus disease VSI (1–9)</th>
                  <th scope="col" className="col-md">
                    Tortuosity (top 10)
                  </th>
                  <th scope="col" className="col-sm">
                    Checks
                  </th>
                </tr>
              </thead>
              <tbody>
                {s.images.map((im, i) => {
                  const r = im.result;
                  const retake = r?.decision.code === 'RETAKE';
                  return (
                    <tr key={im.id}>
                      <th scope="row" className="cell-label">
                        {i + 1}. {eyeLabel(im.eye)}
                      </th>
                      <td>{r ? decisionMeta(r.decision.code).title : MISSING}</td>
                      <td data-testid="report-rop">{ropSignsSummary(r) ?? MISSING}</td>
                      <td className="tabular">
                        {r && !retake && r.vsi !== null ? `${formatVsi(r.vsi)} (${vsiZone(r.vsi).label.toLowerCase()} zone)` : MISSING}
                      </td>
                      <td className="tabular col-md">{formatNumber(r?.evidence.vesselFeatures?.tortuosityTop10, 2)}</td>
                      <td className="col-sm">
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
          </div>
        )}
        {s.images.some((im) => im.result?.decision.reasons.length) && (
          <ul className="bullets text-sm mt-3">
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

const HISTORY_CRUMB = { label: 'Screening history', to: '/history' };

/** Report preview + "Download PDF" (GET /api/screenings/:id/report.pdf). */
export default function Report() {
  const { id = '' } = useParams();
  const screening = useScreening(id);
  const { haptic } = useSettings();
  const [downloading, setDownloading] = useState(false);
  const [error, setError] = useState(null);

  if (screening.isPending) {
    return (
      <div className="report-page">
        <PageHeader title="Report preview" breadcrumbs={[HISTORY_CRUMB, { label: 'Report' }]} />
        <PageSkeleton label="Loading the report" />
      </div>
    );
  }
  if (screening.isError) {
    return (
      <div className="report-page">
        <PageHeader title="Report preview" breadcrumbs={[HISTORY_CRUMB, { label: 'Report' }]} />
        <ErrorState title="Could not load this report" error={screening.error} onRetry={() => void screening.refetch()} />
      </div>
    );
  }

  const s = screening.data;
  const fileName = reportFileName(s);
  const code = s.patient?.babyCode ?? null;
  const breadcrumbs = [
    HISTORY_CRUMB,
    ...(code ? [{ label: code, to: s.patientId ? `/patients/${encodeURIComponent(s.patientId)}` : undefined }] : []),
    { label: 'Report' },
  ];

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
    <div className="report-page stack-lg">
      <PageHeader
        title="Report preview"
        docTitle={`Report · ${code ?? MISSING}`}
        subtitle="Check the report, then download the PDF."
        breadcrumbs={breadcrumbs}
        actions={
          <>
            <ButtonLink variant="secondary" to={`/screenings/${encodeURIComponent(s.id)}`} icon={<ArrowLeft className="icon" />}>
              View results
            </ButtonLink>
            <a
              href={reportPdfPath(s.id)}
              download={fileName}
              onClick={(e) => void onDownload(e)}
              className={buttonClass()}
              aria-busy={downloading || undefined}
              data-testid="download-pdf"
            >
              {downloading ? <Loader className="icon spin" /> : <Download className="icon" />}
              Download PDF
            </a>
          </>
        }
      />
      <div aria-live="polite">
        {error && (
          <Callout status="danger" title="The PDF could not be downloaded" role="alert">
            {error}
          </Callout>
        )}
      </div>
      {s.demoMode && <DemoResultNotice />}
      <Disclaimer />
      <ReportPreview s={s} />
    </div>
  );
}
