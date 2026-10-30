import { useEffect, useId, useRef, useState } from 'react';
import { eyeLabel, formatNumber, formatPercent, MISSING } from '../lib/format';
import { chanceAndThreshold, ropSignsView } from '../lib/rop';
import { DecisionBadge } from './DecisionBadge';
import { Disclosure } from './Disclosure';
import { AlertTriangle, CheckCircle, HelpCircle, Info } from './Icons';
import { OverlayViewer } from './OverlayViewer';
import { VsiGauge } from './VsiGauge';
import { DemoTag, Disclaimer, StatusLine } from './ui';

function yesNo(v) {
  if (v === null || v === undefined) return MISSING;
  return v ? 'Yes' : 'No';
}

const PROB_ROWS = [
  ['Normal', 'normal', 'tone-ok'],
  ['Pre-plus', 'preplus', 'tone-warn'],
  ['Plus', 'plus', 'tone-danger'],
];

const STAGE_ROWS = [
  ['None (no ridge or line)', 'none'],
  ['Stage 1 (demarcation line)', 'stage1'],
  ['Stage 2 (ridge)', 'stage2'],
  ['Stage 3 or worse', 'stage3'],
];

function calibrationText(calibrated) {
  if (calibrated === true) return 'calibrated';
  if (calibrated === false) return 'not calibrated';
  return 'calibration not reported';
}

/** Vessel measurements table (CLAUDE.md B5.4). Values are the ML service's measurements, shown as received. */
export function VesselTable({ result }) {
  const f = result.evidence.vesselFeatures;
  const rows = [
    ['Tortuosity, 10 most twisted branches', formatNumber(f?.tortuosityTop10, 2), 'path length ÷ straight distance (1 = straight)'],
    ['Tortuosity, median branch', formatNumber(f?.tortuosityMedian, 2), 'path length ÷ straight distance'],
    ['Vessel width, widest 20%', f?.widthTop20Px == null ? MISSING : `${formatNumber(f.widthTop20Px, 1)} px`, 'pixels in the analysed image'],
    ['Vessel density', formatPercent(f?.density, 1), 'vessel area ÷ area around the optic disc'],
    ['Branches measured', f?.branches == null ? MISSING : String(Math.round(f.branches)), 'vessel segments in the region'],
    ['Optic disc found', yesNo(f?.discFound ?? result.evidence.disc?.found ?? null), 'centre of the measured region'],
  ];
  return (
    <div className="stack-sm">
      <p className="text-sm muted">Measured in a ring around the optic disc (2.5 disc diameters), excluding the disc.</p>
      <div className="table-frame" role="region" aria-label="Vessel measurements" tabIndex={0}>
        <table className="data-table" data-testid="vessel-table">
          <caption className="sr-only">Vessel measurements</caption>
          <thead>
            <tr>
              <th scope="col">Measurement</th>
              <th scope="col" className="cell-num">
                Value
              </th>
              <th scope="col" className="col-sm">
                Meaning
              </th>
            </tr>
          </thead>
          <tbody>
            {rows.map(([name, value, meaning]) => (
              <tr key={name}>
                <th scope="row" className="cell-label">
                  {name}
                </th>
                <td className="cell-num cell-strong">{value}</td>
                <td className="cell-muted col-sm">{meaning}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function ProbabilityTable({ result }) {
  const p = result.probs;
  return (
    <div className="table-frame" role="region" aria-label="Plus status probabilities" tabIndex={0}>
      <table className="data-table" data-testid="probability-table">
        <caption className="sr-only">Plus status probabilities</caption>
        <thead>
          <tr>
            <th scope="col">Plus status</th>
            <th scope="col" className="cell-num">
              Probability
            </th>
          </tr>
        </thead>
        <tbody>
          {PROB_ROWS.map(([label, key]) => (
            <tr key={key}>
              <th scope="row" className="cell-label">
                {label}
              </th>
              <td className="cell-num cell-strong">{formatPercent(p?.[key], 1)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** Stage-head probabilities (rough stage evidence), shown in "Why this result?". */
function StageTable({ stageProbs }) {
  return (
    <div className="table-frame" role="region" aria-label="Stage estimate probabilities" tabIndex={0}>
      <table className="data-table" data-testid="stage-table">
        <caption className="sr-only">Stage estimate probabilities</caption>
        <thead>
          <tr>
            <th scope="col">Stage (rough estimate)</th>
            <th scope="col" className="cell-num">
              Probability
            </th>
          </tr>
        </thead>
        <tbody>
          {STAGE_ROWS.map(([label, key]) => (
            <tr key={key}>
              <th scope="row" className="cell-label">
                {label}
              </th>
              <td className="cell-num cell-strong">{formatPercent(stageProbs[key], 1)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** Class probabilities as labelled values with a bar each (the bars are decorative; the numbers carry the meaning). */
function ProbabilityList({ probs }) {
  return (
    <dl className="prob-list" data-testid="probability-chart">
      {PROB_ROWS.map(([label, key, tone]) => {
        const v = probs[key];
        const pct = Math.round(Math.min(1, Math.max(0, v)) * 1000) / 10;
        return (
          <div key={key} className={`prob-row ${tone}`}>
            <dt className="prob-label">{label}</dt>
            <dd className="prob-value">
              <span className="prob-track" aria-hidden="true">
                <span className="prob-fill" style={{ width: `${pct}%` }} />
              </span>
              <span className="prob-number tabular">{formatPercent(v, 1)}</span>
            </dd>
          </div>
        );
      })}
    </dl>
  );
}

/**
 * Small "?" button that shows a short explanation on hover, focus or tap (Escape closes it). The bubble stays open
 * while the pointer is over the button or the bubble; a tap opens it (the focus that comes with the tap must not
 * make the click close it again) and a second tap closes it.
 */
function InfoTip({ label, children }) {
  const [open, setOpen] = useState(false);
  const openAtPress = useRef(null);
  const id = useId();
  // Escape dismisses the bubble wherever focus is, also when it was opened by hovering (WCAG 1.4.13).
  useEffect(() => {
    if (!open) return undefined;
    const onKey = (e) => {
      if (e.key === 'Escape') setOpen(false);
    };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [open]);
  return (
    <span className="info-tip" onMouseEnter={() => setOpen(true)} onMouseLeave={() => setOpen(false)}>
      <button
        type="button"
        className="info-tip-button"
        aria-label={label}
        aria-expanded={open}
        aria-describedby={open ? id : undefined}
        onPointerDown={() => {
          openAtPress.current = open;
        }}
        onClick={() => {
          const wasOpen = openAtPress.current ?? open;
          openAtPress.current = null;
          setOpen(!wasOpen);
        }}
        onFocus={() => setOpen(true)}
        onBlur={() => setOpen(false)}
        onKeyDown={(e) => {
          if (e.key === 'Escape') setOpen(false);
        }}
      >
        <HelpCircle className="icon-sm" />
      </button>
      {open && (
        <span role="tooltip" id={id} className="info-tip-bubble">
          {children}
        </span>
      )}
    </span>
  );
}

/** Flags: photo quality, unusual image (OOD) and bleeding — each as icon + words. */
function Flags({ result }) {
  const q = result.quality;
  return (
    <ul className="check-list" data-testid="result-flags">
      <li>
        {q.ok ? (
          <StatusLine status="ok">Photo quality: good enough to read</StatusLine>
        ) : (
          <StatusLine status="warn">Photo quality: needs a retake{q.reasons.length > 0 && ` — ${q.reasons.join('; ')}`}</StatusLine>
        )}
      </li>
      <li>
        {result.ood.flag ? (
          <StatusLine status="warn">Unusual image: this photo is unlike the training photos, please refer</StatusLine>
        ) : (
          <StatusLine status="ok">Unusual image: not flagged</StatusLine>
        )}
      </li>
      <li>
        {!result.bleeding.available ? (
          <StatusLine status="ok" icon={HelpCircle}>
            Bleeding: no separate check is available; it is covered by the unusual-image check
          </StatusLine>
        ) : result.bleeding.prob === null ? (
          <StatusLine status="ok" icon={HelpCircle}>
            Bleeding: no value returned
          </StatusLine>
        ) : (
          <StatusLine status={result.decision.reasons.some((r) => /bleed|haem|hem/i.test(r)) ? 'warn' : 'ok'}>
            Bleeding check: estimated probability {formatPercent(result.bleeding.prob, 0)}
          </StatusLine>
        )}
      </li>
    </ul>
  );
}

/** The ROP-signs review threshold for "Why this result?", or why there is none (same wording as Key measures). */
function thresholdText(result) {
  const rs = result.ropSigns;
  if (result.demo) return 'none in demo mode';
  if (rs.threshold !== null) return chanceAndThreshold(rs.prob, rs.threshold).threshold;
  return rs.thresholdState === 'notApplied' ? 'none applies to this result' : 'older result: no threshold stored';
}

/** "Why this result?" disclosure: reasons, vessel measurements, plus probabilities, ROP-signs detail, checks, model. */
export function WhyThisResult({ result }) {
  const ids = useId();
  return (
    <Disclosure
      title="Why this result?"
      className="why"
      triggerClassName="why-trigger"
      contentClassName="why-content"
      contentTestId="why-content"
    >
      <section aria-labelledby={`${ids}-reasons`} className="why-section">
        <h4 id={`${ids}-reasons`} className="why-title">
          Decision reasons
        </h4>
        {result.decision.reasons.length ? (
          <ul className="bullets">
            {result.decision.reasons.map((r) => (
              <li key={r}>{r}</li>
            ))}
          </ul>
        ) : (
          <p className="muted">No reasons were returned for this decision.</p>
        )}
      </section>

      <section aria-labelledby={`${ids}-vessels`} className="why-section">
        <h4 id={`${ids}-vessels`} className="why-title">
          Vessel measurements
        </h4>
        <VesselTable result={result} />
      </section>

      <section aria-labelledby={`${ids}-probs`} className="why-section">
        <h4 id={`${ids}-probs`} className="why-title">
          Plus status probabilities
        </h4>
        <ProbabilityTable result={result} />
        <dl className="facts">
          <div className="fact">
            <dt className="muted">Confidence</dt>
            <dd className="strong tabular">{formatPercent(result.confidence, 0)}</dd>
          </div>
          <div className="fact">
            <dt className="muted fact-term">
              Calibrated
              <InfoTip label="What does calibrated mean?">
                Calibrated probabilities were adjusted on validation photos (never test photos) so that they match how often
                the model is right on similar photos.
              </InfoTip>
            </dt>
            <dd className="strong">{yesNo(result.calibrated)}</dd>
          </div>
        </dl>
      </section>

      {result.decision.code !== 'RETAKE' && (result.ropSigns.prob !== null || result.ropSigns.stageProbs) && (
        <section aria-labelledby={`${ids}-rop`} className="why-section" data-testid="rop-signs">
          <h4 id={`${ids}-rop`} className="why-title">
            Signs of ROP (stage evidence)
          </h4>
          <p className="text-sm muted">
            The ROP-signs reading in Key measures comes from a separate part of the model that looks for a ridge or
            demarcation line. When its chance reaches the review threshold, the photo is sent for specialist review even
            without plus signs. The severity index and the plus status probabilities are about plus disease only (vessel
            width and twisting), so &ldquo;Normal&rdquo; there does not rule out ROP. The Ridge view shows where a ridge was
            found.
          </p>
          <dl className="facts">
            <div className="fact">
              <dt className="muted">Review threshold for ROP signs</dt>
              <dd className="strong tabular">
                {thresholdText(result)}
              </dd>
            </div>
          </dl>
          {result.demo && <p className="text-sm muted">Demo mode: no stage reading.</p>}
          {result.ropSigns.stageProbs && !result.demo && (
            <>
              <StageTable stageProbs={result.ropSigns.stageProbs} />
              <p className="text-sm muted">
                The stage is a rough estimate shown as supporting evidence only; a specialist decides the stage.
              </p>
            </>
          )}
        </section>
      )}

      <section aria-labelledby={`${ids}-flags`} className="why-section">
        <h4 id={`${ids}-flags`} className="why-title">
          Safety checks
        </h4>
        <Flags result={result} />
      </section>

      <p className="text-sm muted why-model">
        Model version: <span className="model-version">{result.modelVersion}</span>
        {result.stubComponents.length > 0 && ` · placeholder components: ${result.stubComponents.join(', ')}`}
      </p>
    </Disclosure>
  );
}

const ROP_ICONS = { likely: AlertTriangle, notDetected: CheckCircle, unknown: HelpCircle };

/**
 * "ROP signs (stage evidence)" for the main panel: likely / not detected / unknown, each with an icon and words, the
 * probability against the review threshold and the stage line (lib/rop.js `ropSignsView`, worded like the PDF).
 * "Not detected" carries the reassuring tone and tick only with "no referral"; next to a referral or "not sure" it is
 * neutral and says the specialist still checks the stage. Separate from plus disease: a photo can show ROP signs with
 * normal vessels.
 */
function RopSignsMeasure({ result }) {
  const view = ropSignsView(result);
  const retake = view.kind === 'notRead';
  let body;
  if (retake) {
    body = <p className="text-sm muted">Not read: the photo must be retaken first.</p>;
  } else {
    const rs = result.ropSigns;
    const shown = chanceAndThreshold(view.chance, view.kind === 'unknown' ? null : rs.threshold);
    const detail = [shown.chance && `chance ${shown.chance}`, shown.threshold && `review threshold ${shown.threshold}`]
      .filter(Boolean)
      .join(', ');
    const icon = view.kind === 'notDetected' && view.tone === 'neutral' ? Info : ROP_ICONS[view.kind];
    body = (
      <>
        <StatusLine status={view.tone} icon={icon}>
          <span className="strong">{view.label}</span>
          {detail && ` (${detail})`}
        </StatusLine>
        {view.note && (
          <p className="text-sm" data-testid="rop-stage">
            {view.note}
          </p>
        )}
      </>
    );
  }
  return (
    <div className="measure" data-testid="rop-measure">
      <p className="measure-title">ROP signs (stage evidence)</p>
      {body}
      {!retake && (
        <p className="text-sm muted">Ridge or demarcation line where vessel growth stops. Read separately from plus disease below.</p>
      )}
    </div>
  );
}

/**
 * Key measures: ROP signs with the rough stage first, then the plus-disease VSI gauge with its zones and the plus
 * status probabilities (calibration stated) and confidence as returned.
 */
function KeyMeasures({ result, headingId }) {
  const retake = result.decision.code === 'RETAKE';
  return (
    <section className="result-block" aria-labelledby={headingId}>
      <h4 id={headingId} className="result-block-title">
        Key measures
      </h4>
      <RopSignsMeasure result={result} />
      <div className="measure">
        <p className="measure-title">Plus disease — vascular severity index (VSI)</p>
        <VsiGauge value={retake ? null : result.vsi} emptyText="No score: the photo must be retaken first." />
        <p className="text-sm muted">
          The VSI runs from 1 (normal vessels) to 9 (plus disease). It is this project&apos;s own index, not a clinical
          grade.
        </p>
      </div>
      <div className="measure">
        <p className="measure-title">
          Plus status probabilities <span className="measure-note">({calibrationText(result.calibrated)})</span>
        </p>
        {retake ? (
          <p className="text-sm muted">Not read: the photo must be retaken first.</p>
        ) : result.probs ? (
          <>
            <ProbabilityList probs={result.probs} />
            <p className="text-sm muted">About the vessels near the optic disc only: &ldquo;Normal&rdquo; here does not rule out ROP.</p>
          </>
        ) : (
          <p className="text-sm muted">No plus status probabilities were returned for this photo.</p>
        )}
        {!retake && (
          <p className="text-sm muted">
            Confidence: <span className="ink strong tabular">{formatPercent(result.confidence, 0)}</span>
          </p>
        )}
      </div>
    </section>
  );
}

/**
 * One photo's AI result in a restrained clinical layout: (a) decision with what to do next, (b) key measures and
 * (c) the retinal image with overlay views — side by side on wide panels, stacked on narrow ones — then (d) the
 * "Why this result?" details and (e) a metadata line with the disclaimer. Pass `disclaimer={false}` only when the
 * surrounding page already shows <Disclaimer /> right next to this result.
 */
export function ImageResultView({ image, index, badgeDelay, disclaimer = true }) {
  const ids = useId();
  const r = image.result;
  const label = eyeLabel(image.eye);
  const photoLabel = `Photo ${index + 1} · ${label}`;

  if (!r) {
    return (
      <section className="result-view" aria-label={`Photo ${index + 1}, ${label}`} data-testid="image-result">
        <div className="result-empty">
          <p className="strong">{photoLabel}</p>
          <p className="muted">No result is stored for this photo.</p>
        </div>
      </section>
    );
  }

  return (
    <section className="result-view result-fade" aria-label={`Photo ${index + 1}, ${label}`} data-testid="image-result">
      <header className="result-head">
        <div className="result-head-row">
          <h3 id={`${ids}-title`} className="result-title">
            AI screening result
          </h3>
          <span className="result-photo">{photoLabel}</span>
        </div>
        <DecisionBadge code={r.decision.code} size="lg" showAdvice appearDelay={badgeDelay} />
      </header>

      <div className="result-body">
        <KeyMeasures result={r} headingId={`${ids}-measures`} />
        <section className="result-block" aria-labelledby={`${ids}-evidence`}>
          <h4 id={`${ids}-evidence`} className="result-block-title">
            Image evidence
          </h4>
          <OverlayViewer overlays={r.evidence.overlays} eyeLabel={label} />
        </section>
      </div>

      <WhyThisResult result={r} />

      <footer className="result-meta">
        <p className="result-meta-line">
          <span>{photoLabel}</span>
          {image.name && <span className="truncate">{image.name}</span>}
          <span>
            Model <span className="model-version">{r.modelVersion}</span>
          </span>
          {r.demo && <DemoTag />}
        </p>
        {disclaimer && <Disclaimer />}
      </footer>
    </section>
  );
}
