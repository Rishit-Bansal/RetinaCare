import { useId, useRef, useState } from 'react';
import { eyeLabel, formatNumber, formatPercent, MISSING } from '../lib/format';
import { DecisionBadge } from './DecisionBadge';
import { Disclosure } from './Disclosure';
import { HelpCircle } from './Icons';
import { OverlayViewer } from './OverlayViewer';
import { VsiGauge } from './VsiGauge';
import { ScrollRegion, StatusLine } from './ui';

function yesNo(v) {
  if (v === null || v === undefined) return MISSING;
  return v ? 'Yes' : 'No';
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
    <ScrollRegion label="Vessel measurements">
      <table className="table" data-testid="vessel-table">
        <caption className="table-caption">Measured in a ring around the optic disc (2.5 disc diameters), excluding the disc.</caption>
        <thead>
          <tr>
            <th scope="col">Measurement</th>
            <th scope="col">Value</th>
            <th scope="col" className="hide-on-phone">
              Meaning
            </th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([name, value, meaning]) => (
            <tr key={name}>
              <th scope="row">{name}</th>
              <td className="strong tabular">{value}</td>
              <td className="muted hide-on-phone">{meaning}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </ScrollRegion>
  );
}

const PROB_ROWS = [
  ['Normal', 'normal', 'tone-ok'],
  ['Pre-plus', 'preplus', 'tone-warn'],
  ['Plus', 'plus', 'tone-danger'],
];

/** Class probabilities as horizontal bars (decorative; the table below carries the same numbers). */
function ProbabilityBars({ probs }) {
  return (
    <div className="prob-bars" aria-hidden="true" data-testid="probability-chart">
      {PROB_ROWS.map(([label, key, tone]) => {
        const pct = Math.round(Math.min(1, Math.max(0, probs[key])) * 1000) / 10;
        return (
          <div key={key} className={`prob-bar ${tone}`}>
            <span className="prob-bar-label">{label}</span>
            <span className="prob-bar-track">
              <span className="prob-bar-fill" style={{ width: `${pct}%` }} />
            </span>
            <span className="prob-bar-value tabular">{pct}%</span>
          </div>
        );
      })}
    </div>
  );
}

function ProbabilityTable({ result }) {
  const p = result.probs;
  return (
    <table className="table" data-testid="probability-table">
      <caption className="sr-only">Class probabilities</caption>
      <thead>
        <tr>
          <th scope="col">Plus status</th>
          <th scope="col">Probability</th>
        </tr>
      </thead>
      <tbody>
        {PROB_ROWS.map(([label, key]) => (
          <tr key={key}>
            <th scope="row">{label}</th>
            <td className="strong tabular">{formatPercent(p?.[key], 1)}</td>
          </tr>
        ))}
      </tbody>
    </table>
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
        <HelpCircle className="icon" />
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
    <ul className="stack-md" data-testid="result-flags">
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

/** "Why this result?" disclosure: reasons, vessel measurements, probabilities, confidence, calibration and flags. */
export function WhyThisResult({ result }) {
  const ids = useId();
  return (
    <Disclosure
      title="Why this result?"
      className="card why"
      triggerClassName="why-trigger"
      contentClassName="why-content stack-lg"
      contentTestId="why-content"
    >
      <section aria-labelledby={`${ids}-reasons`} className="stack-sm">
        <h3 id={`${ids}-reasons`} className="section-title">
          Decision reasons
        </h3>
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

      <section aria-labelledby={`${ids}-vessels`} className="stack-sm">
        <h3 id={`${ids}-vessels`} className="section-title">
          Vessel measurements
        </h3>
        <VesselTable result={result} />
      </section>

      <section aria-labelledby={`${ids}-probs`} className="stack-sm">
        <h3 id={`${ids}-probs`} className="section-title">
          Class probabilities
        </h3>
        {result.probs && <ProbabilityBars probs={result.probs} />}
        <ProbabilityTable result={result} />
        <dl className="facts">
          <div className="fact">
            <dt className="muted">Confidence</dt>
            <dd className="strong tabular">{formatPercent(result.confidence, 0)}</dd>
          </div>
          <div className="fact fact-tight">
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

      {(result.ropSigns.prob !== null || result.ropSigns.stageProbs) && (
        <section aria-labelledby={`${ids}-rop`} className="stack-sm" data-testid="rop-signs">
          <h3 id={`${ids}-rop`} className="section-title">
            Signs of ROP (stage evidence)
          </h3>
          <dl className="facts">
            {result.ropSigns.prob !== null && (
              <div className="fact">
                <dt className="muted">Chance of ROP signs (ridge or demarcation line)</dt>
                <dd className="strong tabular">{formatPercent(result.ropSigns.prob, 0)}</dd>
              </div>
            )}
            {result.ropSigns.stageProbs && (
              <div className="fact">
                <dt className="muted">Most likely stage (rough estimate)</dt>
                <dd className="strong">{result.ropSigns.likelyStage === 0 ? 'No ROP stage' : `Stage ${result.ropSigns.likelyStage}`}</dd>
              </div>
            )}
          </dl>
          <p className="text-sm muted">
            The severity score is about plus disease (vessel width and twisting). When the chance of ROP signs is high
            enough, the photo is sent for specialist review even without plus signs. The stage is a rough estimate shown as
            supporting evidence; the Ridge view shows where a ridge was found.
          </p>
        </section>
      )}

      <section aria-labelledby={`${ids}-flags`} className="stack-sm">
        <h3 id={`${ids}-flags`} className="section-title">
          Safety checks
        </h3>
        <Flags result={result} />
      </section>

      <p className="text-sm muted">
        Model version: <span className="model-version">{result.modelVersion}</span>
        {result.stubComponents.length > 0 && ` · placeholder components: ${result.stubComponents.join(', ')}`}
      </p>
    </Disclosure>
  );
}

/** One photo's result: slides up; decision badge, gauge, overlays and the "Why this result?" disclosure. */
export function ImageResultView({ image, index, badgeDelay }) {
  const r = image.result;
  const label = eyeLabel(image.eye);

  if (!r) {
    return (
      <div className="card card-pad-lg">
        <p className="strong">
          Photo {index + 1} · {label}
        </p>
        <p className="muted mt-2">No result is stored for this photo.</p>
      </div>
    );
  }

  const retake = r.decision.code === 'RETAKE';

  return (
    <section className="stack slide-up" aria-label={`Photo ${index + 1}, ${label}`} data-testid="image-result">
      <div className="result-grid">
        <div className="card card-pad stack">
          <p className="text-sm muted medium">
            Photo {index + 1} · {label}
          </p>
          <DecisionBadge code={r.decision.code} size="lg" showAdvice appearDelay={badgeDelay} />
          <VsiGauge value={retake ? null : r.vsi} emptyText="No score: the photo must be retaken first." />
          <p className="text-sm muted">
            The vascular severity index (VSI) runs from 1 (normal vessels) to 9 (plus disease). It is this project&apos;s
            own index, not a clinical grade.
          </p>
        </div>
        <div className="card card-pad">
          <OverlayViewer overlays={r.evidence.overlays} eyeLabel={label} />
        </div>
      </div>
      <WhyThisResult result={r} />
    </section>
  );
}
