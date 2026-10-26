import { lazy, Suspense, useState } from 'react';
import * as Collapsible from '@radix-ui/react-collapsible';
import * as Tooltip from '@radix-ui/react-tooltip';
import { m } from 'framer-motion';
import { ChevronDown, HelpCircle } from 'lucide-react';
import type { ImageResult, ScreeningImage } from '../api/types';
import { eyeLabel, formatNumber, formatPercent, MISSING } from '../lib/format';
import { SLIDE_UP, useMotionSafe } from '../lib/motion';
import { DecisionBadge } from './DecisionBadge';
import { OverlayViewer } from './OverlayViewer';
import { VsiGauge } from './VsiGauge';
import { ScrollRegion, Skeleton, StatusLine } from './ui';

const ProbabilityChart = lazy(() => import('./charts/ProbabilityChart'));

function yesNo(v: boolean | null): string {
  if (v === null) return MISSING;
  return v ? 'Yes' : 'No';
}

/** Vessel measurements table (CLAUDE.md B5.4). Values are the ML service's measurements, shown as received. */
export function VesselTable({ result }: { result: ImageResult }) {
  const f = result.evidence.vesselFeatures;
  const rows: Array<[string, string, string]> = [
    ['Tortuosity, 10 most twisted branches', formatNumber(f?.tortuosityTop10, 2), 'path length ÷ straight distance (1 = straight)'],
    ['Tortuosity, median branch', formatNumber(f?.tortuosityMedian, 2), 'path length ÷ straight distance'],
    ['Vessel width, widest 20%', f?.widthTop20Px == null ? MISSING : `${formatNumber(f.widthTop20Px, 1)} px`, 'pixels in the analysed image'],
    ['Vessel density', formatPercent(f?.density, 1), 'vessel area ÷ area around the optic disc'],
    ['Branches measured', f?.branches == null ? MISSING : String(Math.round(f.branches)), 'vessel segments in the region'],
    ['Optic disc found', yesNo(f?.discFound ?? result.evidence.disc?.found ?? null), 'centre of the measured region'],
  ];
  return (
    <ScrollRegion label="Vessel measurements">
      <table className="w-full text-left text-sm" data-testid="vessel-table">
        <caption className="mb-2 text-left text-sm text-muted">
          Measured in a ring around the optic disc (2.5 disc diameters), excluding the disc.
        </caption>
        <thead>
          <tr className="border-b border-line text-muted">
            <th scope="col" className="py-2 pr-4 font-medium">
              Measurement
            </th>
            <th scope="col" className="py-2 pr-4 font-medium">
              Value
            </th>
            <th scope="col" className="hidden py-2 font-medium sm:table-cell">
              Meaning
            </th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([name, value, meaning]) => (
            <tr key={name} className="border-b border-line last:border-0">
              <th scope="row" className="py-2 pr-4 font-medium text-ink">
                {name}
              </th>
              <td className="py-2 pr-4 font-semibold tabular-nums text-ink">{value}</td>
              <td className="hidden py-2 text-muted sm:table-cell">{meaning}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </ScrollRegion>
  );
}

function ProbabilityTable({ result }: { result: ImageResult }) {
  const p = result.probs;
  return (
    <table className="w-full text-left text-sm" data-testid="probability-table">
      <caption className="sr-only">Class probabilities</caption>
      <thead>
        <tr className="border-b border-line text-muted">
          <th scope="col" className="py-2 pr-4 font-medium">
            Plus status
          </th>
          <th scope="col" className="py-2 font-medium">
            Probability
          </th>
        </tr>
      </thead>
      <tbody>
        {(
          [
            ['Normal', p?.normal],
            ['Pre-plus', p?.preplus],
            ['Plus', p?.plus],
          ] as const
        ).map(([label, v]) => (
          <tr key={label} className="border-b border-line last:border-0">
            <th scope="row" className="py-2 pr-4 font-medium text-ink">
              {label}
            </th>
            <td className="py-2 font-semibold tabular-nums text-ink">{formatPercent(v, 1)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function InfoTip({ label, children }: { label: string; children: string }) {
  return (
    <Tooltip.Root>
      <Tooltip.Trigger asChild>
        <button
          type="button"
          aria-label={label}
          className="inline-flex h-11 w-11 items-center justify-center rounded-full text-muted hover:bg-surface-2"
        >
          <HelpCircle aria-hidden="true" className="h-5 w-5" />
        </button>
      </Tooltip.Trigger>
      <Tooltip.Portal>
        <Tooltip.Content sideOffset={4} className="z-50 max-w-xs rounded-lg bg-[var(--text)] px-3 py-2 text-sm text-[var(--bg)] shadow-lift">
          {children}
          <Tooltip.Arrow className="fill-[var(--text)]" />
        </Tooltip.Content>
      </Tooltip.Portal>
    </Tooltip.Root>
  );
}

/** Flags: photo quality, unusual image (OOD) and bleeding — each as icon + words. */
function Flags({ result }: { result: ImageResult }) {
  const q = result.quality;
  return (
    <ul className="space-y-3" data-testid="result-flags">
      <li>
        {q.ok ? (
          <StatusLine status="ok">Photo quality: good enough to read</StatusLine>
        ) : (
          <StatusLine status="warn">
            Photo quality: needs a retake{q.reasons.length > 0 && ` — ${q.reasons.join('; ')}`}
          </StatusLine>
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
export function WhyThisResult({ result }: { result: ImageResult }) {
  const [open, setOpen] = useState(false);
  return (
    <Collapsible.Root open={open} onOpenChange={setOpen} className="card">
      <Collapsible.Trigger className="flex min-h-[3.5rem] w-full items-center justify-between gap-2 rounded-card px-4 text-left text-lg font-semibold text-ink sm:px-6">
        Why this result?
        <ChevronDown aria-hidden="true" className={`h-5 w-5 text-muted transition-transform ${open ? 'rotate-180' : ''}`} />
      </Collapsible.Trigger>
      <Collapsible.Content className="space-y-6 border-t border-line px-4 py-4 sm:px-6" data-testid="why-content">
        <section aria-labelledby="why-reasons" className="space-y-2">
          <h3 id="why-reasons" className="font-semibold text-ink">
            Decision reasons
          </h3>
          {result.decision.reasons.length ? (
            <ul className="list-disc space-y-1 pl-5 text-ink">
              {result.decision.reasons.map((r) => (
                <li key={r}>{r}</li>
              ))}
            </ul>
          ) : (
            <p className="text-muted">No reasons were returned for this decision.</p>
          )}
        </section>

        <section aria-labelledby="why-vessels" className="space-y-2">
          <h3 id="why-vessels" className="font-semibold text-ink">
            Vessel measurements
          </h3>
          <VesselTable result={result} />
        </section>

        <section aria-labelledby="why-probs" className="space-y-2">
          <h3 id="why-probs" className="font-semibold text-ink">
            Class probabilities
          </h3>
          {result.probs ? (
            <Suspense fallback={<Skeleton className="h-40 w-full" />}>
              <ProbabilityChart probs={result.probs} />
            </Suspense>
          ) : null}
          <ProbabilityTable result={result} />
          <dl className="grid grid-cols-1 gap-2 text-sm sm:grid-cols-2">
            <div className="flex items-center justify-between gap-2 rounded-xl bg-surface-2 px-4 py-2">
              <dt className="text-muted">Confidence</dt>
              <dd className="font-semibold tabular-nums text-ink">{formatPercent(result.confidence, 0)}</dd>
            </div>
            <div className="flex items-center justify-between gap-2 rounded-xl bg-surface-2 px-4 py-1">
              <dt className="inline-flex items-center text-muted">
                Calibrated
                <InfoTip label="What does calibrated mean?">
                  Calibrated probabilities were adjusted on validation photos (never test photos) so that they match how often
                  the model is right on similar photos.
                </InfoTip>
              </dt>
              <dd className="font-semibold text-ink">{yesNo(result.calibrated)}</dd>
            </div>
          </dl>
        </section>

        <section aria-labelledby="why-flags" className="space-y-2">
          <h3 id="why-flags" className="font-semibold text-ink">
            Safety checks
          </h3>
          <Flags result={result} />
        </section>

        <p className="text-sm text-muted">
          Model version: <span className="font-medium text-ink">{result.modelVersion}</span>
          {result.stubComponents.length > 0 && ` · placeholder components: ${result.stubComponents.join(', ')}`}
        </p>
      </Collapsible.Content>
    </Collapsible.Root>
  );
}

/** One photo's result: slides up; decision badge, gauge, overlays and the "Why this result?" disclosure. */
export function ImageResultView({ image, index, badgeDelay }: { image: ScreeningImage; index: number; badgeDelay?: number }) {
  const { t } = useMotionSafe();
  const r = image.result;
  const label = eyeLabel(image.eye);

  if (!r) {
    return (
      <div className="card p-6">
        <p className="font-semibold text-ink">
          Photo {index + 1} · {label}
        </p>
        <p className="mt-2 text-muted">No result is stored for this photo.</p>
      </div>
    );
  }

  const retake = r.decision.code === 'RETAKE';

  return (
    <m.section
      initial={{ opacity: 0, y: 24 }}
      animate={{ opacity: 1, y: 0 }}
      transition={t(SLIDE_UP)}
      className="space-y-4"
      aria-label={`Photo ${index + 1}, ${label}`}
      data-testid="image-result"
    >
      <div className="grid gap-4 lg:grid-cols-2">
        <div className="card space-y-4 p-4 sm:p-6">
          <p className="text-sm font-medium text-muted">
            Photo {index + 1} · {label}
          </p>
          <DecisionBadge code={r.decision.code} size="lg" showAdvice appearDelay={badgeDelay} />
          <VsiGauge value={retake ? null : r.vsi} emptyText="No score: the photo must be retaken first." />
          <p className="text-sm text-muted">
            The vascular severity index (VSI) runs from 1 (normal vessels) to 9 (plus disease). It is this project's
            own index, not a clinical grade.
          </p>
        </div>
        <div className="card p-4 sm:p-6">
          <OverlayViewer overlays={r.evidence.overlays} eyeLabel={label} />
        </div>
      </div>
      <WhyThisResult result={r} />
    </m.section>
  );
}
