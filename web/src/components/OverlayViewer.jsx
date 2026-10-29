import { useEffect, useState } from 'react';
import { Segmented } from './Segmented';

const OVERLAY_OPTIONS = [
  { kind: 'original', label: 'Original', description: 'The photo as taken.' },
  { kind: 'vessels', label: 'Vessels', description: 'Vessel map found by the segmentation model.' },
  { kind: 'ridge', label: 'Ridge', description: 'Possible ridge (stage evidence) found by the ridge model.' },
  {
    kind: 'heatmap',
    label: 'Heatmap',
    description: 'Areas that most influenced the score (secondary evidence; vessel measurements are primary).',
  },
];

const FADE_MS = 160;

const reducedMotion = () =>
  typeof window !== 'undefined' && typeof window.matchMedia === 'function' && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

/**
 * Retinal image with view toggles (original / vessels / ridge / heatmap). The image is letterboxed (object-fit:
 * contain), never cropped or stretched. Switching views is a short crossfade (instant under prefers-reduced-motion).
 * `overlays` maps each kind to an image URL or null (not produced for this photo).
 */
export function OverlayViewer({ overlays, eyeLabel }) {
  const [view, setView] = useState({ kind: 'original', previous: null });
  // The leaving image is removed after the fade even when no animationend event fires (e.g. animations disabled).
  useEffect(() => {
    if (!view.previous) return undefined;
    const t = setTimeout(() => setView((v) => (v.previous ? { ...v, previous: null } : v)), FADE_MS + 80);
    return () => clearTimeout(t);
  }, [view]);
  const kind = view.kind;
  const current = OVERLAY_OPTIONS.find((o) => o.kind === kind) ?? OVERLAY_OPTIONS[0];
  const srcOf = (k) => overlays[k] ?? overlays.original;
  const src = srcOf(kind);
  const previousSrc = view.previous ? srcOf(view.previous) : null;
  const missing = OVERLAY_OPTIONS.filter((o) => !overlays[o.kind]).map((o) => o.label.toLowerCase());

  const options = OVERLAY_OPTIONS.map((o) => ({
    value: o.kind,
    label: o.label,
    disabled: !overlays[o.kind],
    note: overlays[o.kind] ? undefined : ' (not available)',
  }));

  return (
    <div className="overlay">
      <div className="overlay-viewer" data-testid="overlay-viewer" data-view={kind}>
        {previousSrc && previousSrc !== src && (
          <img key={`out-${view.previous}`} src={previousSrc} alt="" className="overlay-img is-leaving" decoding="async" />
        )}
        {src ? (
          <img
            key={kind}
            src={src}
            alt={`Retina, ${eyeLabel}: ${current.label.toLowerCase()} view`}
            className={`overlay-img${view.previous ? ' is-entering' : ''}`}
            decoding="async"
            onAnimationEnd={() => setView((v) => (v.kind === kind ? { ...v, previous: null } : v))}
          />
        ) : (
          <p className="overlay-missing">No image is available for this photo.</p>
        )}
      </div>
      <Segmented
        label="Image view"
        options={options}
        value={kind}
        onChange={(next) => setView((v) => ({ kind: next, previous: reducedMotion() ? null : v.kind }))}
        className="segmented-overlay"
      />
      <p className="overlay-caption" aria-live="polite">
        <span className="strong">{current.label}:</span> {current.description}
        {missing.length > 0 && ` Not available for this photo: ${missing.join(', ')}.`}
      </p>
    </div>
  );
}
