import { useState } from 'react';
import * as ToggleGroup from '@radix-ui/react-toggle-group';
import { AnimatePresence, m } from 'framer-motion';
import type { OverlayKind, Overlays } from '../api/types';
import { CROSSFADE, useMotionSafe } from '../lib/motion';
import { useSettings } from '../app/settings-context';

const OVERLAY_OPTIONS: ReadonlyArray<{ kind: OverlayKind; label: string; description: string }> = [
  { kind: 'original', label: 'Original', description: 'The photo as taken.' },
  { kind: 'vessels', label: 'Vessels', description: 'Vessel map found by the segmentation model.' },
  { kind: 'ridge', label: 'Ridge', description: 'Possible ridge (stage evidence) found by the ridge model.' },
  {
    kind: 'heatmap',
    label: 'Heatmap',
    description: 'Areas that most influenced the score (secondary evidence; vessel measurements are primary).',
  },
];

/** Overlay toggles (original / vessels / ridge / heatmap) with a crossfade between views. */
export function OverlayViewer({ overlays, eyeLabel }: { overlays: Overlays; eyeLabel: string }) {
  const [kind, setKind] = useState<OverlayKind>('original');
  const { t } = useMotionSafe();
  const { haptic } = useSettings();
  const current = OVERLAY_OPTIONS.find((o) => o.kind === kind) ?? OVERLAY_OPTIONS[0];
  const src = overlays[kind] ?? overlays.original;
  const missing = OVERLAY_OPTIONS.filter((o) => !overlays[o.kind]).map((o) => o.label.toLowerCase());

  return (
    <div className="space-y-3">
      <div className="relative aspect-square w-full overflow-hidden rounded-card bg-black" data-testid="overlay-viewer" data-view={kind}>
        <AnimatePresence initial={false}>
          {src && (
            <m.img
              key={kind}
              src={src}
              alt={`Retina, ${eyeLabel}: ${current?.label.toLowerCase()} view`}
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              transition={t(CROSSFADE)}
              className="absolute inset-0 h-full w-full object-contain"
              decoding="async"
            />
          )}
        </AnimatePresence>
      </div>
      <ToggleGroup.Root
        type="single"
        value={kind}
        onValueChange={(v) => {
          if (!v) return;
          haptic();
          setKind(v as OverlayKind);
        }}
        aria-label="Image view"
        className="grid grid-cols-2 gap-1 rounded-xl border border-line-strong bg-surface p-1 sm:grid-cols-4"
      >
        {OVERLAY_OPTIONS.map((o) => (
          <ToggleGroup.Item
            key={o.kind}
            value={o.kind}
            disabled={!overlays[o.kind]}
            className="min-h-[2.75rem] rounded-lg px-2 text-sm font-semibold text-ink hover:bg-surface-2 disabled:cursor-not-allowed disabled:text-muted disabled:line-through data-[state=on]:bg-primary data-[state=on]:text-on-primary"
          >
            {o.label}
            {!overlays[o.kind] && <span className="sr-only"> (not available)</span>}
          </ToggleGroup.Item>
        ))}
      </ToggleGroup.Root>
      <p className="text-sm text-muted" aria-live="polite">
        {current?.description}
        {missing.length > 0 && ` Not available for this photo: ${missing.join(', ')}.`}
      </p>
    </div>
  );
}
