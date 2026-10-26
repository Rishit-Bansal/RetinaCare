import { useId } from 'react';
import * as Switch from '@radix-ui/react-switch';
import { Monitor, Moon, Sun, type LucideIcon } from 'lucide-react';
import { useSettings } from '../app/settings-context';
import { Callout, PageHeading } from '../components/ui';
import type { TextSize, ThemeSetting } from '../lib/settings';

interface Option<T extends string> {
  value: T;
  label: string;
  icon?: LucideIcon;
  sample?: string;
}

const THEME_OPTIONS: Option<ThemeSetting>[] = [
  { value: 'system', label: 'Same as device', icon: Monitor },
  { value: 'light', label: 'Light', icon: Sun },
  { value: 'dark', label: 'Dark', icon: Moon },
];

const TEXT_OPTIONS: Option<TextSize>[] = [
  { value: 'normal', label: 'Normal', sample: 'text-base' },
  { value: 'large', label: 'Large', sample: 'text-lg' },
  { value: 'x-large', label: 'Extra large', sample: 'text-xl' },
];

/** Accessible segmented radio group (native radios, so arrow keys and screen readers work out of the box). */
function RadioCards<T extends string>({
  legend,
  name,
  options,
  value,
  onChange,
}: {
  legend: string;
  name: string;
  options: Option<T>[];
  value: T;
  onChange: (v: T) => void;
}) {
  return (
    <fieldset className="card p-4 sm:p-6">
      <legend className="sr-only">{legend}</legend>
      <p aria-hidden="true" className="mb-3 text-lg font-semibold text-ink">
        {legend}
      </p>
      <div className="grid gap-2 sm:grid-cols-3">
        {options.map((o) => {
          const checked = o.value === value;
          const Icon = o.icon;
          return (
            <label
              key={o.value}
              className={`flex min-h-[3.5rem] cursor-pointer items-center gap-3 rounded-xl border-2 px-4 py-2 focus-within:outline focus-within:outline-[3px] focus-within:outline-offset-2 focus-within:outline-[var(--focus)] ${
                checked ? 'border-primary bg-primary-soft' : 'border-line bg-surface hover:border-line-strong'
              }`}
            >
              <input
                type="radio"
                name={name}
                value={o.value}
                checked={checked}
                onChange={() => onChange(o.value)}
                className="h-5 w-5 accent-[var(--primary)]"
              />
              {Icon && <Icon aria-hidden="true" className="h-5 w-5 text-primary" />}
              <span className={`font-medium text-ink ${o.sample ?? ''}`}>{o.label}</span>
            </label>
          );
        })}
      </div>
    </fieldset>
  );
}

/** Screen 9 — Settings: theme, vibration, text size (saved on this device). */
export default function Settings() {
  const { settings, update, persisted, haptic } = useSettings();
  const vibrationId = useId();
  const vibrationHint = useId();
  const canVibrate = typeof navigator !== 'undefined' && typeof navigator.vibrate === 'function';

  return (
    <div className="mx-auto max-w-3xl space-y-6">
      <PageHeading title="Settings" subtitle="Saved on this device only.">
        Settings
      </PageHeading>

      <RadioCards legend="Theme" name="theme" options={THEME_OPTIONS} value={settings.theme} onChange={(theme) => update({ theme })} />

      <div className="card flex items-start justify-between gap-4 p-4 sm:p-6">
        <div>
          <label htmlFor={vibrationId} className="text-lg font-semibold text-ink">
            Vibrate on tap
          </label>
          <p id={vibrationHint} className="mt-1 text-sm text-muted">
            A short buzz confirms each tap. {canVibrate ? '' : 'This device or browser does not support vibration.'}
          </p>
        </div>
        <Switch.Root
          id={vibrationId}
          checked={settings.vibration}
          onCheckedChange={(vibration) => {
            update({ vibration });
            if (vibration) haptic();
          }}
          aria-describedby={vibrationHint}
          className="relative inline-flex h-11 w-[4.5rem] shrink-0 items-center rounded-full border-2 border-line-strong bg-surface-2 transition-colors data-[state=checked]:border-primary data-[state=checked]:bg-primary"
        >
          <Switch.Thumb className="block h-7 w-7 translate-x-1 rounded-full bg-[var(--muted)] shadow transition-transform data-[state=checked]:translate-x-[2.1rem] data-[state=checked]:bg-on-primary" />
        </Switch.Root>
      </div>

      <RadioCards
        legend="Text size"
        name="text-size"
        options={TEXT_OPTIONS}
        value={settings.textSize}
        onChange={(textSize) => update({ textSize })}
      />

      <div aria-live="polite">
        {!persisted && (
          <Callout status="warn" title="Settings could not be saved">
            This browser blocks storage, so the settings last for this visit only.
          </Callout>
        )}
      </div>
    </div>
  );
}
