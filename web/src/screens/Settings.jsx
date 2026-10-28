import { useId } from 'react';
import { useSettings } from '../app/settings-context';
import { Monitor, Moon, Sun } from '../components/Icons';
import { Callout, PageHeading } from '../components/ui';

const THEME_OPTIONS = [
  { value: 'system', label: 'Same as device', icon: Monitor },
  { value: 'light', label: 'Light', icon: Sun },
  { value: 'dark', label: 'Dark', icon: Moon },
];

const TEXT_OPTIONS = [
  { value: 'normal', label: 'Normal', sample: 'text-base' },
  { value: 'large', label: 'Large', sample: 'text-lg' },
  { value: 'x-large', label: 'Extra large', sample: 'text-xl' },
];

/** Segmented group of native radios (arrow keys and screen readers work out of the box). */
function RadioCards({ legend, name, options, value, onChange }) {
  return (
    <fieldset className="card card-pad">
      <legend className="sr-only">{legend}</legend>
      <p aria-hidden="true" className="fieldset-title">
        {legend}
      </p>
      <div className="radio-cards">
        {options.map((o) => {
          const checked = o.value === value;
          const Icon = o.icon;
          return (
            <label key={o.value} className={`radio-card${checked ? ' is-checked' : ''}`}>
              <input type="radio" name={name} value={o.value} checked={checked} onChange={() => onChange(o.value)} className="radio-input" />
              {Icon && <Icon className="icon primary-icon" />}
              <span className={`medium ${o.sample ?? ''}`}>{o.label}</span>
            </label>
          );
        })}
      </div>
    </fieldset>
  );
}

/** Screen 9 — Settings: theme, vibration, text size (saved on this device). */
export default function Settings() {
  const { settings, update, persisted } = useSettings();
  const vibrationId = useId();
  const vibrationHint = useId();
  const canVibrate = typeof navigator !== 'undefined' && typeof navigator.vibrate === 'function';

  return (
    <div className="page-md stack-lg">
      <PageHeading title="Settings" subtitle="Saved on this device only.">
        Settings
      </PageHeading>

      <RadioCards legend="Theme" name="theme" options={THEME_OPTIONS} value={settings.theme} onChange={(theme) => update({ theme })} />

      <div className="card card-pad setting-row">
        <div>
          <label htmlFor={vibrationId} className="setting-label">
            Vibrate on tap
          </label>
          <p id={vibrationHint} className="text-sm muted mt-1">
            A short buzz confirms each tap. {canVibrate ? '' : 'This device or browser does not support vibration.'}
          </p>
        </div>
        <span className="switch">
          <input
            id={vibrationId}
            type="checkbox"
            role="switch"
            className="switch-input"
            checked={settings.vibration}
            onChange={(e) => {
              const vibration = e.target.checked;
              update({ vibration });
              // A short buzz confirms that vibration is now on (haptic() still sees the old setting here).
              if (vibration && canVibrate) {
                try {
                  navigator.vibrate(10);
                } catch {
                  /* vibration is optional */
                }
              }
            }}
            aria-describedby={vibrationHint}
          />
          <span className="switch-track" aria-hidden="true">
            <span className="switch-thumb" />
          </span>
        </span>
      </div>

      <RadioCards legend="Text size" name="text-size" options={TEXT_OPTIONS} value={settings.textSize} onChange={(textSize) => update({ textSize })} />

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
