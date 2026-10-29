import { useId } from 'react';
import { useSettings } from '../app/settings-context';
import { Monitor, Moon, Sun } from '../components/Icons';
import { Callout, PageHeader, Panel } from '../components/ui';
import '../styles/forms.css';

const THEME_OPTIONS = [
  { value: 'light', label: 'Light', icon: Sun },
  { value: 'dark', label: 'Dark', icon: Moon },
  { value: 'system', label: 'System', icon: Monitor },
];

const TEXT_OPTIONS = [
  { value: 'normal', label: 'Normal', sample: 'text-base' },
  { value: 'large', label: 'Large', sample: 'text-lg' },
  { value: 'x-large', label: 'Extra large', sample: 'text-xl' },
];

/** One setting chosen from a few native radios (arrow keys and screen readers work out of the box). */
function RadioSetting({ legend, hint, name, options, value, onChange }) {
  const hintId = useId();
  return (
    <fieldset className="setting-row" aria-describedby={hintId}>
      <legend className="sr-only">{legend}</legend>
      <div className="setting-text" aria-hidden="true">
        <p className="setting-label">{legend}</p>
      </div>
      <div className="stack-sm">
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
        <p id={hintId} className="setting-hint">
          {hint}
        </p>
      </div>
    </fieldset>
  );
}

/** Settings: theme, text size and vibration, saved on this device. */
export default function Settings() {
  const { settings, update, persisted } = useSettings();
  const vibrationId = useId();
  const vibrationHint = useId();
  const canVibrate = typeof navigator !== 'undefined' && typeof navigator.vibrate === 'function';

  return (
    <div className="settings stack-lg">
      <PageHeader title="Settings" subtitle="Display and interaction preferences, saved on this device only" />

      <Panel title="Display" flush>
        <div className="setting-list">
          <RadioSetting
            legend="Theme"
            hint="System follows the light or dark setting of this device."
            name="theme"
            options={THEME_OPTIONS}
            value={settings.theme}
            onChange={(theme) => update({ theme })}
          />
          <RadioSetting
            legend="Text size"
            hint="Makes all text in the app larger."
            name="text-size"
            options={TEXT_OPTIONS}
            value={settings.textSize}
            onChange={(textSize) => update({ textSize })}
          />
        </div>
      </Panel>

      <Panel title="Interaction" flush>
        <div className="setting-row setting-row-inline">
          <div className="setting-text">
            <label htmlFor={vibrationId} className="setting-label">
              Vibrate on tap
            </label>
            <p id={vibrationHint} className="setting-hint">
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
      </Panel>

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
