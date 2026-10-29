import { CAMERAS } from '../../api/constants';
import { todayIso } from '../../lib/format';
import { Disclosure } from '../Disclosure';
import { Field } from '../Field';
import { Calendar } from '../Icons';

/**
 * Optional visit details (PMA today, camera, visit date), editable until the first photo is saved: they belong to
 * the session and are sent with its first photo. Errors come from validateVisit in the parent.
 */
export function VisitDetailsForm({ value, onChange, errors, open, onOpenChange, disabled }) {
  const today = todayIso();
  const set = (field) => (e) => onChange({ ...value, [field]: e.target.value });
  return (
    <Disclosure
      title="Visit details (optional)"
      icon={<Calendar className="icon" />}
      open={open}
      onOpenChange={onOpenChange}
      className="ws-visit"
      contentClassName="ws-visit-body stack"
      contentTestId="visit-details"
    >
      <p className="text-sm muted">
        Stored with the screening for the record and report. The AI reads the photo alone.
      </p>
      <Field label="PMA today (weeks)" optional hint="Gestational age at birth plus weeks since birth." error={errors.pmaWeeks}>
        <input
          className="field-input"
          inputMode="decimal"
          value={value.pmaWeeks}
          onChange={set('pmaWeeks')}
          disabled={disabled}
          autoComplete="off"
        />
      </Field>
      <Field label="Camera" optional error={errors.camera}>
        <select className="field-input" value={value.camera} onChange={set('camera')} disabled={disabled}>
          <option value="">Not recorded</option>
          {CAMERAS.map((c) => (
            <option key={c.code} value={c.code}>
              {c.label}
            </option>
          ))}
        </select>
      </Field>
      <Field label="Visit date" error={errors.date}>
        <input type="date" className="field-input" max={today} value={value.date} onChange={set('date')} disabled={disabled} required />
      </Field>
    </Disclosure>
  );
}
