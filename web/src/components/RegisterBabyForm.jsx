import { useEffect, useRef, useState } from 'react';
import { isApiError } from '../api/client';
import { useCreatePatient } from '../api/hooks';
import { BW_RANGE, GA_RANGE, hasErrors, parseOptionalNumber, validateBaby } from '../lib/validation';
import { Button } from './Button';
import { Field } from './Field';
import { Callout } from './ui';

const EMPTY = { babyCode: '', gaWeeks: '', bwGrams: '' };
const FIELDS = ['babyCode', 'gaWeeks', 'bwGrams'];

/**
 * Turn an API error into messages next to the fields: 409 (the code is already registered) goes to the baby code,
 * 400 field details go to their field. Anything else is shown above the buttons.
 */
function apiFieldErrors(error) {
  if (!isApiError(error)) return {};
  if (error.status === 409) return { babyCode: error.message || 'A baby with this code is already registered.' };
  const out = {};
  for (const d of error.details ?? []) {
    const field = FIELDS.find((f) => d.path === f || d.path.endsWith(`.${f}`));
    if (field && !out[field]) out[field] = d.message;
  }
  return out;
}

/**
 * Register a baby: baby code (required, no names), gestational age at birth and birth weight (optional).
 * Validates in the browser first, then shows the API's answer (e.g. a duplicate code) next to the field.
 * `onRegistered(patient)` runs after the API created the record; `onCancel` adds a Cancel button (dialogs);
 * `focusOnMount` puts the cursor in the baby code field.
 */
export function RegisterBabyForm({ submitLabel = 'Register baby', onRegistered, onCancel, focusOnMount = false }) {
  const createPatient = useCreatePatient();
  const [form, setForm] = useState(EMPTY);
  const [errors, setErrors] = useState({});
  const [formError, setFormError] = useState(null);
  const refs = { babyCode: useRef(null), gaWeeks: useRef(null), bwGrams: useRef(null) };
  const codeRef = refs.babyCode;

  useEffect(() => {
    if (focusOnMount) codeRef.current?.focus();
  }, [focusOnMount, codeRef]);

  const focusFirstError = (errs) => {
    const first = FIELDS.find((f) => errs[f]);
    if (first) refs[first].current?.focus();
  };

  const change = (field) => (e) => {
    const value = e.target.value;
    setForm((prev) => ({ ...prev, [field]: value }));
    if (errors[field]) setErrors((prev) => ({ ...prev, [field]: undefined }));
  };

  const onSubmit = (e) => {
    e.preventDefault();
    if (createPatient.isPending) return;
    const errs = validateBaby(form);
    setErrors(errs);
    setFormError(null);
    if (hasErrors(errs)) {
      focusFirstError(errs);
      return;
    }
    createPatient.mutate(
      { babyCode: form.babyCode.trim(), gaWeeks: parseOptionalNumber(form.gaWeeks), bwGrams: parseOptionalNumber(form.bwGrams) },
      {
        onSuccess: (patient) => {
          setForm(EMPTY);
          onRegistered?.(patient);
        },
        onError: (error) => {
          const fieldErrs = apiFieldErrors(error);
          if (hasErrors(fieldErrs)) {
            setErrors(fieldErrs);
            focusFirstError(fieldErrs);
          } else {
            setFormError(error instanceof Error ? error.message : 'Please try again.');
          }
        },
      },
    );
  };

  return (
    <form noValidate onSubmit={onSubmit} className="register-form stack">
      <Field label="Baby code" hint="The code used on the NICU chart; no names" error={errors.babyCode}>
        <input
          ref={refs.babyCode}
          className="field-input"
          name="babyCode"
          value={form.babyCode}
          onChange={change('babyCode')}
          autoComplete="off"
          spellCheck={false}
          required
          aria-required="true"
        />
      </Field>
      <div className="register-grid">
        <Field
          label="Gestational age at birth (weeks)"
          optional
          hint={`Between ${GA_RANGE.min} and ${GA_RANGE.max} weeks.`}
          error={errors.gaWeeks}
        >
          <input
            ref={refs.gaWeeks}
            className="field-input"
            name="gaWeeks"
            inputMode="decimal"
            autoComplete="off"
            value={form.gaWeeks}
            onChange={change('gaWeeks')}
          />
        </Field>
        <Field label="Birth weight (grams)" optional hint={`Between ${BW_RANGE.min} and ${BW_RANGE.max} g.`} error={errors.bwGrams}>
          <input
            ref={refs.bwGrams}
            className="field-input"
            name="bwGrams"
            inputMode="numeric"
            autoComplete="off"
            value={form.bwGrams}
            onChange={change('bwGrams')}
          />
        </Field>
      </div>
      <p className="text-sm muted">
        Gestational age and birth weight are kept for the record and the report. The screening result is read from the
        photo alone.
      </p>
      {formError && (
        <Callout status="danger" title="Could not register the baby" role="alert">
          {formError}
        </Callout>
      )}
      <div className="register-actions">
        {onCancel && (
          <Button variant="secondary" onClick={onCancel} disabled={createPatient.isPending}>
            Cancel
          </Button>
        )}
        <Button type="submit" loading={createPatient.isPending}>
          {submitLabel}
        </Button>
      </div>
    </form>
  );
}
