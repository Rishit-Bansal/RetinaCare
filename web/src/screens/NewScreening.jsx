import { useCallback, useEffect, useId, useRef, useState } from 'react';
import { useNavigate, useSearchParams } from 'react-router-dom';
import { useCreatePatient, useCreateScreening, usePatient, usePatientSearch } from '../api/hooks';
import { CAMERAS } from '../api/constants';
import { AnalysisProgress } from '../components/AnalysisProgress';
import { Button } from '../components/Button';
import { ConfirmDialog } from '../components/ConfirmDialog';
import { Disclosure } from '../components/Disclosure';
import { Field } from '../components/Field';
import { ArrowLeft, ArrowRight, ImagePlus, ScanEye, Search, Trash, UserPlus } from '../components/Icons';
import { Segmented } from '../components/Segmented';
import { Callout, PageHeading, Skeleton } from '../components/ui';
import { formatGrams, formatWeeks, todayIso } from '../lib/format';
import { useStagedProgress } from '../lib/progress';
import { ACCEPTED_TYPES, MAX_UPLOAD_BYTES, resizeOrOriginal } from '../lib/resizeImage';
import { hasErrors, parseOptionalNumber, validateBaby, validateVisit } from '../lib/validation';

const STEPS = ['Baby', 'Visit', 'Photos'];
const MAX_PHOTOS = 4;
/** Raw files may be larger than the API limit: they are resized in the browser before upload. */
const MAX_RAW_BYTES = 40 * 1024 * 1024;
const EMPTY_BABY_FORM = { babyCode: '', gaWeeks: '', bwGrams: '' };

function useDebounced(value, ms) {
  const [v, setV] = useState(value);
  useEffect(() => {
    const t = window.setTimeout(() => setV(value), ms);
    return () => window.clearTimeout(t);
  }, [value, ms]);
  return v;
}

function formatBytes(n) {
  if (n >= 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(1)} MB`;
  return `${Math.max(1, Math.round(n / 1024))} KB`;
}

/* ------------------------------------------------------------------ step indicator */

function StepIndicator({ step }) {
  return (
    <ol className="steps" aria-label="Screening steps">
      {STEPS.map((label, i) => {
        const state = i < step ? 'done' : i === step ? 'current' : 'todo';
        return (
          <li key={label} aria-current={state === 'current' ? 'step' : undefined} className={`step is-${state}`}>
            <span className="step-number">Step {i + 1}</span>
            {label}
            {state === 'done' && <span className="sr-only"> (done)</span>}
          </li>
        );
      })}
    </ol>
  );
}

function StepHeading({ children, focusOnMount }) {
  const ref = useRef(null);
  useEffect(() => {
    if (focusOnMount) ref.current?.focus();
  }, [focusOnMount]);
  return (
    <h2 ref={ref} tabIndex={-1} className="section-heading">
      {children}
    </h2>
  );
}

/* ------------------------------------------------------------------ step 1: baby */

function BabyStep({ selected, onSelect, onNext, focusHeading }) {
  const [query, setQuery] = useState('');
  const debounced = useDebounced(query, 250);
  const search = usePatientSearch(debounced);
  const createPatient = useCreatePatient();
  const [open, setOpen] = useState(false);
  const [form, setForm] = useState(EMPTY_BABY_FORM);
  const [errors, setErrors] = useState({});
  const searchId = useId();
  const groupName = useId();
  const results = search.data ?? [];

  const onCreate = (e) => {
    e.preventDefault();
    const errs = validateBaby(form);
    setErrors(errs);
    if (hasErrors(errs)) return;
    createPatient.mutate(
      { babyCode: form.babyCode.trim(), gaWeeks: parseOptionalNumber(form.gaWeeks), bwGrams: parseOptionalNumber(form.bwGrams) },
      {
        onSuccess: (p) => {
          onSelect(p);
          setOpen(false);
          setForm(EMPTY_BABY_FORM);
        },
      },
    );
  };

  return (
    <div className="stack-lg">
      <StepHeading focusOnMount={focusHeading}>Which baby?</StepHeading>

      <div>
        <label htmlFor={searchId} className="field-label">
          Search by baby code
        </label>
        <div className="search-field">
          <Search className="icon search-icon" />
          <input id={searchId} type="search" className="field-input" value={query} onChange={(e) => setQuery(e.target.value)} autoComplete="off" />
        </div>
      </div>

      <fieldset>
        <legend className="field-label">Babies</legend>
        {search.isPending ? (
          <div className="stack-sm" role="status" aria-live="polite">
            <span className="sr-only">Searching…</span>
            <Skeleton height="3.5rem" />
            <Skeleton height="3.5rem" />
          </div>
        ) : search.isError ? (
          <Callout status="danger" title="Could not search babies" role="alert">
            {search.error instanceof Error ? search.error.message : 'Please try again.'}
          </Callout>
        ) : results.length === 0 ? (
          <p className="muted">We did not find a baby with that code. Add a new baby below.</p>
        ) : (
          <ul className="stack-sm">
            {results.map((p) => {
              const checked = selected?.id === p.id;
              return (
                <li key={p.id}>
                  <label className={`radio-card${checked ? ' is-checked' : ''}`}>
                    <input type="radio" name={groupName} value={p.id} checked={checked} onChange={() => onSelect(p)} className="radio-input" />
                    <span className="grow">
                      <span className="block strong">{p.babyCode}</span>
                      <span className="block text-sm muted">
                        GA {formatWeeks(p.gaWeeks)} · BW {formatGrams(p.bwGrams)}
                      </span>
                    </span>
                  </label>
                </li>
              );
            })}
          </ul>
        )}
      </fieldset>

      <Disclosure
        title="Add a new baby"
        icon={<UserPlus className="icon primary-icon" />}
        open={open}
        onOpenChange={setOpen}
        className="add-baby"
        triggerClassName="add-baby-trigger"
      >
        <form noValidate onSubmit={onCreate} className="add-baby-form stack">
          <Field label="Baby code" hint="The code used on the NICU chart (no names)." error={errors.babyCode}>
            <input className="field-input" value={form.babyCode} onChange={(e) => setForm({ ...form, babyCode: e.target.value })} autoComplete="off" required />
          </Field>
          <div className="form-grid">
            <Field label="Gestational age at birth (weeks)" optional error={errors.gaWeeks}>
              <input className="field-input" inputMode="decimal" value={form.gaWeeks} onChange={(e) => setForm({ ...form, gaWeeks: e.target.value })} />
            </Field>
            <Field label="Birth weight (grams)" optional error={errors.bwGrams}>
              <input className="field-input" inputMode="numeric" value={form.bwGrams} onChange={(e) => setForm({ ...form, bwGrams: e.target.value })} />
            </Field>
          </div>
          {createPatient.isError && (
            <Callout status="danger" title="Could not add the baby" role="alert">
              {createPatient.error instanceof Error ? createPatient.error.message : 'Please try again.'}
            </Callout>
          )}
          <div>
            <Button type="submit" variant="secondary" loading={createPatient.isPending}>
              Save baby
            </Button>
          </div>
        </form>
      </Disclosure>

      <div aria-live="polite">
        {selected && (
          <p>
            Selected: <strong>{selected.babyCode}</strong>
          </p>
        )}
      </div>

      <div className="actions-end">
        <Button size="lg" disabled={!selected} onClick={onNext} icon={<ArrowRight className="icon" />}>
          Continue
        </Button>
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ step 2: visit */

function VisitStep({ baby, value, onChange, onBack, onNext }) {
  const [errors, setErrors] = useState({});
  const today = todayIso();

  const submit = (e) => {
    e.preventDefault();
    const errs = validateVisit(value, today, baby.gaWeeks);
    setErrors(errs);
    if (!hasErrors(errs)) onNext();
  };

  return (
    <form noValidate onSubmit={submit} className="stack-lg">
      <StepHeading focusOnMount>About this visit</StepHeading>
      <p className="muted">
        Baby <strong className="ink">{baby.babyCode}</strong>
      </p>
      <Field label="Post-menstrual age today (weeks)" optional hint="Gestational age at birth plus weeks since birth." error={errors.pmaWeeks}>
        <input className="field-input" inputMode="decimal" value={value.pmaWeeks} onChange={(e) => onChange({ ...value, pmaWeeks: e.target.value })} />
      </Field>
      <Field label="Camera" optional hint="The AI reads the photo alone; the camera is kept for the report and per-camera checks." error={errors.camera}>
        <select className="field-input" value={value.camera} onChange={(e) => onChange({ ...value, camera: e.target.value })}>
          <option value="">Not known</option>
          {CAMERAS.map((c) => (
            <option key={c.code} value={c.code}>
              {c.label}
            </option>
          ))}
        </select>
      </Field>
      <Field label="Visit date" error={errors.date}>
        <input type="date" className="field-input" max={today} value={value.date} onChange={(e) => onChange({ ...value, date: e.target.value })} required />
      </Field>
      <div className="actions-between">
        <Button variant="ghost" onClick={onBack} icon={<ArrowLeft className="icon" />}>
          Back
        </Button>
        <Button type="submit" size="lg" icon={<ArrowRight className="icon" />}>
          Continue
        </Button>
      </div>
    </form>
  );
}

/* ------------------------------------------------------------------ step 3: photos */

function eyeName(eye) {
  return eye === 'OD' ? 'right eye (OD)' : 'left eye (OS)';
}

/**
 * Photo picker: drag photos onto the tile (it lifts while photos are dragged over it) or use "Choose photos".
 * Accepts 1-4 JPEG/PNG files; anything else is skipped with a message.
 */
function PhotoDropzone({ disabled, onFiles }) {
  const inputRef = useRef(null);
  const dragDepth = useRef(0);
  const [dragActive, setDragActive] = useState(false);

  const stop = (e) => {
    e.preventDefault();
    e.stopPropagation();
  };
  const onDragEnter = (e) => {
    stop(e);
    if (disabled) return;
    dragDepth.current += 1;
    setDragActive(true);
  };
  const onDragLeave = (e) => {
    stop(e);
    dragDepth.current = Math.max(0, dragDepth.current - 1);
    if (dragDepth.current === 0) setDragActive(false);
  };
  const onDrop = (e) => {
    stop(e);
    dragDepth.current = 0;
    setDragActive(false);
    if (!disabled) onFiles(Array.from(e.dataTransfer?.files ?? []));
  };

  // A photo dropped just outside the tile must not make the browser open the file (and lose the wizard).
  useEffect(() => {
    const block = (e) => {
      if (e.dataTransfer?.types?.includes?.('Files')) e.preventDefault();
    };
    document.addEventListener('dragover', block);
    document.addEventListener('drop', block);
    return () => {
      document.removeEventListener('dragover', block);
      document.removeEventListener('drop', block);
    };
  }, []);

  return (
    <div className={`dropzone-lift${dragActive ? ' is-drag' : ''}`}>
      <div
        className={`dropzone${dragActive ? ' is-drag' : ''}`}
        data-testid="photo-dropzone"
        onDragEnter={onDragEnter}
        onDragOver={stop}
        onDragLeave={onDragLeave}
        onDrop={onDrop}
      >
        <input
          ref={inputRef}
          type="file"
          accept="image/jpeg,image/png,.jpg,.jpeg,.png"
          multiple
          hidden
          disabled={disabled}
          aria-label="Add photos (JPEG or PNG)"
          data-testid="photo-input"
          onChange={(e) => {
            onFiles(Array.from(e.target.files ?? []));
            e.target.value = '';
          }}
        />
        <ImagePlus className="icon-xl primary-icon" />
        <p className="strong">{dragActive ? 'Drop the photos here' : 'Drag photos here'}</p>
        <p className="text-sm muted">1 to {MAX_PHOTOS} JPEG or PNG photos. Large photos are resized on this device before upload.</p>
        <Button variant="secondary" onClick={() => inputRef.current?.click()} disabled={disabled}>
          Choose photos
        </Button>
      </div>
    </div>
  );
}

function PhotosStep({ photos, setPhotos, onBack, onAnalyse, analysing, progressStep, error }) {
  const [message, setMessage] = useState(null);

  const addFiles = (files) => {
    const notes = [];
    const wrongType = files.filter((f) => !ACCEPTED_TYPES.includes(f.type));
    const tooBig = files.filter((f) => ACCEPTED_TYPES.includes(f.type) && f.size > MAX_RAW_BYTES);
    const accepted = files.filter((f) => ACCEPTED_TYPES.includes(f.type) && f.size <= MAX_RAW_BYTES);
    if (wrongType.length) notes.push(`${wrongType.length} file(s) skipped: only JPEG or PNG photos can be used.`);
    if (tooBig.length) notes.push(`${tooBig.length} file(s) skipped: larger than ${MAX_RAW_BYTES / (1024 * 1024)} MB.`);
    const room = MAX_PHOTOS - photos.length;
    if (accepted.length > room) notes.push(`Up to ${MAX_PHOTOS} photos per screening; extra photos were not added.`);
    const added = accepted.slice(0, Math.max(0, room)).map((file, i) => {
      const n = photos.length + i;
      return { key: `${Date.now()}-${n}-${file.name}`, file, previewUrl: URL.createObjectURL(file), eye: n % 2 === 0 ? 'OD' : 'OS' };
    });
    if (added.length) setPhotos((prev) => [...prev, ...added]);
    setMessage(notes.length ? notes.join(' ') : null);
  };

  const remove = (key) => {
    setPhotos((prev) => {
      const p = prev.find((x) => x.key === key);
      if (p) URL.revokeObjectURL(p.previewUrl);
      return prev.filter((x) => x.key !== key);
    });
  };

  const setEye = (key, eye) => setPhotos((prev) => prev.map((p) => (p.key === key ? { ...p, eye } : p)));

  return (
    <div className="stack-lg">
      <StepHeading focusOnMount>Add photos</StepHeading>

      {analysing ? (
        <AnalysisProgress step={progressStep} title={`Analysing ${photos.length} photo${photos.length === 1 ? '' : 's'}`} />
      ) : (
        <>
          <PhotoDropzone disabled={photos.length >= MAX_PHOTOS} onFiles={addFiles} />
          <div aria-live="polite">
            {message && (
              <Callout status="warn" title="Some files were not added">
                {message}
              </Callout>
            )}
          </div>
        </>
      )}

      {photos.length > 0 && (
        <ul className="photo-grid" aria-label="Selected photos">
          {photos.map((p, i) => (
            <li key={p.key} className="card photo-card">
              <img src={p.previewUrl} alt={`Upload ${i + 1}, preview`} className="thumb" />
              <div className="photo-card-body stack-sm">
                <p className="text-sm medium truncate" title={p.file.name}>
                  {p.file.name}
                </p>
                <p className="text-sm muted">{formatBytes(p.file.size)}</p>
                <Segmented
                  label={`Eye for photo ${i + 1}`}
                  value={p.eye}
                  onChange={(eye) => setEye(p.key, eye)}
                  disabled={analysing}
                  className="segmented-eye"
                  options={['OD', 'OS'].map((eye) => ({
                    value: eye,
                    label: eye === 'OD' ? 'Right OD' : 'Left OS',
                    ariaLabel: `Photo ${i + 1}: ${eyeName(eye)}`,
                  }))}
                />
              </div>
              <button type="button" onClick={() => remove(p.key)} disabled={analysing} aria-label={`Remove photo ${i + 1}`} className="icon-button icon-button-danger">
                <Trash className="icon" />
              </button>
            </li>
          ))}
        </ul>
      )}

      {error && (
        <Callout status="danger" title="The photos could not be analysed" role="alert">
          {error}
        </Callout>
      )}

      <div className="actions-between">
        <Button variant="ghost" onClick={onBack} disabled={analysing} icon={<ArrowLeft className="icon" />}>
          Back
        </Button>
        <Button size="lg" onClick={onAnalyse} disabled={photos.length === 0} loading={analysing} icon={<ScanEye className="icon" />}>
          Analyse photos
        </Button>
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ wizard */

function needsRetake(s) {
  return s.images.some((im) => im.result?.decision.code === 'RETAKE');
}

/** Screen 3 — New screening wizard: baby → visit → photos, then analysis. */
export default function NewScreening() {
  const navigate = useNavigate();
  const [params] = useSearchParams();
  const preselectId = params.get('patient') ?? undefined;
  const preselected = usePatient(preselectId);
  const createScreening = useCreateScreening();

  const [step, setStep] = useState(0);
  const [visited, setVisited] = useState(false);
  const [baby, setBaby] = useState(null);
  const [visit, setVisit] = useState({ pmaWeeks: '', camera: '', date: todayIso() });
  const [photos, setPhotosState] = useState([]);
  const [analysing, setAnalysing] = useState(false);
  const [error, setError] = useState(null);
  const [confirmOpen, setConfirmOpen] = useState(false);
  const progressStep = useStagedProgress(analysing);
  const photosRef = useRef([]);

  useEffect(() => {
    if (preselected.data && !baby) setBaby(preselected.data);
  }, [preselected.data, baby]);

  const setPhotos = useCallback((fn) => {
    setPhotosState((prev) => {
      const next = fn(prev);
      photosRef.current = next;
      return next;
    });
  }, []);

  // Free preview URLs when leaving the wizard.
  useEffect(() => () => photosRef.current.forEach((p) => URL.revokeObjectURL(p.previewUrl)), []);

  const go = (s) => {
    setVisited(true);
    setStep(s);
  };

  const dirty = baby !== null || photos.length > 0;

  const analyse = async () => {
    if (!baby || photos.length === 0) return;
    setError(null);
    setAnalysing(true);
    try {
      const resized = await Promise.all(photos.map((p) => resizeOrOriginal(p.file)));
      const tooBig = resized.find((f) => f.size > MAX_UPLOAD_BYTES);
      if (tooBig) throw new Error(`${tooBig.name} is larger than 10 MB even after resizing.`);
      const wrongType = resized.find((f) => !ACCEPTED_TYPES.includes(f.type));
      if (wrongType) throw new Error(`${wrongType.name} is not a JPEG or PNG photo.`);
      const screening = await createScreening.mutateAsync({
        patientId: baby.id,
        pmaWeeks: parseOptionalNumber(visit.pmaWeeks),
        camera: visit.camera || undefined,
        date: visit.date,
        photos: resized.map((file, i) => ({ file, eye: photos[i]?.eye ?? 'OD' })),
      });
      const id = encodeURIComponent(screening.id);
      navigate(needsRetake(screening) ? `/screenings/${id}/quality` : `/screenings/${id}`, { state: { fresh: true } });
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Please try again.');
      setAnalysing(false);
    }
  };

  return (
    <div className="page-md stack-lg">
      <div className="heading-row">
        <PageHeading title="New screening">New screening</PageHeading>
        <Button variant="ghost" disabled={analysing} onClick={() => (dirty ? setConfirmOpen(true) : navigate('/'))}>
          Cancel
        </Button>
      </div>
      <ConfirmDialog
        open={confirmOpen}
        title="Discard this screening?"
        description="The visit details and photos you added have not been uploaded and will be lost."
        cancelLabel="Keep editing"
        confirmLabel="Discard"
        onClose={() => setConfirmOpen(false)}
        onConfirm={() => navigate('/')}
      />

      <StepIndicator step={step} />

      <section className="card card-pad" aria-label={`Step ${step + 1} of ${STEPS.length}: ${STEPS[step]}`}>
        {step === 0 && <BabyStep selected={baby} onSelect={setBaby} onNext={() => go(1)} focusHeading={visited} />}
        {step === 1 && baby && <VisitStep baby={baby} value={visit} onChange={setVisit} onBack={() => go(0)} onNext={() => go(2)} />}
        {step === 2 && baby && (
          <PhotosStep
            photos={photos}
            setPhotos={setPhotos}
            onBack={() => go(1)}
            onAnalyse={() => void analyse()}
            analysing={analysing}
            progressStep={progressStep}
            error={error}
          />
        )}
      </section>
    </div>
  );
}
