import { useCallback, useEffect, useId, useMemo, useRef, useState, type FormEvent } from 'react';
import { useNavigate, useSearchParams } from 'react-router-dom';
import { useDropzone, type FileRejection } from 'react-dropzone';
import * as Collapsible from '@radix-ui/react-collapsible';
import * as Dialog from '@radix-ui/react-dialog';
import * as ToggleGroup from '@radix-ui/react-toggle-group';
import { m } from 'framer-motion';
import { ArrowLeft, ArrowRight, ChevronDown, ImagePlus, ScanEye, Search, Trash2, UserPlus } from 'lucide-react';
import { useCreatePatient, useCreateScreening, usePatient, usePatientSearch } from '../api/queries';
import { CAMERAS, type CameraCode, type PatientRef, type Screening } from '../api/types';
import { Button } from '../components/Button';
import { Field } from '../components/Field';
import { AnalysisProgress } from '../components/AnalysisProgress';
import { Callout, PageHeading, Skeleton } from '../components/ui';
import { formatGrams, formatWeeks, todayIso } from '../lib/format';
import { useStagedProgress } from '../lib/progress';
import { ACCEPTED_TYPES, MAX_UPLOAD_BYTES, resizeOrOriginal } from '../lib/resizeImage';
import {
  hasErrors,
  parseOptionalNumber,
  validateBaby,
  validateVisit,
  type BabyFormValues,
  type Errors,
  type VisitFormValues,
} from '../lib/validation';
import { useMotionSafe } from '../lib/motion';

const STEPS = ['Baby', 'Visit', 'Photos'] as const;
const MAX_PHOTOS = 4;
/** Raw files may be larger than the API limit: they are resized in the browser before upload. */
const MAX_RAW_BYTES = 40 * 1024 * 1024;

type PhotoEye = 'OD' | 'OS';

interface Photo {
  key: string;
  file: File;
  previewUrl: string;
  eye: PhotoEye;
}

function useDebounced<T>(value: T, ms: number): T {
  const [v, setV] = useState(value);
  useEffect(() => {
    const t = window.setTimeout(() => setV(value), ms);
    return () => window.clearTimeout(t);
  }, [value, ms]);
  return v;
}

function formatBytes(n: number): string {
  if (n >= 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(1)} MB`;
  return `${Math.max(1, Math.round(n / 1024))} KB`;
}

/* ------------------------------------------------------------------ step indicator */

function StepIndicator({ step }: { step: number }) {
  return (
    <ol className="grid grid-cols-3 gap-2" aria-label="Screening steps">
      {STEPS.map((label, i) => {
        const state = i < step ? 'done' : i === step ? 'current' : 'todo';
        return (
          <li
            key={label}
            aria-current={state === 'current' ? 'step' : undefined}
            className={`rounded-xl border-2 px-3 py-2 text-sm font-semibold ${
              state === 'current'
                ? 'border-primary bg-primary-soft text-ink'
                : state === 'done'
                  ? 'border-line bg-surface text-ink'
                  : 'border-line bg-surface text-muted'
            }`}
          >
            <span className="block text-xs font-medium text-muted">Step {i + 1}</span>
            {label}
            {state === 'done' && <span className="sr-only"> (done)</span>}
          </li>
        );
      })}
    </ol>
  );
}

function StepHeading({ children, focusOnMount }: { children: string; focusOnMount: boolean }) {
  const ref = useRef<HTMLHeadingElement>(null);
  useEffect(() => {
    if (focusOnMount) ref.current?.focus();
  }, [focusOnMount]);
  return (
    <h2 ref={ref} tabIndex={-1} className="text-xl font-semibold text-ink">
      {children}
    </h2>
  );
}

/* ------------------------------------------------------------------ step 1: baby */

function BabyStep({
  selected,
  onSelect,
  onNext,
  focusHeading,
}: {
  selected: PatientRef | null;
  onSelect: (p: PatientRef) => void;
  onNext: () => void;
  focusHeading: boolean;
}) {
  const [query, setQuery] = useState('');
  const debounced = useDebounced(query, 250);
  const search = usePatientSearch(debounced);
  const createPatient = useCreatePatient();
  const [open, setOpen] = useState(false);
  const [form, setForm] = useState<BabyFormValues>({ babyCode: '', gaWeeks: '', bwGrams: '' });
  const [errors, setErrors] = useState<Errors<keyof BabyFormValues>>({});
  const searchId = useId();
  const groupName = useId();

  const results = search.data ?? [];

  const onCreate = (e: FormEvent) => {
    e.preventDefault();
    const errs = validateBaby(form);
    setErrors(errs);
    if (hasErrors(errs)) return;
    createPatient.mutate(
      {
        babyCode: form.babyCode.trim(),
        gaWeeks: parseOptionalNumber(form.gaWeeks),
        bwGrams: parseOptionalNumber(form.bwGrams),
      },
      {
        onSuccess: (p) => {
          onSelect(p);
          setOpen(false);
          setForm({ babyCode: '', gaWeeks: '', bwGrams: '' });
        },
      },
    );
  };

  return (
    <div className="space-y-6">
      <StepHeading focusOnMount={focusHeading}>Which baby?</StepHeading>

      <div>
        <label htmlFor={searchId} className="field-label">
          Search by baby code
        </label>
        <div className="relative">
          <Search aria-hidden="true" className="pointer-events-none absolute left-3 top-1/2 h-5 w-5 -translate-y-1/2 text-muted" />
          <input
            id={searchId}
            type="search"
            className="field-input pl-10"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            autoComplete="off"
          />
        </div>
      </div>

      <fieldset>
        <legend className="field-label">Babies</legend>
        {search.isPending ? (
          <div className="space-y-2" role="status" aria-live="polite">
            <span className="sr-only">Searching…</span>
            <Skeleton className="h-14 w-full" />
            <Skeleton className="h-14 w-full" />
          </div>
        ) : search.isError ? (
          <Callout status="danger" title="Could not search babies" role="alert">
            {search.error instanceof Error ? search.error.message : 'Please try again.'}
          </Callout>
        ) : results.length === 0 ? (
          <p className="text-muted">We did not find a baby with that code. Add a new baby below.</p>
        ) : (
          <ul className="space-y-2">
            {results.map((p) => {
              const checked = selected?.id === p.id;
              return (
                <li key={p.id}>
                  <label
                    className={`flex min-h-[3.5rem] cursor-pointer items-center gap-3 rounded-xl border-2 bg-surface px-4 py-2 focus-within:outline focus-within:outline-[3px] focus-within:outline-offset-2 focus-within:outline-[var(--focus)] ${
                      checked ? 'border-primary bg-primary-soft' : 'border-line hover:border-line-strong'
                    }`}
                  >
                    <input
                      type="radio"
                      name={groupName}
                      value={p.id}
                      checked={checked}
                      onChange={() => onSelect(p)}
                      className="h-5 w-5 accent-[var(--primary)]"
                    />
                    <span className="flex-1">
                      <span className="block font-semibold text-ink">{p.babyCode}</span>
                      <span className="block text-sm text-muted">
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

      <Collapsible.Root open={open} onOpenChange={setOpen} className="rounded-card border border-line bg-surface">
        <Collapsible.Trigger className="flex min-h-[3.5rem] w-full items-center justify-between gap-2 rounded-card px-4 text-left font-semibold text-ink">
          <span className="inline-flex items-center gap-2">
            <UserPlus aria-hidden="true" className="h-5 w-5 text-primary" />
            Add a new baby
          </span>
          <ChevronDown aria-hidden="true" className={`h-5 w-5 text-muted transition-transform ${open ? 'rotate-180' : ''}`} />
        </Collapsible.Trigger>
        <Collapsible.Content>
          <form noValidate onSubmit={onCreate} className="space-y-4 border-t border-line p-4">
            <Field label="Baby code" hint="The code used on the NICU chart (no names)." error={errors.babyCode}>
              <input
                className="field-input"
                value={form.babyCode}
                onChange={(e) => setForm({ ...form, babyCode: e.target.value })}
                autoComplete="off"
                required
              />
            </Field>
            <div className="grid gap-4 sm:grid-cols-2">
              <Field label="Gestational age at birth (weeks)" optional error={errors.gaWeeks}>
                <input
                  className="field-input"
                  inputMode="decimal"
                  value={form.gaWeeks}
                  onChange={(e) => setForm({ ...form, gaWeeks: e.target.value })}
                />
              </Field>
              <Field label="Birth weight (grams)" optional error={errors.bwGrams}>
                <input
                  className="field-input"
                  inputMode="numeric"
                  value={form.bwGrams}
                  onChange={(e) => setForm({ ...form, bwGrams: e.target.value })}
                />
              </Field>
            </div>
            {createPatient.isError && (
              <Callout status="danger" title="Could not add the baby" role="alert">
                {createPatient.error instanceof Error ? createPatient.error.message : 'Please try again.'}
              </Callout>
            )}
            <Button type="submit" variant="secondary" loading={createPatient.isPending}>
              Save baby
            </Button>
          </form>
        </Collapsible.Content>
      </Collapsible.Root>

      <div aria-live="polite">
        {selected && (
          <p className="text-base text-ink">
            Selected: <strong>{selected.babyCode}</strong>
          </p>
        )}
      </div>

      <div className="flex justify-end">
        <Button size="lg" disabled={!selected} onClick={onNext} icon={<ArrowRight aria-hidden="true" className="h-5 w-5" />}>
          Continue
        </Button>
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ step 2: visit */

function VisitStep({
  baby,
  value,
  onChange,
  onBack,
  onNext,
}: {
  baby: PatientRef;
  value: VisitFormValues;
  onChange: (v: VisitFormValues) => void;
  onBack: () => void;
  onNext: () => void;
}) {
  const [errors, setErrors] = useState<Errors<keyof VisitFormValues>>({});
  const today = todayIso();

  const submit = (e: FormEvent) => {
    e.preventDefault();
    const errs = validateVisit(value, today, baby.gaWeeks);
    setErrors(errs);
    if (!hasErrors(errs)) onNext();
  };

  return (
    <form noValidate onSubmit={submit} className="space-y-6">
      <StepHeading focusOnMount>About this visit</StepHeading>
      <p className="text-muted">
        Baby <strong className="text-ink">{baby.babyCode}</strong>
      </p>
      <Field label="Post-menstrual age today (weeks)" optional hint="Gestational age at birth plus weeks since birth." error={errors.pmaWeeks}>
        <input
          className="field-input"
          inputMode="decimal"
          value={value.pmaWeeks}
          onChange={(e) => onChange({ ...value, pmaWeeks: e.target.value })}
        />
      </Field>
      <Field label="Camera" error={errors.camera}>
        <select
          className="field-input"
          value={value.camera}
          onChange={(e) => onChange({ ...value, camera: e.target.value as CameraCode | '' })}
          required
        >
          <option value="">Choose camera…</option>
          {CAMERAS.map((c) => (
            <option key={c.code} value={c.code}>
              {c.label}
            </option>
          ))}
        </select>
      </Field>
      <Field label="Visit date" error={errors.date}>
        <input
          type="date"
          className="field-input"
          max={today}
          value={value.date}
          onChange={(e) => onChange({ ...value, date: e.target.value })}
          required
        />
      </Field>
      <div className="flex items-center justify-between gap-4">
        <Button variant="ghost" onClick={onBack} icon={<ArrowLeft aria-hidden="true" className="h-5 w-5" />}>
          Back
        </Button>
        <Button type="submit" size="lg" icon={<ArrowRight aria-hidden="true" className="h-5 w-5" />}>
          Continue
        </Button>
      </div>
    </form>
  );
}

/* ------------------------------------------------------------------ step 3: photos */

function eyeName(eye: PhotoEye): string {
  return eye === 'OD' ? 'right eye (OD)' : 'left eye (OS)';
}

function PhotosStep({
  photos,
  setPhotos,
  onBack,
  onAnalyse,
  analysing,
  progressStep,
  error,
}: {
  photos: Photo[];
  setPhotos: (fn: (prev: Photo[]) => Photo[]) => void;
  onBack: () => void;
  onAnalyse: () => void;
  analysing: boolean;
  progressStep: number;
  error: string | null;
}) {
  const [message, setMessage] = useState<string | null>(null);
  const { t } = useMotionSafe();

  const onDrop = useCallback(
    (accepted: File[], rejected: FileRejection[]) => {
      const notes: string[] = [];
      if (rejected.length) notes.push(`${rejected.length} file(s) skipped: only JPEG or PNG photos can be used.`);
      setPhotos((prev) => {
        const room = MAX_PHOTOS - prev.length;
        if (accepted.length > room) notes.push(`Up to ${MAX_PHOTOS} photos per screening; extra photos were not added.`);
        const added = accepted.slice(0, Math.max(0, room)).map((file, i): Photo => {
          const n = prev.length + i;
          return {
            key: `${Date.now()}-${n}-${file.name}`,
            file,
            previewUrl: URL.createObjectURL(file),
            eye: n % 2 === 0 ? 'OD' : 'OS',
          };
        });
        return [...prev, ...added];
      });
      setMessage(notes.length ? notes.join(' ') : null);
    },
    [setPhotos],
  );

  const { getRootProps, getInputProps, isDragActive, open } = useDropzone({
    onDrop,
    accept: { 'image/jpeg': ['.jpg', '.jpeg'], 'image/png': ['.png'] },
    maxSize: MAX_RAW_BYTES,
    multiple: true,
    noClick: true,
    noKeyboard: true,
    disabled: analysing || photos.length >= MAX_PHOTOS,
  });

  const remove = (key: string) => {
    setPhotos((prev) => {
      const p = prev.find((x) => x.key === key);
      if (p) URL.revokeObjectURL(p.previewUrl);
      return prev.filter((x) => x.key !== key);
    });
  };

  const setEye = (key: string, eye: PhotoEye) => setPhotos((prev) => prev.map((p) => (p.key === key ? { ...p, eye } : p)));

  return (
    <div className="space-y-6">
      <StepHeading focusOnMount>Add photos</StepHeading>

      {analysing ? (
        <AnalysisProgress step={progressStep} title={`Analysing ${photos.length} photo${photos.length === 1 ? '' : 's'}`} />
      ) : (
        <>
          <m.div
            animate={isDragActive ? { y: -6, scale: 1.01 } : { y: 0, scale: 1 }}
            transition={t({ type: 'spring', duration: 0.25, bounce: 0.3 })}
            className={`rounded-card ${isDragActive ? 'shadow-lift' : 'shadow-card'}`}
          >
            <div
              {...getRootProps({
                className: `flex flex-col items-center gap-3 rounded-card border-2 border-dashed px-4 py-8 text-center ${
                  isDragActive ? 'border-primary bg-primary-soft' : 'border-line-strong bg-surface'
                }`,
              })}
              data-testid="photo-dropzone"
            >
              <input {...getInputProps({ 'aria-label': 'Add photos (JPEG or PNG)' })} data-testid="photo-input" />
              <ImagePlus aria-hidden="true" className="h-10 w-10 text-primary" />
              <p className="font-semibold text-ink">{isDragActive ? 'Drop the photos here' : 'Drag photos here'}</p>
              <p className="text-sm text-muted">
                1 to {MAX_PHOTOS} JPEG or PNG photos. Large photos are resized on this device before upload.
              </p>
              <Button variant="secondary" onClick={open} disabled={photos.length >= MAX_PHOTOS}>
                Choose photos
              </Button>
            </div>
          </m.div>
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
        <ul className="grid gap-4 sm:grid-cols-2" aria-label="Selected photos">
          {photos.map((p, i) => (
            <li key={p.key} className="card flex gap-4 p-4">
              <img
                src={p.previewUrl}
                alt={`Upload ${i + 1}, preview`}
                className="h-24 w-24 shrink-0 rounded-xl bg-black object-cover"
              />
              <div className="min-w-0 flex-1 space-y-2">
                <p className="truncate text-sm font-medium text-ink" title={p.file.name}>
                  {p.file.name}
                </p>
                <p className="text-sm text-muted">{formatBytes(p.file.size)}</p>
                <ToggleGroup.Root
                  type="single"
                  value={p.eye}
                  onValueChange={(v) => v && setEye(p.key, v as PhotoEye)}
                  aria-label={`Eye for photo ${i + 1}`}
                  className="inline-flex rounded-xl border border-line-strong p-0.5"
                  disabled={analysing}
                >
                  {(['OD', 'OS'] as const).map((eye) => (
                    <ToggleGroup.Item
                      key={eye}
                      value={eye}
                      aria-label={`Photo ${i + 1}: ${eyeName(eye)}`}
                      className="min-h-[2.75rem] min-w-[4.5rem] rounded-lg px-3 text-sm font-semibold text-muted data-[state=on]:bg-primary data-[state=on]:text-on-primary"
                    >
                      {eye === 'OD' ? 'Right OD' : 'Left OS'}
                    </ToggleGroup.Item>
                  ))}
                </ToggleGroup.Root>
              </div>
              <button
                type="button"
                onClick={() => remove(p.key)}
                disabled={analysing}
                aria-label={`Remove photo ${i + 1}`}
                className="-m-2 inline-flex h-11 w-11 shrink-0 items-center justify-center rounded-lg text-muted hover:bg-danger-soft hover:text-danger disabled:opacity-50"
              >
                <Trash2 aria-hidden="true" className="h-5 w-5" />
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

      <div className="flex items-center justify-between gap-4">
        <Button variant="ghost" onClick={onBack} disabled={analysing} icon={<ArrowLeft aria-hidden="true" className="h-5 w-5" />}>
          Back
        </Button>
        <Button
          size="lg"
          onClick={onAnalyse}
          disabled={photos.length === 0}
          loading={analysing}
          icon={<ScanEye aria-hidden="true" className="h-5 w-5" />}
        >
          Analyse photos
        </Button>
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ wizard */

function needsRetake(s: Screening): boolean {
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
  const [baby, setBaby] = useState<PatientRef | null>(null);
  const [visit, setVisit] = useState<VisitFormValues>({ pmaWeeks: '', camera: '', date: todayIso() });
  const [photos, setPhotosState] = useState<Photo[]>([]);
  const [analysing, setAnalysing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [confirmOpen, setConfirmOpen] = useState(false);
  const progressStep = useStagedProgress(analysing);
  const photosRef = useRef<Photo[]>([]);

  useEffect(() => {
    if (preselected.data && !baby) setBaby(preselected.data);
  }, [preselected.data, baby]);

  const setPhotos = useCallback((fn: (prev: Photo[]) => Photo[]) => {
    setPhotosState((prev) => {
      const next = fn(prev);
      photosRef.current = next;
      return next;
    });
  }, []);

  // Free preview URLs when leaving the wizard.
  useEffect(() => () => photosRef.current.forEach((p) => URL.revokeObjectURL(p.previewUrl)), []);

  const go = (s: number) => {
    setVisited(true);
    setStep(s);
  };

  const dirty = useMemo(() => baby !== null || photos.length > 0, [baby, photos.length]);

  const analyse = async () => {
    if (!baby || photos.length === 0) return;
    setError(null);
    setAnalysing(true);
    try {
      const resized = await Promise.all(photos.map((p) => resizeOrOriginal(p.file)));
      const tooBig = resized.find((f) => f.size > MAX_UPLOAD_BYTES);
      if (tooBig) throw new Error(`${tooBig.name} is larger than 10 MB even after resizing.`);
      const wrongType = resized.find((f) => !(ACCEPTED_TYPES as readonly string[]).includes(f.type));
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
    <div className="mx-auto max-w-3xl space-y-6">
      <div className="flex items-start justify-between gap-4">
        <PageHeading title="New screening">New screening</PageHeading>
        <Dialog.Root open={confirmOpen} onOpenChange={setConfirmOpen}>
          <Button
            variant="ghost"
            disabled={analysing}
            onClick={() => (dirty ? setConfirmOpen(true) : navigate('/'))}
          >
            Cancel
          </Button>
          <Dialog.Portal>
            <Dialog.Overlay className="fixed inset-0 z-50 bg-black/50" />
            <Dialog.Content className="card fixed left-1/2 top-1/2 z-50 w-[min(28rem,calc(100vw-2rem))] -translate-x-1/2 -translate-y-1/2 p-6">
              <Dialog.Title className="text-xl font-semibold text-ink">Discard this screening?</Dialog.Title>
              <Dialog.Description className="mt-2 text-muted">
                The visit details and photos you added have not been uploaded and will be lost.
              </Dialog.Description>
              <div className="mt-6 flex flex-col-reverse gap-2 sm:flex-row sm:justify-end">
                <Dialog.Close asChild>
                  <Button variant="secondary">Keep editing</Button>
                </Dialog.Close>
                <Button variant="danger" onClick={() => navigate('/')}>
                  Discard
                </Button>
              </div>
            </Dialog.Content>
          </Dialog.Portal>
        </Dialog.Root>
      </div>

      <StepIndicator step={step} />

      <section className="card p-4 sm:p-6" aria-label={`Step ${step + 1} of ${STEPS.length}: ${STEPS[step]}`}>
        {step === 0 && (
          <BabyStep selected={baby} onSelect={setBaby} onNext={() => go(1)} focusHeading={visited} />
        )}
        {step === 1 && baby && (
          <VisitStep baby={baby} value={visit} onChange={setVisit} onBack={() => go(0)} onNext={() => go(2)} />
        )}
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
