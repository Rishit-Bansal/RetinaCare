import { useCallback, useEffect, useRef, useState } from 'react';
import { Link, useLocation, useNavigate, useParams, useSearchParams } from 'react-router-dom';
import { isApiError } from '../api/client';
import { keys, useAddImage, useCreateScreening, useHealth, usePatient, useRetake, useScreening } from '../api/hooks';
import { useQueryStore } from '../api/store';
import { ButtonLink, Button } from '../components/Button';
import { ConfirmDialog } from '../components/ConfirmDialog';
import { DecisionBadge } from '../components/DecisionBadge';
import { FileText, X } from '../components/Icons';
import { useToast } from '../components/Toast';
import { Callout, ErrorState, PageHeader, PageSkeleton, Panel } from '../components/ui';
import { ImageQueue } from '../components/workspace/ImageQueue';
import { PendingPhotoView } from '../components/workspace/PendingPhotoView';
import { PhotoDropzone, useDocumentDropGuard } from '../components/workspace/PhotoDropzone';
import { SavedPhotoView } from '../components/workspace/SavedPhotoView';
import { VisitDetailsForm } from '../components/workspace/VisitDetails';
import { apiEye, MAX_PHOTOS, MAX_RAW_BYTES, plural, prepareFiles, revokePreview } from '../components/workspace/queue';
import { decisionMeta } from '../lib/decision';
import { cameraLabel, formatDate, formatGrams, formatWeeks, MISSING, todayIso } from '../lib/format';
import { useStagedProgress } from '../lib/progress';
import { isAcceptedType, MAX_UPLOAD_BYTES, resizeOrOriginal } from '../lib/resizeImage';
import { hasErrors, parseOptionalNumber, validateVisit } from '../lib/validation';
import '../styles/workspace.css';

const ACCEPT = 'image/jpeg,image/png,.jpg,.jpeg,.png';

function errorMessage(e) {
  return e instanceof Error && e.message ? e.message : 'Please try again.';
}

function timeNow() {
  const d = new Date();
  return `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`;
}

/** "2026-10-29" (a date typed in the form) shown in local time, so it never shifts a day. */
function formatTypedDate(iso) {
  return /^\d{4}-\d{2}-\d{2}$/.test(iso) ? formatDate(`${iso}T00:00:00`) : MISSING;
}

function decisionTitle(image) {
  const code = image?.result?.decision.code;
  return code ? decisionMeta(code)?.title ?? code : 'no result stored';
}

/**
 * Screen — Screening workspace. Keeps one baby's context while photos are added, run and reviewed one after another
 * (up to 12 per session) without leaving the page.
 *
 * Routes: /patients/:patientId/screen (new session; after the first saved photo the URL gains ?session=<id> without
 * remounting) and /screenings/:id (a saved session: its stored results are shown, never re-run).
 * The inner view is keyed by the route's baby or session so moving to another one starts with a clean queue.
 */
export default function Workspace() {
  const { id, patientId } = useParams();
  const viewKey = id ? `screening:${id}` : `patient:${patientId ?? ''}`;
  return <WorkspaceView key={viewKey} routeScreeningId={id ?? null} routePatientId={id ? null : patientId ?? null} />;
}

function WorkspaceView({ routeScreeningId, routePatientId }) {
  const navigate = useNavigate();
  const store = useQueryStore();
  const { notify } = useToast();
  const [searchParams, setSearchParams] = useSearchParams();
  const [createdId, setCreatedId] = useState(null);
  const sessionId = routeScreeningId ?? searchParams.get('session') ?? createdId;
  const sessionIdRef = useRef(sessionId);
  sessionIdRef.current = sessionId;

  const screeningQ = useScreening(sessionId);
  const patientQ = usePatient(routePatientId);
  const health = useHealth();
  const createScreening = useCreateScreening();
  const addImage = useAddImage();
  const retake = useRetake(sessionId);

  const screening = screeningQ.data ?? null;
  const patientId = routePatientId ?? screening?.patientId ?? null;
  const baby = (routePatientId ? patientQ.data : null) ?? screening?.patient ?? null;
  const babyRef = useRef(baby);
  babyRef.current = baby;

  /* Local queue (photos on this device, not saved). The ref is the source of truth for the async runner. */
  const [items, setItems] = useState([]);
  const itemsRef = useRef([]);
  const updateItems = useCallback((fn) => {
    const next = fn(itemsRef.current);
    itemsRef.current = next;
    setItems(next);
  }, []);
  const patchItem = useCallback(
    (key, values) => updateItems((prev) => prev.map((it) => (it.key === key ? { ...it, ...values } : it))),
    [updateItems],
  );

  /* Selection: { type: 'saved' | 'local', id } or null (then the first local photo, else the last saved photo). */
  const [selection, setSelection] = useState(null);
  const selectionRef = useRef(null);
  const [retakeError, setRetakeError] = useState(null);
  const select = useCallback((sel) => {
    selectionRef.current = sel;
    setSelection(sel);
    setRetakeError(null);
  }, []);

  const [visit, setVisit] = useState(() => ({ pmaWeeks: '', camera: '', date: todayIso() }));
  const visitRef = useRef(visit);
  visitRef.current = visit;
  const [visitErrors, setVisitErrors] = useState({});
  const [visitOpen, setVisitOpen] = useState(false);

  const lockRef = useRef(false);
  const [busy, setBusy] = useState(false);
  const [runningKey, setRunningKey] = useState(null);
  // A request can finish after the user has left this page: then nothing may update state or the URL.
  const mountedRef = useRef(true);
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);
  const [retakingId, setRetakingId] = useState(null);
  const [messages, setMessages] = useState([]);
  const [announcement, setAnnouncement] = useState('');
  const [analysedAt, setAnalysedAt] = useState({});
  const [confirmOpen, setConfirmOpen] = useState(false);
  const progressStep = useStagedProgress(busy, undefined, runningKey);
  const fileInputRef = useRef(null);

  useDocumentDropGuard();

  // Free every preview URL when leaving the workspace.
  useEffect(() => {
    const ref = itemsRef;
    return () => ref.current.forEach(revokePreview);
  }, []);

  // Closing or reloading the tab would lose photos that are not saved yet.
  const hasUnsaved = items.length > 0;
  // Leaving through any in-app link (sidebar, breadcrumbs, "Open record", "View report") asks first as well.
  const [leaveTo, setLeaveTo] = useState(null);
  const { pathname: herePath } = useLocation();
  useEffect(() => {
    if (!hasUnsaved) return undefined;
    const onClick = (e) => {
      if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
      const a = e.target instanceof Element ? e.target.closest('a[href]') : null;
      if (!a || a.target === '_blank' || a.hasAttribute('download')) return;
      const url = new URL(a.href, window.location.href);
      if (url.origin !== window.location.origin || url.pathname.startsWith('/api/')) return;
      if (url.pathname === herePath) return;
      e.preventDefault();
      e.stopPropagation();
      setLeaveTo(`${url.pathname}${url.search}${url.hash}`);
    };
    document.addEventListener('click', onClick, true);
    return () => document.removeEventListener('click', onClick, true);
  }, [hasUnsaved, herePath]);
  useEffect(() => {
    if (!hasUnsaved) return undefined;
    const warn = (e) => {
      e.preventDefault();
      e.returnValue = '';
    };
    window.addEventListener('beforeunload', warn);
    return () => window.removeEventListener('beforeunload', warn);
  }, [hasUnsaved]);

  const savedImages = screening?.images ?? [];
  const total = savedImages.length + items.length;
  const canAdd = total < MAX_PHOTOS;
  const pendingCount = items.filter((it) => it.status === 'pending').length;

  const freshScreening = (sid) => (sid ? store.get(keys.screening(sid)).data ?? null : null);

  /* ------------------------------------------------------------------ queue actions */

  const addFiles = (files) => {
    if (!files.length) return;
    const saved = freshScreening(sessionIdRef.current)?.images.length ?? 0;
    const { items: added, messages: notes } = prepareFiles(files, MAX_PHOTOS - saved - itemsRef.current.length);
    setMessages(notes);
    if (added.length) {
      updateItems((prev) => [...prev, ...added]);
      select({ type: 'local', id: added[0].key });
      setAnnouncement(`${plural(added.length, 'photo')} added, ready to run.`);
    }
  };

  const browse = () => fileInputRef.current?.click();

  const removeItem = (key) => {
    const item = itemsRef.current.find((it) => it.key === key);
    if (!item || item.status === 'processing') return;
    revokePreview(item);
    updateItems((prev) => prev.filter((it) => it.key !== key));
    if (selectionRef.current?.type === 'local' && selectionRef.current.id === key) select(null);
  };

  const replaceItem = (key, file) => {
    const old = itemsRef.current.find((it) => it.key === key);
    if (!old || old.status === 'processing') return;
    const { items: [fresh] = [], messages: notes } = prepareFiles([file], 1);
    setMessages(notes);
    if (!fresh) return;
    revokePreview(old);
    patchItem(key, { file: fresh.file, previewUrl: fresh.previewUrl, name: fresh.name, size: fresh.size, status: 'pending', error: null });
    setAnnouncement(`Photo replaced with ${fresh.name}.`);
  };

  /** Analyse one queued photo (the caller holds the lock). Returns 'ok' | 'failed' | 'stop' | 'skip'. */
  const runOne = async (key) => {
    const item = itemsRef.current.find((it) => it.key === key);
    if (!item || item.status === 'processing') return 'skip';
    const isFirst = !sessionIdRef.current;
    if (isFirst) {
      const errs = validateVisit(visitRef.current, todayIso(), babyRef.current?.gaWeeks);
      setVisitErrors(errs);
      if (hasErrors(errs)) {
        setVisitOpen(true);
        setAnnouncement('Check the visit details before running the first photo.');
        // Show the problem: move focus to the first field with an error (it may be far down on a phone).
        window.requestAnimationFrame(() => {
          const field = document.querySelector('.ws-visit [aria-invalid="true"]');
          field?.scrollIntoView({ block: 'center' });
          field?.focus();
        });
        return 'stop';
      }
    }
    setRunningKey(key);
    patchItem(key, { status: 'processing', error: null });
    try {
      const file = await resizeOrOriginal(item.file);
      if (file.size > MAX_UPLOAD_BYTES) {
        throw new Error(`${item.name} is larger than 10 MB even after resizing on this device. Use a smaller photo.`);
      }
      let saved;
      let savedId;
      if (isFirst) {
        const v = visitRef.current;
        saved = await createScreening.mutateAsync({
          patientId: routePatientId,
          pmaWeeks: parseOptionalNumber(v.pmaWeeks),
          camera: v.camera || undefined,
          // Today: let the server stamp the actual time; another day is a date-only visit date.
          date: v.date && v.date !== todayIso() ? v.date : undefined,
          photos: [{ file, eye: apiEye(item.eye) }],
        });
        savedId = saved.images[0]?.id ?? null;
        sessionIdRef.current = saved.id;
        // The session is saved either way; only a page that is still open records it in its URL.
        if (!mountedRef.current) return 'stop';
        setCreatedId(saved.id);
        setSearchParams({ session: saved.id }, { replace: true });
      } else {
        const sid = sessionIdRef.current;
        const before = new Set((freshScreening(sid)?.images ?? []).map((im) => im.id));
        const out = await addImage.mutateAsync({ screeningId: sid, file, eye: apiEye(item.eye) });
        if (!mountedRef.current) return 'stop';
        saved = out.screening;
        savedId = out.newImageId ?? saved.images.find((im) => !before.has(im.id))?.id ?? null;
      }
      revokePreview(item);
      updateItems((prev) => prev.filter((it) => it.key !== key));
      const index = saved.images.findIndex((im) => im.id === savedId);
      const sel = selectionRef.current;
      const wasSelected = !sel || (sel.type === 'local' && sel.id === key);
      if (index >= 0) {
        setAnalysedAt((prev) => ({ ...prev, [savedId]: timeNow() }));
        if (wasSelected) select({ type: 'saved', id: savedId });
        setAnnouncement(`Photo ${index + 1} analysed: ${decisionTitle(saved.images[index])}.`);
      } else {
        // The reply did not say which photo is new: show nothing rather than a result under the wrong photo.
        if (wasSelected) select(null);
        setAnnouncement(`${item.name} was saved.`);
      }
      return 'ok';
    } catch (e) {
      if (!mountedRef.current) return 'stop';
      patchItem(key, { status: 'failed', error: errorMessage(e) });
      setAnnouncement(`${item.name} could not be analysed.`);
      return isApiError(e) && e.code === 'SESSION_FULL' ? 'stop' : 'failed';
    }
  };

  /** Run photos strictly one at a time, in the given order. The ref lock blocks duplicate requests from fast clicks. */
  const run = async (keysToRun) => {
    if (lockRef.current || keysToRun.length === 0) return;
    lockRef.current = true;
    setBusy(true);
    try {
      for (const key of keysToRun) {
        if ((await runOne(key)) === 'stop') break;
      }
    } finally {
      lockRef.current = false;
      if (mountedRef.current) {
        setBusy(false);
        setRunningKey(null);
      }
    }
  };

  const runSingle = (key) => void run([key]);
  const runAll = () => void run(itemsRef.current.filter((it) => it.status === 'pending').map((it) => it.key));

  const retakePhoto = async (image, file) => {
    if (lockRef.current) return;
    setRetakeError(null);
    if (!isAcceptedType(file.type)) {
      setRetakeError(`${file.name}: only JPEG or PNG photos can be used.`);
      return;
    }
    if (file.size > MAX_RAW_BYTES) {
      setRetakeError(`${file.name}: the file is larger than ${MAX_RAW_BYTES / (1024 * 1024)} MB.`);
      return;
    }
    const sid = sessionIdRef.current;
    const slot = (freshScreening(sid)?.images ?? []).findIndex((im) => im.id === image.id);
    lockRef.current = true;
    setBusy(true);
    setRetakingId(image.id);
    try {
      const resized = await resizeOrOriginal(file);
      if (resized.size > MAX_UPLOAD_BYTES) throw new Error(`${file.name} is larger than 10 MB even after resizing on this device.`);
      const returned = await retake.mutateAsync({ imageId: image.id, file: resized });
      if (!mountedRef.current) return;
      const fresh = freshScreening(sid) ?? returned;
      const replacement = slot >= 0 ? fresh?.images[slot] : null;
      if (replacement) {
        setAnalysedAt((prev) => ({ ...prev, [replacement.id]: timeNow() }));
        select({ type: 'saved', id: replacement.id });
        setAnnouncement(`Photo ${slot + 1} retaken and analysed: ${decisionTitle(replacement)}.`);
      }
    } catch (e) {
      if (mountedRef.current) setRetakeError(errorMessage(e));
    } finally {
      lockRef.current = false;
      if (mountedRef.current) {
        setBusy(false);
        setRetakingId(null);
      }
    }
  };

  /* ------------------------------------------------------------------ finish */

  const doFinish = () => {
    setConfirmOpen(false);
    const n = freshScreening(sessionIdRef.current)?.images.length ?? 0;
    if (n > 0) notify(`Screening saved: ${plural(n, 'photo')}`, baby?.babyCode ? `For ${baby.babyCode}.` : undefined);
    navigate(patientId ? `/patients/${encodeURIComponent(patientId)}` : '/patients');
  };
  const finish = () => (itemsRef.current.length > 0 ? setConfirmOpen(true) : doFinish());

  /* ------------------------------------------------------------------ render */

  const babyCode = baby?.babyCode ?? null;
  const crumbs = [
    { label: 'Babies', to: '/patients' },
    ...(babyCode && patientId ? [{ label: babyCode, to: `/patients/${encodeURIComponent(patientId)}` }] : []),
    { label: 'Screening' },
  ];

  const loading =
    (sessionId && screeningQ.isPending) || (routePatientId && patientQ.isPending && !screening);
  if (loading) {
    return (
      <div className="stack-lg">
        <PageHeader title="Screening" breadcrumbs={crumbs} />
        <PageSkeleton label="Loading the screening" />
      </div>
    );
  }
  if (sessionId && screeningQ.isError && !screeningQ.data) {
    return (
      <div className="stack-lg">
        <PageHeader title="Screening" breadcrumbs={crumbs} />
        <ErrorState title="Could not load this screening" error={screeningQ.error} onRetry={() => void screeningQ.refetch()} />
      </div>
    );
  }
  if (routePatientId && patientQ.isError && !baby) {
    return (
      <div className="stack-lg">
        <PageHeader title="Screening" breadcrumbs={crumbs} />
        <ErrorState title="Could not load this baby" error={patientQ.error} onRetry={() => void patientQ.refetch()} />
      </div>
    );
  }
  if (routePatientId && screening && screening.patientId !== routePatientId) {
    return (
      <div className="stack-lg">
        <PageHeader title="Screening" breadcrumbs={crumbs} />
        <Callout status="danger" title="This screening belongs to another baby" role="alert">
          <p>
            The session in the address does not match this baby, so nothing is shown here.{' '}
            <Link className="link" to={`/screenings/${encodeURIComponent(screening.id)}`}>
              Open that screening
            </Link>{' '}
            or{' '}
            <Link className="link" to={`/patients/${encodeURIComponent(routePatientId)}/screen`}>
              start a new screening for this baby
            </Link>
            .
          </p>
        </Callout>
      </div>
    );
  }

  const savedCount = savedImages.length;
  const isSaved = Boolean(screening);
  const modelVersion = screening?.modelVersion ?? health.data?.modelVersion ?? null;
  const visitDate = isSaved ? formatDate(screening.date) : formatTypedDate(visit.date);

  // Resolve the selection; a stale one (removed photo, replaced image) falls back to a sensible default.
  const valid = (sel) =>
    sel && (sel.type === 'saved' ? savedImages.some((im) => im.id === sel.id) : items.some((it) => it.key === sel.id));
  const current = valid(selection)
    ? selection
    : items[0]
      ? { type: 'local', id: items[0].key }
      : savedCount
        ? { type: 'saved', id: savedImages[savedCount - 1].id }
        : null;
  const selectedItem = current?.type === 'local' ? items.find((it) => it.key === current.id) : null;
  const selectedIndex = current?.type === 'saved' ? savedImages.findIndex((im) => im.id === current.id) : -1;
  const selectedImage = selectedIndex >= 0 ? savedImages[selectedIndex] : null;

  const mainTitle = selectedImage ? 'Photo result' : selectedItem ? 'Photo to screen' : 'Add the first photo';

  return (
    <div className="ws stack-lg">
      <PageHeader
        title={`Screening · ${babyCode ?? 'Baby'}`}
        breadcrumbs={crumbs}
        subtitle={
          <>
            Visit date {visitDate}
            {modelVersion ? ` · Model: ${modelVersion}` : ''}
          </>
        }
        actions={
          <>
            {isSaved && savedCount > 0 && (
              <ButtonLink variant="secondary" to={`/screenings/${encodeURIComponent(screening.id)}/report`} icon={<FileText className="icon" />}>
                View report
              </ButtonLink>
            )}
            <Button variant="secondary" onClick={finish} disabled={busy}>
              Finish screening
            </Button>
          </>
        }
      />

      <ConfirmDialog
        open={confirmOpen}
        title="Finish without the unsaved photos?"
        description={`${plural(items.length, 'photo')} on this device ${items.length === 1 ? 'has' : 'have'} not been run and will not be saved. Saved photos and results are kept.`}
        cancelLabel="Keep screening"
        confirmLabel="Finish screening"
        onClose={() => setConfirmOpen(false)}
        onConfirm={doFinish}
      />

      <ConfirmDialog
        open={leaveTo !== null}
        title="Leave without the unsaved photos?"
        description={`${plural(items.length, 'photo')} on this device ${items.length === 1 ? 'has' : 'have'} not been run and will not be saved. Saved photos and results are kept.`}
        cancelLabel="Stay on this screening"
        confirmLabel="Leave"
        onClose={() => setLeaveTo(null)}
        onConfirm={() => {
          const to = leaveTo;
          setLeaveTo(null);
          if (to) navigate(to);
        }}
      />

      <p className="sr-only" role="status" aria-live="polite" data-testid="workspace-announcer">
        {announcement}
      </p>

      <div aria-live="polite" data-testid="file-messages">
        {messages.length > 0 && (
          <Callout status="warn" title={messages.length === 1 ? 'A file was not added' : `${messages.length} files were not added`}>
            <ul className="bullets">
              {messages.map((m, i) => (
                <li key={`${i}-${m}`}>{m}</li>
              ))}
            </ul>
            <Button variant="ghost" className="mt-2" onClick={() => setMessages([])} icon={<X className="icon" />}>
              Dismiss
            </Button>
          </Callout>
        )}
      </div>

      <input
        ref={fileInputRef}
        type="file"
        accept={ACCEPT}
        multiple
        hidden
        aria-label="Add photos (JPEG or PNG)"
        data-testid="photo-input"
        onChange={(e) => {
          addFiles(Array.from(e.target.files ?? []));
          e.target.value = '';
        }}
      />

      <div className="ws-layout">
        <Panel title={mainTitle} className="ws-main">
          {selectedItem ? (
            <PendingPhotoView
              item={selectedItem}
              busy={busy}
              progressStep={progressStep}
              pendingCount={pendingCount}
              onRun={runSingle}
              onRunAll={runAll}
              onRemove={removeItem}
              onReplace={replaceItem}
              onEyeChange={(key, eye) => patchItem(key, { eye })}
            />
          ) : selectedImage ? (
            <SavedPhotoView
              screening={screening}
              image={selectedImage}
              index={selectedIndex}
              analysedAt={analysedAt[selectedImage.id]}
              busy={busy}
              retaking={retakingId === selectedImage.id}
              progressStep={progressStep}
              retakeError={retakeError}
              onRetake={(image, file) => void retakePhoto(image, file)}
              onAdd={browse}
              canAdd={canAdd}
              onFinish={finish}
            />
          ) : (
            <PhotoDropzone onFiles={addFiles} onBrowse={browse} disabled={!canAdd} />
          )}
        </Panel>
        <div className="ws-side">
          <Panel title="Photos" className="ws-photos">
            <ImageQueue
              savedImages={savedImages}
              localItems={items}
              selection={current}
              onSelect={select}
              onAdd={browse}
              onFiles={addFiles}
              canAdd={canAdd}
              busy={busy}
            />
          </Panel>

          <Panel title="Baby">
            {baby ? (
              <div className="stack-sm">
                <dl className="kv ws-kv">
                  <div className="kv-item">
                    <dt>Baby code</dt>
                    <dd>{baby.babyCode}</dd>
                  </div>
                  <div className="kv-item">
                    <dt>GA at birth</dt>
                    <dd>{formatWeeks(baby.gaWeeks)}</dd>
                  </div>
                  <div className="kv-item">
                    <dt>Birth weight</dt>
                    <dd>{formatGrams(baby.bwGrams)}</dd>
                  </div>
                </dl>
                {patientId && (
                  <ButtonLink variant="ghost" className="ws-record-link" to={`/patients/${encodeURIComponent(patientId)}`}>
                    Open record
                  </ButtonLink>
                )}
              </div>
            ) : (
              <p className="muted">Baby details are not available.</p>
            )}
          </Panel>

          {isSaved ? (
            <Panel title="Session summary">
              <div className="stack">
                <div className="stack-sm" data-testid="session-summary">
                  <p className="text-sm muted">Overall</p>
                  {screening.summaryDecision ? (
                    <p className="ws-summary-line">
                      <DecisionBadge code={screening.summaryDecision} />
                      <span className="text-sm muted">
                        {savedCount === 1 ? 'from 1 photo' : `most urgent of ${savedCount} photos`}
                      </span>
                    </p>
                  ) : (
                    <p className="text-sm muted">No result stored yet.</p>
                  )}
                </div>
                <dl className="kv ws-kv">
                  <div className="kv-item">
                    <dt>Visit date</dt>
                    <dd>{formatDate(screening.date)}</dd>
                  </div>
                  <div className="kv-item">
                    <dt>PMA</dt>
                    <dd>{formatWeeks(screening.pmaWeeks)}</dd>
                  </div>
                  <div className="kv-item">
                    <dt>Camera</dt>
                    <dd>{cameraLabel(screening.camera)}</dd>
                  </div>
                  <div className="kv-item ws-kv-wide">
                    <dt>Model</dt>
                    <dd className="ws-break">{modelVersion ?? MISSING}</dd>
                  </div>
                </dl>
              </div>
            </Panel>
          ) : (
            <Panel title="Visit" className="ws-visit">
              <div className="stack-sm">
                <VisitDetailsForm
                  value={visit}
                  onChange={setVisit}
                  errors={visitErrors}
                  open={visitOpen}
                  onOpenChange={setVisitOpen}
                  disabled={busy}
                />
                <p className="text-sm muted ws-break">Model: {modelVersion ?? MISSING}</p>
              </div>
            </Panel>
          )}

        </div>

      </div>
    </div>
  );
}
