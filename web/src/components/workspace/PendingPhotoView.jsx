import { useRef } from 'react';
import { AnalysisProgress } from '../AnalysisProgress';
import { Button } from '../Button';
import { Play, RefreshCw, ScanEye, Trash, Upload } from '../Icons';
import { Segmented } from '../Segmented';
import { Callout } from '../ui';
import { EYE_OPTIONS, formatBytes } from './queue';

/**
 * Main panel for a photo chosen on this device that is not saved yet: large preview, eye selector, Replace / Remove
 * and the primary "Run screening" action. While the photo is analysed the stepped progress replaces the actions;
 * a failed photo shows the API's message with Retry.
 */
export function PendingPhotoView({
  item,
  busy,
  progressStep,
  pendingCount,
  onRun,
  onRunAll,
  onRemove,
  onReplace,
  onEyeChange,
}) {
  const replaceRef = useRef(null);
  const processing = item.status === 'processing';
  const failed = item.status === 'failed';

  return (
    <div className="stack" data-testid="pending-photo">
      <div className="ws-photo-head">
        <div className="ws-photo-title">
          <p className="strong truncate" title={item.name} data-testid="selected-photo-name">
            {item.name}
          </p>
          <p className="text-sm muted">
            {formatBytes(item.size)} · {failed ? 'Not saved: the analysis failed' : processing ? 'Analysing…' : 'Ready to run · not saved yet'}
          </p>
        </div>
      </div>

      <figure className="ws-preview">
        <img src={item.previewUrl} alt={`Preview of ${item.name}`} className="ws-preview-img" />
      </figure>

      {processing ? (
        <AnalysisProgress step={progressStep} title={`Analysing ${item.name}`} />
      ) : (
        <>
          <div className="ws-eye">
            <p className="field-label" aria-hidden="true">
              Eye
            </p>
            <Segmented
              label={`Eye for ${item.name}`}
              value={item.eye}
              onChange={(eye) => onEyeChange(item.key, eye)}
              options={EYE_OPTIONS}
              className="ws-eye-options"
            />
            <p className="field-hint">Optional. Stored with the photo for the record; it does not change the AI result.</p>
          </div>

          {failed && (
            <Callout status="danger" title="This photo could not be analysed" role="alert">
              <p data-testid="photo-error">{item.error ?? 'Please try again.'}</p>
            </Callout>
          )}

          <div className="ws-actions">
            {failed ? (
              <Button onClick={() => onRun(item.key)} disabled={busy} icon={<RefreshCw className="icon" />}>
                Retry
              </Button>
            ) : (
              <Button
                size="lg"
                onClick={() => onRun(item.key)}
                disabled={busy}
                icon={<ScanEye className="icon" />}
                data-testid="run-screening"
              >
                Run screening
              </Button>
            )}
            {!failed && pendingCount > 1 && (
              <Button variant="secondary" size="lg" onClick={onRunAll} disabled={busy} icon={<Play className="icon" />}>
                Run all ({pendingCount})
              </Button>
            )}
            <input
              ref={replaceRef}
              type="file"
              accept="image/jpeg,image/png,.jpg,.jpeg,.png"
              hidden
              aria-label={`Replace ${item.name}`}
              data-testid="replace-input"
              onChange={(e) => {
                const file = e.target.files?.[0];
                e.target.value = '';
                if (file) onReplace(item.key, file);
              }}
            />
            <Button variant="ghost" onClick={() => replaceRef.current?.click()} icon={<Upload className="icon" />}>
              Replace image
            </Button>
            <Button variant="ghost" onClick={() => onRemove(item.key)} icon={<Trash className="icon" />}>
              Remove
            </Button>
          </div>
          {busy && <p className="text-sm muted">Another photo is being analysed. Photos run one at a time.</p>}
        </>
      )}
    </div>
  );
}
