import { useRef } from 'react';
import { AnalysisProgress } from '../AnalysisProgress';
import { Button, ButtonLink } from '../Button';
import { Camera, CheckCircle, ImagePlus, User } from '../Icons';
import { ImageResultView } from '../ResultDetails';
import { Callout, DemoResultNotice, Disclaimer } from '../ui';
import { eyeLabel } from '../../lib/format';

/**
 * Main panel for a saved photo: the full per-photo result exactly as stored on the server (never re-run here),
 * a "Retake photo" action when the photo was unreadable, and the next steps of the session.
 */
export function SavedPhotoView({
  screening,
  image,
  index,
  analysedAt,
  busy,
  retaking,
  progressStep,
  retakeError,
  onRetake,
  onAdd,
  canAdd,
  onFinish,
}) {
  const retakeRef = useRef(null);
  const name = image.name ?? `Photo ${index + 1}`;
  const needsRetake = image.result?.decision.code === 'RETAKE';

  return (
    <div className="stack" data-testid="saved-photo">
      <div className="ws-photo-head">
        <div className="ws-photo-title">
          <p className="strong truncate" title={name} data-testid="selected-photo-name">
            {name}
          </p>
          <p className="text-sm muted">
            Photo {index + 1} of {screening.images.length} · {eyeLabel(image.eye)}
            {analysedAt ? ` · analysed at ${analysedAt}` : ''}
          </p>
        </div>
        <span className="ws-status tone-ok">
          <CheckCircle className="icon-sm tone-icon" />
          Saved
        </span>
      </div>

      {screening.demoMode && <DemoResultNotice />}

      {retaking ? (
        <AnalysisProgress step={progressStep} title={`Checking the new photo for photo ${index + 1}`} />
      ) : (
        <ImageResultView key={image.id} image={image} index={index} badgeDelay={0.2} />
      )}

      {needsRetake && !retaking && (
        <div className="ws-retake">
          <p className="text-sm">
            This photo is not clear enough to read. Take it again; the new photo replaces this one in the session.
          </p>
          <input
            ref={retakeRef}
            type="file"
            accept="image/jpeg,image/png,.jpg,.jpeg,.png"
            capture="environment"
            hidden
            aria-label={`Retake photo ${index + 1}`}
            data-testid="retake-input"
            onChange={(e) => {
              const file = e.target.files?.[0];
              e.target.value = '';
              if (file) onRetake(image, file);
            }}
          />
          <Button onClick={() => retakeRef.current?.click()} disabled={busy} icon={<Camera className="icon" />}>
            Retake photo
          </Button>
        </div>
      )}
      {retakeError && (
        <Callout status="danger" title="The new photo could not be checked" role="alert">
          <p>{retakeError}</p>
        </Callout>
      )}

      {/* ImageResultView carries the disclaimer; keep it on screen while the new photo is checked. */}
      {retaking && <Disclaimer />}

      <div className="ws-actions ws-actions-split">
        <Button onClick={onAdd} disabled={!canAdd} icon={<ImagePlus className="icon" />}>
          Add another image
        </Button>
        <ButtonLink variant="ghost" to={`/patients/${encodeURIComponent(screening.patientId)}`} icon={<User className="icon" />}>
          Open patient record
        </ButtonLink>
        <Button variant="secondary" onClick={onFinish} disabled={busy} className="ws-actions-end">
          Finish screening
        </Button>
      </div>
    </div>
  );
}
