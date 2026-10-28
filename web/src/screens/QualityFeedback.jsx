import { useRef, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { useRetake, useScreening } from '../api/hooks';
import { AnalysisProgress } from '../components/AnalysisProgress';
import { Button, ButtonLink } from '../components/Button';
import { ArrowRight, Camera } from '../components/Icons';
import { useToast } from '../components/Toast';
import { Callout, Disclaimer, ErrorState, PageHeading, PageSkeleton } from '../components/ui';
import { eyeLabel } from '../lib/format';
import { useStagedProgress } from '../lib/progress';
import { isAcceptedType, resizeOrOriginal } from '../lib/resizeImage';

function capitalise(s) {
  return s ? s.charAt(0).toUpperCase() + s.slice(1) : s;
}

/** One photo that needs a retake: reasons + one-tap "Retake photo" (camera on phones via capture="environment"). */
function RetakeCard({ screeningId, image, index }) {
  const inputRef = useRef(null);
  const retake = useRetake(screeningId);
  const { notify } = useToast();
  const [error, setError] = useState(null);
  const progressStep = useStagedProgress(retake.isPending);
  const label = eyeLabel(image.eye);
  const reasons = image.result?.quality.reasons.length ? image.result.quality.reasons : (image.result?.decision.reasons ?? []);

  const onFile = async (e) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    setError(null);
    if (!isAcceptedType(file.type)) {
      setError('Only JPEG or PNG photos can be used.');
      return;
    }
    try {
      const resized = await resizeOrOriginal(file);
      await retake.mutateAsync({ imageId: image.id, file: resized });
      notify('Photo replaced', `The new ${label.toLowerCase()} photo was checked again.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Please try again.');
    }
  };

  return (
    <li className="card card-pad stack" data-testid="retake-card">
      <div className="retake-head">
        <img src={image.url} alt={`Retina ${index + 1}, ${label}`} className="thumb" />
        <div className="retake-body">
          <p className="strong">
            Photo {index + 1} · {label}
          </p>
          <Callout status="warn" icon={Camera} title="Photo quality too low to read" className="mt-2">
            {reasons.length > 0 ? (
              <ul className="bullets">
                {reasons.map((r) => (
                  <li key={r}>{capitalise(r)}</li>
                ))}
              </ul>
            ) : (
              <p>No specific reason was given.</p>
            )}
          </Callout>
        </div>
      </div>
      {retake.isPending ? (
        <AnalysisProgress step={progressStep} title="Checking the new photo" />
      ) : (
        <>
          <input
            ref={inputRef}
            type="file"
            accept="image/jpeg,image/png"
            capture="environment"
            hidden
            aria-label={`Retake photo ${index + 1}, ${label}`}
            data-testid={`retake-input-${index}`}
            onChange={(e) => void onFile(e)}
          />
          <Button block size="lg" icon={<Camera className="icon" />} onClick={() => inputRef.current?.click()}>
            Retake photo
          </Button>
        </>
      )}
      {error && (
        <Callout status="danger" title="The new photo could not be checked" role="alert">
          {error}
        </Callout>
      )}
    </li>
  );
}

/** Screen 4 — Quality feedback: reasons for each unreadable photo and a one-tap retake. */
export default function QualityFeedback() {
  const { id = '' } = useParams();
  const screening = useScreening(id);

  if (screening.isPending) {
    return (
      <div className="stack-lg">
        <PageHeading title="Photo quality">Photo quality</PageHeading>
        <PageSkeleton label="Loading photo quality" />
      </div>
    );
  }
  if (screening.isError) {
    return (
      <div className="stack-lg">
        <PageHeading title="Photo quality">Photo quality</PageHeading>
        <ErrorState title="Could not load this screening" error={screening.error} onRetry={() => void screening.refetch()} />
      </div>
    );
  }

  const s = screening.data;
  const retakes = s.images.map((image, index) => ({ image, index })).filter(({ image }) => image.result?.decision.code === 'RETAKE');
  const resultPath = `/screenings/${encodeURIComponent(s.id)}`;
  const n = retakes.length;

  return (
    <div className="page-md stack-lg">
      <PageHeading title="Photo quality" subtitle={n ? 'Some photos are not clear enough to read. Take them again for a result.' : undefined}>
        {n ? `${n} photo${n === 1 ? '' : 's'} need${n === 1 ? 's' : ''} a retake` : 'Photos are readable'}
      </PageHeading>

      <div aria-live="polite">
        {n === 0 && (
          <Callout status="ok" title="All photos are clear enough to read" role="status">
            The result is ready.
          </Callout>
        )}
      </div>

      {n > 0 && (
        <ul className="stack">
          {retakes.map(({ image, index }) => (
            <RetakeCard key={image.id} screeningId={s.id} image={image} index={index} />
          ))}
        </ul>
      )}

      <Disclaimer />

      <div className="actions-end">
        {n === 0 ? (
          <ButtonLink to={resultPath} size="lg" icon={<ArrowRight className="icon" />}>
            See result
          </ButtonLink>
        ) : (
          <Link to={resultPath} className="link link-touch">
            Skip and see the result for the other photos
          </Link>
        )}
      </div>
    </div>
  );
}
