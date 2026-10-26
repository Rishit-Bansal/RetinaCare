import { useRef, useState, type ChangeEvent } from 'react';
import { Link, useParams } from 'react-router-dom';
import { Camera, ArrowRight } from 'lucide-react';
import { useRetake, useScreening } from '../api/queries';
import type { ScreeningImage } from '../api/types';
import { AnalysisProgress } from '../components/AnalysisProgress';
import { Button, ButtonLink } from '../components/Button';
import { Callout, Disclaimer, ErrorState, PageHeading, PageSkeleton } from '../components/ui';
import { useToast } from '../components/Toast';
import { eyeLabel } from '../lib/format';
import { useStagedProgress } from '../lib/progress';
import { isAcceptedType, resizeOrOriginal } from '../lib/resizeImage';

function capitalise(s: string): string {
  return s ? s.charAt(0).toUpperCase() + s.slice(1) : s;
}

/** One photo that needs a retake: reasons + one-tap "Retake photo" (camera on phones via capture="environment"). */
function RetakeCard({ screeningId, image, index }: { screeningId: string; image: ScreeningImage; index: number }) {
  const inputRef = useRef<HTMLInputElement>(null);
  const retake = useRetake(screeningId);
  const { notify } = useToast();
  const [error, setError] = useState<string | null>(null);
  const progressStep = useStagedProgress(retake.isPending);
  const label = eyeLabel(image.eye);
  const reasons = image.result?.quality.reasons.length ? image.result.quality.reasons : (image.result?.decision.reasons ?? []);

  const onFile = async (e: ChangeEvent<HTMLInputElement>) => {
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
    <li className="card space-y-4 p-4 sm:p-6" data-testid="retake-card">
      <div className="flex gap-4">
        <img src={image.url} alt={`Retina ${index + 1}, ${label}`} className="h-24 w-24 shrink-0 rounded-xl bg-black object-cover" />
        <div className="min-w-0 flex-1">
          <p className="font-semibold text-ink">
            Photo {index + 1} · {label}
          </p>
          <Callout status="warn" icon={Camera} title="Photo quality too low to read" className="mt-2">
            {reasons.length > 0 ? (
              <ul className="list-disc space-y-1 pl-5">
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
            className="hidden"
            aria-label={`Retake photo ${index + 1}, ${label}`}
            data-testid={`retake-input-${index}`}
            onChange={(e) => void onFile(e)}
          />
          <Button block size="lg" icon={<Camera aria-hidden="true" className="h-5 w-5" />} onClick={() => inputRef.current?.click()}>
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
      <div className="space-y-6">
        <PageHeading title="Photo quality">Photo quality</PageHeading>
        <PageSkeleton label="Loading photo quality" />
      </div>
    );
  }
  if (screening.isError) {
    return (
      <div className="space-y-6">
        <PageHeading title="Photo quality">Photo quality</PageHeading>
        <ErrorState title="Could not load this screening" error={screening.error} onRetry={() => void screening.refetch()} />
      </div>
    );
  }

  const s = screening.data;
  const indexed = s.images.map((image, index) => ({ image, index }));
  const retakes = indexed.filter(({ image }) => image.result?.decision.code === 'RETAKE');
  const resultPath = `/screenings/${encodeURIComponent(s.id)}`;

  return (
    <div className="mx-auto max-w-3xl space-y-6">
      <PageHeading
        title="Photo quality"
        subtitle={retakes.length ? 'Some photos are not clear enough to read. Take them again for a result.' : undefined}
      >
        {retakes.length ? `${retakes.length} photo${retakes.length === 1 ? '' : 's'} need${retakes.length === 1 ? 's' : ''} a retake` : 'Photos are readable'}
      </PageHeading>

      <div aria-live="polite">
        {retakes.length === 0 && (
          <Callout status="ok" title="All photos are clear enough to read" role="status">
            The result is ready.
          </Callout>
        )}
      </div>

      {retakes.length > 0 && (
        <ul className="space-y-4">
          {retakes.map(({ image, index }) => (
            <RetakeCard key={image.id} screeningId={s.id} image={image} index={index} />
          ))}
        </ul>
      )}

      <Disclaimer />

      <div className="flex justify-end">
        {retakes.length === 0 ? (
          <ButtonLink to={resultPath} size="lg" icon={<ArrowRight aria-hidden="true" className="h-5 w-5" />}>
            See result
          </ButtonLink>
        ) : (
          <Link to={resultPath} className="link inline-flex min-h-[2.75rem] items-center">
            Skip and see the result for the other photos
          </Link>
        )}
      </div>
    </div>
  );
}
