import { decisionMeta } from '../../lib/decision';
import { eyeLabel } from '../../lib/format';
import { Button } from '../Button';
import { DecisionBadge } from '../DecisionBadge';
import { CheckCircle, CircleDashed, ImagePlus, Loader, XCircle } from '../Icons';
import { useFileDrop } from './PhotoDropzone';
import { MAX_PHOTOS } from './queue';

const LOCAL_STATUS = {
  pending: { label: 'Ready to run', icon: CircleDashed, tone: '' },
  processing: { label: 'Analysing…', icon: Loader, tone: '' },
  failed: { label: 'Failed', icon: XCircle, tone: 'tone-danger' },
};

function QueueButton({ selected, onClick, thumb, thumbAlt, name, detail, status }) {
  return (
    <button type="button" className="ws-queue-button" aria-current={selected ? 'true' : undefined} onClick={onClick}>
      {thumb ? <img src={thumb} alt={thumbAlt} className="thumb-sm" /> : <span className="thumb-sm" aria-hidden="true" />}
      <span className="ws-queue-text">
        <span className="ws-queue-name truncate" title={name}>
          {name}
        </span>
        <span className="ws-queue-detail text-sm muted">{detail}</span>
        <span className="ws-queue-status">{status}</span>
      </span>
    </button>
  );
}

/**
 * The session's photo list: saved photos (status "Completed" with their decision) followed by photos waiting on
 * this device ("Ready to run", "Analysing…", "Failed"). Each row is a button that selects the photo; the selected
 * row carries aria-current. Files can also be dropped onto the list.
 */
export function ImageQueue({ savedImages, localItems, selection, onSelect, onAdd, onFiles, canAdd, busy }) {
  const total = savedImages.length + localItems.length;
  const { dragActive, handlers } = useFileDrop(onFiles, !canAdd);
  const isSelected = (type, id) => selection?.type === type && selection.id === id;

  return (
    <div className={`ws-queue${dragActive ? ' is-drag' : ''}`} {...handlers}>
      <p className="text-sm muted tabular" data-testid="photo-counter">
        {total} of {MAX_PHOTOS} photos
      </p>

      {total === 0 ? (
        <p className="text-sm muted">No photos yet. Add the first photo to start this screening.</p>
      ) : (
        <ul className="ws-queue-list" data-testid="image-queue" aria-label="Photos in this screening">
          {savedImages.map((im, i) => {
            const name = im.name ?? `Photo ${i + 1}`;
            const code = im.result?.decision.code;
            return (
              <li key={im.id} data-testid="queue-item" data-state="completed">
                <QueueButton
                  selected={isSelected('saved', im.id)}
                  onClick={() => onSelect({ type: 'saved', id: im.id })}
                  thumb={im.url}
                  thumbAlt=""
                  name={`${i + 1}. ${name}`}
                  detail={eyeLabel(im.eye)}
                  status={
                    <>
                      <span className="ws-status tone-ok">
                        <CheckCircle className="icon-sm tone-icon" />
                        Completed
                      </span>
                      {code ? (
                        <DecisionBadge code={code} />
                      ) : (
                        <span className="text-sm muted">No result stored</span>
                      )}
                      {code && <span className="sr-only">{decisionMeta(code)?.advice}</span>}
                    </>
                  }
                />
              </li>
            );
          })}
          {localItems.map((item) => {
            const meta = LOCAL_STATUS[item.status];
            const Icon = meta.icon;
            return (
              <li key={item.key} data-testid="queue-item" data-state={item.status}>
                <QueueButton
                  selected={isSelected('local', item.key)}
                  onClick={() => onSelect({ type: 'local', id: item.key })}
                  thumb={item.previewUrl}
                  thumbAlt=""
                  name={item.name}
                  detail={`${eyeLabel(item.eye)} · not saved`}
                  status={
                    <span className={`ws-status ${meta.tone}`}>
                      <Icon className={`icon-sm tone-icon${item.status === 'processing' ? ' spin' : ''}`} />
                      {meta.label}
                    </span>
                  }
                />
              </li>
            );
          })}
        </ul>
      )}

      <Button
        variant="secondary"
        block
        onClick={onAdd}
        disabled={!canAdd}
        icon={<ImagePlus className="icon" />}
        data-testid="add-another-image"
      >
        {total === 0 ? 'Add image' : 'Add another image'}
      </Button>
      {!canAdd && total >= MAX_PHOTOS ? (
        <p className="text-sm muted">
          This session holds {MAX_PHOTOS} photos, the most allowed. Finish screening and start a new session to add more.
        </p>
      ) : (
        <p className="text-sm muted">You can also drop photos on this list.{busy ? ' New photos wait in the queue.' : ''}</p>
      )}
    </div>
  );
}
