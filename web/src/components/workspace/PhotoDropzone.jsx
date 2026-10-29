import { useEffect, useRef, useState } from 'react';
import { Button } from '../Button';
import { ImagePlus } from '../Icons';
import { MAX_PHOTOS } from './queue';

/**
 * Native drag-and-drop for photo files. Returns `{ dragActive, handlers }`; spread `handlers` on the drop target.
 * The drag depth counter keeps the highlight steady while the pointer moves over child elements.
 */
export function useFileDrop(onFiles, disabled = false) {
  const depth = useRef(0);
  const [dragActive, setDragActive] = useState(false);
  const stop = (e) => {
    e.preventDefault();
    e.stopPropagation();
  };
  const handlers = {
    onDragEnter: (e) => {
      stop(e);
      if (disabled) return;
      depth.current += 1;
      setDragActive(true);
    },
    onDragOver: stop,
    onDragLeave: (e) => {
      stop(e);
      depth.current = Math.max(0, depth.current - 1);
      if (depth.current === 0) setDragActive(false);
    },
    onDrop: (e) => {
      stop(e);
      depth.current = 0;
      setDragActive(false);
      if (!disabled) onFiles(Array.from(e.dataTransfer?.files ?? []));
    },
  };
  return { dragActive, handlers };
}

/** A photo dropped just outside a drop target must not make the browser open the file (and lose the queue). */
export function useDocumentDropGuard() {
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
}

/**
 * The large empty-state drop zone: drag photos onto it or use "Choose photos" (which opens the workspace's shared
 * hidden file input through `onBrowse`).
 */
export function PhotoDropzone({ disabled = false, onFiles, onBrowse }) {
  const { dragActive, handlers } = useFileDrop(onFiles, disabled);
  return (
    <div className={`ws-dropzone${dragActive ? ' is-drag' : ''}`} data-testid="photo-dropzone" {...handlers}>
      <ImagePlus className="icon-xl ws-dropzone-icon" />
      <p className="strong">{dragActive ? 'Drop the photos here' : 'Drag retinal photos here'}</p>
      <ul className="ws-dropzone-notes text-sm muted">
        <li>JPEG or PNG photos, one or several at a time.</li>
        <li>Large photos are resized on this device before upload.</li>
        <li>Up to {MAX_PHOTOS} photos per screening session.</li>
      </ul>
      <Button variant="secondary" onClick={onBrowse} disabled={disabled} icon={<ImagePlus className="icon" />}>
        Choose photos
      </Button>
    </div>
  );
}
