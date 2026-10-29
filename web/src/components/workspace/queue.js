/**
 * Helpers for the screening workspace's local photo queue (photos chosen on this device that are not saved yet).
 */
import { MAX_SESSION_PHOTOS } from '../../api/client';
import { ACCEPTED_TYPES } from '../../lib/resizeImage';

/** Most photos one screening session can hold (saved + waiting to run). */
export const MAX_PHOTOS = MAX_SESSION_PHOTOS;
/** Raw files may be larger than the API limit: they are resized on this device right before upload. */
export const MAX_RAW_BYTES = 40 * 1024 * 1024;

export const EYE_OPTIONS = [
  { value: 'OD', label: 'Right eye (OD)' },
  { value: 'OS', label: 'Left eye (OS)' },
  { value: 'unknown', label: 'Not recorded' },
];

export function formatBytes(n) {
  if (typeof n !== 'number' || !Number.isFinite(n)) return '—';
  if (n >= 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(1)} MB`;
  return `${Math.max(1, Math.round(n / 1024))} KB`;
}

export function plural(n, word) {
  return `${n} ${word}${n === 1 ? '' : 's'}`;
}

let nextKey = 1;

/**
 * Split chosen files into queue items and per-file messages. `room` = photos the session can still take.
 * Nothing is dropped silently: every rejected file gets a message naming it and the reason.
 * Returns `{ items: [{ key, file, previewUrl, name, size, eye, status, error }], messages: string[] }`.
 */
export function prepareFiles(files, room) {
  const items = [];
  const messages = [];
  let left = Math.max(0, room);
  for (const file of files) {
    const name = file.name || 'Unnamed file';
    if (!ACCEPTED_TYPES.includes(file.type)) {
      messages.push(`${name}: not added. Only JPEG or PNG photos can be used.`);
    } else if (file.size > MAX_RAW_BYTES) {
      messages.push(`${name}: not added. The file is larger than ${MAX_RAW_BYTES / (1024 * 1024)} MB.`);
    } else if (left <= 0) {
      messages.push(`${name}: not added. A screening session holds at most ${MAX_PHOTOS} photos.`);
    } else {
      left -= 1;
      items.push({
        key: `local-${nextKey++}`,
        file,
        previewUrl: URL.createObjectURL(file),
        name,
        size: file.size,
        eye: 'unknown',
        status: 'pending',
        error: null,
      });
    }
  }
  return { items, messages };
}

export function revokePreview(item) {
  if (item?.previewUrl) URL.revokeObjectURL(item.previewUrl);
}

/** Eye value sent to the API: OD / OS, or UNKNOWN when it was not recorded. */
export function apiEye(eye) {
  return eye === 'OD' || eye === 'OS' ? eye : 'UNKNOWN';
}
