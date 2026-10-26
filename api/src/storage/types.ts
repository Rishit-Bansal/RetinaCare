/**
 * Small S3-compatible object storage interface. Keys are forward-slash separated relative paths
 * such as `screenings/<screeningId>/<imageId>/original.jpg` (no leading slash, no `..`).
 */
import type { Readable } from 'node:stream';

export interface ObjectInfo {
  key: string;
  size: number;
  contentType?: string;
}

export interface Storage {
  /** Store bytes under `key`, replacing any existing object. */
  put(key: string, data: Buffer, contentType?: string): Promise<ObjectInfo>;
  /** Read the whole object. Rejects with StorageNotFoundError when missing. */
  get(key: string): Promise<Buffer>;
  /** Stream the object. Rejects with StorageNotFoundError when missing. */
  stream(key: string): Promise<{ stream: Readable; size: number }>;
  /** Delete the object; deleting a missing object is not an error. */
  delete(key: string): Promise<void>;
  /** True when the object exists. */
  exists(key: string): Promise<boolean>;
}

export class StorageNotFoundError extends Error {
  constructor(key: string) {
    super(`Object not found: ${key}`);
    this.name = 'StorageNotFoundError';
  }
}

export class InvalidStorageKeyError extends Error {
  constructor(key: string) {
    super(`Invalid storage key: ${JSON.stringify(key)}`);
    this.name = 'InvalidStorageKeyError';
  }
}

const SEGMENT = /^[A-Za-z0-9._-]+$/;

/** Validate a storage key: relative, forward slashes, safe segments, no traversal. */
export function assertValidKey(key: string): void {
  if (typeof key !== 'string' || key.length === 0 || key.length > 512) throw new InvalidStorageKeyError(key);
  const parts = key.split('/');
  for (const part of parts) {
    if (!SEGMENT.test(part) || part === '.' || part === '..') throw new InvalidStorageKeyError(key);
  }
}
