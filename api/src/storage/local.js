/**
 * Local filesystem storage rooted at STORAGE_DIR, behind a small S3-style interface:
 * `put(key, data)`, `get(key)`, `stream(key)`, `delete(key)`, `exists(key)`.
 *
 * Keys are forward-slash separated relative paths such as `screenings/<screeningId>/<imageId>/original.jpg`
 * (no leading slash, no `..`). Another backend (e.g. object storage) only has to offer the same five methods.
 */
import { createReadStream } from 'node:fs';
import fs from 'node:fs/promises';
import path from 'node:path';

export class StorageNotFoundError extends Error {
  constructor(key) {
    super(`Object not found: ${key}`);
    this.name = 'StorageNotFoundError';
  }
}

export class InvalidStorageKeyError extends Error {
  constructor(key) {
    super(`Invalid storage key: ${JSON.stringify(key)}`);
    this.name = 'InvalidStorageKeyError';
  }
}

const SEGMENT = /^[A-Za-z0-9._-]+$/;

/** Validate a storage key: relative, forward slashes, safe segments, no traversal. */
export function assertValidKey(key) {
  if (typeof key !== 'string' || key.length === 0 || key.length > 512) throw new InvalidStorageKeyError(key);
  for (const part of key.split('/')) {
    if (!SEGMENT.test(part) || part === '.' || part === '..') throw new InvalidStorageKeyError(key);
  }
}

export class LocalStorage {
  constructor(root) {
    this.root = path.resolve(root);
  }

  /** Absolute path for a key; guarantees the result stays inside the root directory. */
  resolveKey(key) {
    assertValidKey(key);
    const full = path.resolve(this.root, ...key.split('/'));
    const rel = path.relative(this.root, full);
    if (rel.startsWith('..') || path.isAbsolute(rel)) throw new InvalidStorageKeyError(key);
    return full;
  }

  /** Store bytes under `key`, replacing any existing object. */
  async put(key, data, contentType) {
    const full = this.resolveKey(key);
    await fs.mkdir(path.dirname(full), { recursive: true });
    // Write to a temp file first, then rename, so readers never see a half-written file.
    const tmp = `${full}.${process.pid}.${Date.now()}.tmp`;
    await fs.writeFile(tmp, data);
    await fs.rename(tmp, full);
    return { key, size: data.length, contentType };
  }

  /** Read the whole object. Rejects with StorageNotFoundError when missing. */
  async get(key) {
    const full = this.resolveKey(key);
    try {
      return await fs.readFile(full);
    } catch (err) {
      if (err.code === 'ENOENT') throw new StorageNotFoundError(key);
      throw err;
    }
  }

  /** Stream the object: `{ stream, size }`. Rejects with StorageNotFoundError when missing. */
  async stream(key) {
    const full = this.resolveKey(key);
    let st;
    try {
      st = await fs.stat(full);
    } catch (err) {
      if (err.code === 'ENOENT') throw new StorageNotFoundError(key);
      throw err;
    }
    if (!st.isFile()) throw new StorageNotFoundError(key);
    return { stream: createReadStream(full), size: st.size };
  }

  /** Delete the object; deleting a missing object is not an error. */
  async delete(key) {
    const full = this.resolveKey(key);
    await fs.rm(full, { force: true });
    // Remove now-empty parent directories up to (not including) the root.
    let dir = path.dirname(full);
    while (dir.startsWith(this.root) && dir !== this.root) {
      try {
        await fs.rmdir(dir);
      } catch {
        break;
      }
      dir = path.dirname(dir);
    }
  }

  /** True when the object exists. */
  async exists(key) {
    try {
      const st = await fs.stat(this.resolveKey(key));
      return st.isFile();
    } catch (err) {
      if (err instanceof InvalidStorageKeyError) throw err;
      return false;
    }
  }
}
