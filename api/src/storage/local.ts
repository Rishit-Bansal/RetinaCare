/** Local filesystem implementation of the storage interface, rooted at STORAGE_DIR. */
import { createReadStream } from 'node:fs';
import fs from 'node:fs/promises';
import path from 'node:path';
import { assertValidKey, InvalidStorageKeyError, StorageNotFoundError, type ObjectInfo, type Storage } from './types';

export class LocalStorage implements Storage {
  readonly root: string;

  constructor(root: string) {
    this.root = path.resolve(root);
  }

  /** Absolute path for a key; guarantees the result stays inside the root directory. */
  resolveKey(key: string): string {
    assertValidKey(key);
    const full = path.resolve(this.root, ...key.split('/'));
    const rel = path.relative(this.root, full);
    if (rel.startsWith('..') || path.isAbsolute(rel)) throw new InvalidStorageKeyError(key);
    return full;
  }

  async put(key: string, data: Buffer, contentType?: string): Promise<ObjectInfo> {
    const full = this.resolveKey(key);
    await fs.mkdir(path.dirname(full), { recursive: true });
    // Write to a temp file first, then rename, so readers never see a half-written file.
    const tmp = `${full}.${process.pid}.${Date.now()}.tmp`;
    await fs.writeFile(tmp, data);
    await fs.rename(tmp, full);
    return { key, size: data.length, contentType };
  }

  async get(key: string): Promise<Buffer> {
    const full = this.resolveKey(key);
    try {
      return await fs.readFile(full);
    } catch (err) {
      if ((err as NodeJS.ErrnoException).code === 'ENOENT') throw new StorageNotFoundError(key);
      throw err;
    }
  }

  async stream(key: string): Promise<{ stream: ReturnType<typeof createReadStream>; size: number }> {
    const full = this.resolveKey(key);
    let size: number;
    try {
      const st = await fs.stat(full);
      if (!st.isFile()) throw new StorageNotFoundError(key);
      size = st.size;
    } catch (err) {
      if ((err as NodeJS.ErrnoException).code === 'ENOENT') throw new StorageNotFoundError(key);
      throw err;
    }
    return { stream: createReadStream(full), size };
  }

  async delete(key: string): Promise<void> {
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

  async exists(key: string): Promise<boolean> {
    try {
      const st = await fs.stat(this.resolveKey(key));
      return st.isFile();
    } catch (err) {
      if (err instanceof InvalidStorageKeyError) throw err;
      return false;
    }
  }
}
