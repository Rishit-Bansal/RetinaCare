/**
 * Placeholder for an S3-compatible backend behind the same interface.
 *
 * The project runs on local disk (LocalStorage); this class exists so a deployment can swap in
 * object storage without touching callers. It is intentionally not wired into the default config:
 * every method rejects with a clear message until an implementation (e.g. @aws-sdk/client-s3) is added.
 */
import type { Readable } from 'node:stream';
import type { ObjectInfo, Storage } from './types';

export interface S3StorageOptions {
  bucket: string;
  region?: string;
  endpoint?: string;
  prefix?: string;
}

export class S3Storage implements Storage {
  readonly options: S3StorageOptions;

  constructor(options: S3StorageOptions) {
    this.options = options;
  }

  private notConfigured(): Error {
    return new Error(
      `S3Storage (bucket "${this.options.bucket}") is not implemented in this build; use LocalStorage (STORAGE_DIR).`,
    );
  }

  async put(_key: string, _data: Buffer, _contentType?: string): Promise<ObjectInfo> {
    throw this.notConfigured();
  }

  async get(_key: string): Promise<Buffer> {
    throw this.notConfigured();
  }

  async stream(_key: string): Promise<{ stream: Readable; size: number }> {
    throw this.notConfigured();
  }

  async delete(_key: string): Promise<void> {
    throw this.notConfigured();
  }

  async exists(_key: string): Promise<boolean> {
    throw this.notConfigured();
  }
}
