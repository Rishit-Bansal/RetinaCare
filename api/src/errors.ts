/**
 * Error types and the JSON error handler. Every error response has the shape
 * `{ "error": { "code": string, "message": string, "details"?: unknown }, "disclaimer": string }`
 * (docs/INTERFACES.md section 7; the disclaimer is CLAUDE.md B0.9).
 */
import { Prisma } from '@prisma/client';
import type { ErrorRequestHandler, RequestHandler } from 'express';
import multer from 'multer';
import { ZodError } from 'zod';
import { DISCLAIMER } from './constants';
import type { Logger } from './logger';
import { MlError } from './services/ml';
import { InvalidStorageKeyError, StorageNotFoundError } from './storage/types';

export class HttpError extends Error {
  readonly status: number;
  readonly code: string;
  readonly details?: unknown;

  constructor(status: number, code: string, message: string, details?: unknown) {
    super(message);
    this.name = 'HttpError';
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

export const badRequest = (message: string, details?: unknown): HttpError =>
  new HttpError(400, 'BAD_REQUEST', message, details);
export const unauthorized = (message = 'Please sign in.'): HttpError => new HttpError(401, 'UNAUTHORIZED', message);
export const forbidden = (message = 'Your role is not allowed to do this.'): HttpError =>
  new HttpError(403, 'FORBIDDEN', message);
export const notFound = (what = 'Resource'): HttpError => new HttpError(404, 'NOT_FOUND', `${what} not found.`);

/** Map Multer upload errors to API errors. */
function fromMulter(err: multer.MulterError): HttpError {
  switch (err.code) {
    case 'LIMIT_FILE_SIZE':
      return new HttpError(413, 'FILE_TOO_LARGE', 'Each image must be 10 MB or smaller.');
    case 'LIMIT_FILE_COUNT':
      return new HttpError(400, 'TOO_MANY_FILES', 'Upload between 1 and 4 images per screening.');
    case 'LIMIT_UNEXPECTED_FILE':
      // Multer reports "more files than maxCount" for a known field with this code as well.
      if (err.field === 'images') return new HttpError(400, 'TOO_MANY_FILES', 'Upload between 1 and 4 images per screening.');
      if (err.field === 'image') return new HttpError(400, 'TOO_MANY_FILES', 'Upload exactly one image for a retake.');
      return new HttpError(400, 'UNEXPECTED_FILE', `Unexpected file field "${err.field ?? ''}".`);
    default:
      return new HttpError(400, 'UPLOAD_ERROR', err.message);
  }
}

export function toHttpError(err: unknown): HttpError {
  if (err instanceof HttpError) return err;
  if (err instanceof multer.MulterError) return fromMulter(err);
  if (err instanceof MlError) {
    // Nothing was stored in either case (see services/screenings.ts), so the client may simply retry.
    if (err.code === 'ML_ERROR' && err.upstreamStatus !== undefined && [400, 413, 415, 422].includes(err.upstreamStatus)) {
      // The ML service refused this particular photo (e.g. it cannot be decoded): a client-side problem.
      return new HttpError(422, 'IMAGE_REJECTED', 'The analysis service could not read this photo. Please retake it.', {
        upstreamStatus: err.upstreamStatus,
      });
    }
    return new HttpError(502, err.code, err.message, err.upstreamStatus ? { upstreamStatus: err.upstreamStatus } : undefined);
  }
  if (err instanceof StorageNotFoundError) return new HttpError(404, 'FILE_NOT_FOUND', 'The stored file was not found.');
  if (err instanceof InvalidStorageKeyError) return new HttpError(400, 'INVALID_KEY', 'Invalid file reference.');
  if (err instanceof Prisma.PrismaClientKnownRequestError) {
    if (err.code === 'P2002') return new HttpError(409, 'CONFLICT', 'A record with this value already exists.');
    if (err.code === 'P2025') return new HttpError(404, 'NOT_FOUND', 'Record not found.');
  }
  if (err instanceof ZodError) {
    return new HttpError(
      400,
      'VALIDATION_ERROR',
      'Some fields are missing or invalid.',
      err.issues.map((i) => ({ path: i.path.join('.'), message: i.message })),
    );
  }
  const e = err as { type?: string; status?: number; message?: string };
  if (e && e.type === 'entity.parse.failed') return new HttpError(400, 'INVALID_JSON', 'Request body is not valid JSON.');
  if (e && e.type === 'entity.too.large') return new HttpError(413, 'BODY_TOO_LARGE', 'Request body is too large.');
  return new HttpError(500, 'INTERNAL', 'Something went wrong on the server.');
}

export function errorHandler(logger: Logger): ErrorRequestHandler {
  return (err, req, res, _next) => {
    const httpErr = toHttpError(err);
    if (httpErr.status >= 500) {
      logger.error({ err, path: req.path, method: req.method }, 'request failed');
    }
    if (res.headersSent) {
      res.end();
      return;
    }
    const body: { error: { code: string; message: string; details?: unknown }; disclaimer: typeof DISCLAIMER } = {
      error: { code: httpErr.code, message: httpErr.message },
      disclaimer: DISCLAIMER,
    };
    if (httpErr.details !== undefined) body.error.details = httpErr.details;
    res.status(httpErr.status).json(body);
  };
}

export const notFoundHandler: RequestHandler = (req, _res, next) => {
  next(new HttpError(404, 'NOT_FOUND', `No route for ${req.method} ${req.path}.`));
};
