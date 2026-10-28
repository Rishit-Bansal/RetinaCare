/**
 * Error types and the JSON error handler. Every error response has the shape
 * `{ "error": { "code": string, "message": string, "details"?: unknown }, "disclaimer": string }`
 * (docs/INTERFACES.md section 7; the disclaimer is CLAUDE.md B0.9).
 */
import multer from 'multer';
import { DISCLAIMER } from './constants.js';
import { isUniqueViolation } from './db.js';
import { MlError } from './services/ml.js';
import { InvalidStorageKeyError, StorageNotFoundError } from './storage/local.js';

export class HttpError extends Error {
  constructor(status, code, message, details) {
    super(message);
    this.name = 'HttpError';
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

export const badRequest = (message, details) => new HttpError(400, 'BAD_REQUEST', message, details);
export const unauthorized = (message = 'Please sign in.') => new HttpError(401, 'UNAUTHORIZED', message);
export const forbidden = (message = 'Your role is not allowed to do this.') => new HttpError(403, 'FORBIDDEN', message);
export const notFound = (what = 'Resource') => new HttpError(404, 'NOT_FOUND', `${what} not found.`);

/** 400 VALIDATION_ERROR with `details: [{ path, message }]`. */
export const validationError = (issues) =>
  new HttpError(400, 'VALIDATION_ERROR', 'Some fields are missing or invalid.', issues);

/** Map Multer upload errors to API errors. */
function fromMulter(err) {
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

export function toHttpError(err) {
  if (err instanceof HttpError) return err;
  if (err instanceof multer.MulterError) return fromMulter(err);
  if (err instanceof MlError) {
    // Nothing was stored in either case (see services/screenings.js), so the client may simply retry.
    if (err.code === 'ML_ERROR' && [400, 413, 415, 422].includes(err.upstreamStatus)) {
      // The ML service refused this particular photo (e.g. it cannot be decoded): a client-side problem.
      return new HttpError(422, 'IMAGE_REJECTED', 'The analysis service could not read this photo. Please retake it.', {
        upstreamStatus: err.upstreamStatus,
      });
    }
    return new HttpError(502, err.code, err.message, err.upstreamStatus ? { upstreamStatus: err.upstreamStatus } : undefined);
  }
  if (err instanceof StorageNotFoundError) return new HttpError(404, 'FILE_NOT_FOUND', 'The stored file was not found.');
  if (err instanceof InvalidStorageKeyError) return new HttpError(400, 'INVALID_KEY', 'Invalid file reference.');
  if (isUniqueViolation(err)) return new HttpError(409, 'CONFLICT', 'A record with this value already exists.');
  if (err?.type === 'entity.parse.failed') return new HttpError(400, 'INVALID_JSON', 'Request body is not valid JSON.');
  if (err?.type === 'entity.too.large') return new HttpError(413, 'BODY_TOO_LARGE', 'Request body is too large.');
  return new HttpError(500, 'INTERNAL', 'Something went wrong on the server.');
}

export function errorHandler(logger) {
  // Express recognises error handlers by their four parameters.
  // eslint-disable-next-line no-unused-vars
  return (err, req, res, next) => {
    const httpErr = toHttpError(err);
    if (httpErr.status >= 500) logger.error(`request failed: ${req.method} ${req.path}`, err);
    if (res.headersSent) {
      res.end();
      return;
    }
    const body = { error: { code: httpErr.code, message: httpErr.message }, disclaimer: DISCLAIMER };
    if (httpErr.details !== undefined) body.error.details = httpErr.details;
    res.status(httpErr.status).json(body);
  };
}

export function notFoundHandler(req, _res, next) {
  next(new HttpError(404, 'NOT_FOUND', `No route for ${req.method} ${req.path}.`));
}
