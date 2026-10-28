/**
 * Multipart upload handling (Multer, in memory): JPEG/PNG only, at most 10 MB per file, 1-4 files.
 * The declared MIME type is checked here; the real file type is checked again from the magic bytes
 * (`verifiedMime`) before anything is analysed or stored.
 */
import multer from 'multer';
import { ALLOWED_IMAGE_MIME, MAX_IMAGES_PER_SCREENING, MAX_UPLOAD_BYTES } from './constants.js';
import { HttpError } from './errors.js';
import { normaliseDeclaredMime, sniffImageMime } from './services/mime.js';

export const UNSUPPORTED_TYPE_MESSAGE = 'Only JPEG and PNG photos are accepted.';

function imageUploader(maxFiles) {
  return multer({
    storage: multer.memoryStorage(),
    limits: { fileSize: MAX_UPLOAD_BYTES, files: maxFiles, fields: 20, fieldSize: 64 * 1024, parts: maxFiles + 20 },
    fileFilter: (_req, file, cb) => {
      if (ALLOWED_IMAGE_MIME.includes(normaliseDeclaredMime(file.mimetype))) cb(null, true);
      else cb(new HttpError(415, 'UNSUPPORTED_MEDIA_TYPE', UNSUPPORTED_TYPE_MESSAGE));
    },
  });
}

/** `images` field, 1-4 files (the minimum is enforced by the route). */
export const screeningUpload = imageUploader(MAX_IMAGES_PER_SCREENING).array('images', MAX_IMAGES_PER_SCREENING);

/** Single `image` field (retake). */
export const singleImageUpload = imageUploader(1).single('image');

/**
 * Verify an uploaded Multer file by its magic bytes and return its MIME type.
 * Throws 415 when the content is not a JPEG/PNG (whatever the client declared).
 */
export function verifiedMime(file) {
  const sniffed = sniffImageMime(file.buffer);
  if (!sniffed) throw new HttpError(415, 'UNSUPPORTED_MEDIA_TYPE', UNSUPPORTED_TYPE_MESSAGE);
  return sniffed;
}
