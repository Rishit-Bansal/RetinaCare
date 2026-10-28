/**
 * Browser-side resize before upload: longest side <= maxSide (default 1600 px), JPEG re-encoded at quality 0.92,
 * PNG kept lossless, file type and name preserved. Images already small enough are sent untouched (no re-encode).
 */
export const ACCEPTED_TYPES = ['image/jpeg', 'image/png'];
export const DEFAULT_MAX_SIDE = 1600;
export const DEFAULT_JPEG_QUALITY = 0.92;
export const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;

/**
 * Target size keeping the aspect ratio; never upscales.
 * scale = min(1, maxSide / max(w, h)); each side = round(side * scale), at least 1.
 */
export function computeTargetSize(width, height, maxSide = DEFAULT_MAX_SIDE) {
  if (!(width > 0) || !(height > 0)) throw new Error('Image has no size');
  const scale = Math.min(1, maxSide / Math.max(width, height));
  return {
    width: Math.max(1, Math.round(width * scale)),
    height: Math.max(1, Math.round(height * scale)),
  };
}

export function isAcceptedType(type) {
  return ACCEPTED_TYPES.includes(type);
}

/** Decode a file into `{ width, height, source, close? }` (source can be drawn on a canvas). */
async function decodeInBrowser(file) {
  if (typeof createImageBitmap === 'function') {
    try {
      const bmp = await createImageBitmap(file);
      return { width: bmp.width, height: bmp.height, source: bmp, close: () => bmp.close() };
    } catch {
      /* fall through to <img> decoding */
    }
  }
  const url = URL.createObjectURL(file);
  try {
    const img = new Image();
    img.decoding = 'async';
    img.src = url;
    await img.decode();
    return { width: img.naturalWidth, height: img.naturalHeight, source: img };
  } finally {
    URL.revokeObjectURL(url);
  }
}

async function encodeInBrowser(img, target, type, quality) {
  const canvas = document.createElement('canvas');
  canvas.width = target.width;
  canvas.height = target.height;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Canvas is not available');
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(img.source, 0, 0, target.width, target.height);
  return new Promise((resolve, reject) => {
    canvas.toBlob((b) => (b ? resolve(b) : reject(new Error('Could not encode the photo'))), type, quality);
  });
}

/** Decoding/encoding are injected (`env`) so the logic is testable without a real canvas. */
export const browserResizeEnv = { decode: decodeInBrowser, encode: encodeInBrowser };

export async function resizeImageFile(file, opts = {}, env = browserResizeEnv) {
  if (!isAcceptedType(file.type)) throw new Error('Only JPEG or PNG photos can be used.');
  const maxSide = opts.maxSide ?? DEFAULT_MAX_SIDE;
  const quality = opts.quality ?? DEFAULT_JPEG_QUALITY;
  const img = await env.decode(file);
  try {
    const target = computeTargetSize(img.width, img.height, maxSide);
    if (target.width === img.width && target.height === img.height) return file;
    const blob = await env.encode(img, target, file.type, file.type === 'image/jpeg' ? quality : undefined);
    return new File([blob], file.name, { type: file.type, lastModified: file.lastModified });
  } finally {
    img.close?.();
  }
}

/** Resize but never fail the upload: on decode/encode errors the original file is used. */
export async function resizeOrOriginal(file, opts, env) {
  try {
    return await resizeImageFile(file, opts, env);
  } catch (e) {
    if (!isAcceptedType(file.type)) throw e;
    return file;
  }
}
