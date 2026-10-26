/**
 * Browser-side resize before upload: longest side <= maxSide (default 1600 px), JPEG re-encoded at quality 0.92,
 * PNG kept lossless, file type and name preserved. Images already small enough are sent untouched (no re-encode).
 */
export const ACCEPTED_TYPES = ['image/jpeg', 'image/png'] as const;
export type AcceptedType = (typeof ACCEPTED_TYPES)[number];
export const DEFAULT_MAX_SIDE = 1600;
export const DEFAULT_JPEG_QUALITY = 0.92;
export const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;

export interface Size {
  width: number;
  height: number;
}

/**
 * Target size keeping the aspect ratio; never upscales.
 * scale = min(1, maxSide / max(w, h)); each side = round(side * scale), at least 1.
 */
export function computeTargetSize(width: number, height: number, maxSide = DEFAULT_MAX_SIDE): Size {
  if (!(width > 0) || !(height > 0)) throw new Error('Image has no size');
  const scale = Math.min(1, maxSide / Math.max(width, height));
  return {
    width: Math.max(1, Math.round(width * scale)),
    height: Math.max(1, Math.round(height * scale)),
  };
}

export function isAcceptedType(type: string): type is AcceptedType {
  return (ACCEPTED_TYPES as readonly string[]).includes(type);
}

export interface DecodedImage {
  width: number;
  height: number;
  source: CanvasImageSource;
  close?: () => void;
}

/** Decoding/encoding are injected so the logic is testable without a real canvas. */
export interface ResizeEnv {
  decode: (file: Blob) => Promise<DecodedImage>;
  encode: (img: DecodedImage, target: Size, type: AcceptedType, quality: number | undefined) => Promise<Blob>;
}

async function decodeInBrowser(file: Blob): Promise<DecodedImage> {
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

async function encodeInBrowser(
  img: DecodedImage,
  target: Size,
  type: AcceptedType,
  quality: number | undefined,
): Promise<Blob> {
  const canvas = document.createElement('canvas');
  canvas.width = target.width;
  canvas.height = target.height;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Canvas is not available');
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(img.source, 0, 0, target.width, target.height);
  return new Promise<Blob>((resolve, reject) => {
    canvas.toBlob((b) => (b ? resolve(b) : reject(new Error('Could not encode the photo'))), type, quality);
  });
}

export const browserResizeEnv: ResizeEnv = { decode: decodeInBrowser, encode: encodeInBrowser };

export interface ResizeOptions {
  maxSide?: number;
  quality?: number;
}

export async function resizeImageFile(
  file: File,
  opts: ResizeOptions = {},
  env: ResizeEnv = browserResizeEnv,
): Promise<File> {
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
export async function resizeOrOriginal(file: File, opts?: ResizeOptions, env?: ResizeEnv): Promise<File> {
  try {
    return await resizeImageFile(file, opts, env);
  } catch (e) {
    if (!isAcceptedType(file.type)) throw e;
    return file;
  }
}
