/** Image type detection by magic bytes (never trust the client-declared MIME type alone). */
import type { AllowedImageMime } from '../constants';

/** JPEG starts with FF D8 FF; PNG with 89 50 4E 47 0D 0A 1A 0A. */
export function sniffImageMime(buf: Buffer): AllowedImageMime | null {
  if (buf.length >= 3 && buf[0] === 0xff && buf[1] === 0xd8 && buf[2] === 0xff) return 'image/jpeg';
  const png = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
  if (buf.length >= png.length && png.every((b, i) => buf[i] === b)) return 'image/png';
  return null;
}

export function extensionFor(mime: AllowedImageMime): 'jpg' | 'png' {
  return mime === 'image/png' ? 'png' : 'jpg';
}

/** Normalise the declared MIME (browsers sometimes send image/jpg or image/pjpeg). */
export function normaliseDeclaredMime(m: string | undefined): string {
  const v = (m ?? '').toLowerCase().trim();
  if (v === 'image/jpg' || v === 'image/pjpeg') return 'image/jpeg';
  return v;
}
