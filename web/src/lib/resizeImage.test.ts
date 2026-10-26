import { describe, expect, it, vi } from 'vitest';
import {
  computeTargetSize,
  DEFAULT_JPEG_QUALITY,
  resizeImageFile,
  resizeOrOriginal,
  type DecodedImage,
  type ResizeEnv,
} from './resizeImage';

function fakeEnv(width: number, height: number) {
  const close = vi.fn();
  const decode = vi.fn(async (): Promise<DecodedImage> => ({ width, height, source: {} as CanvasImageSource, close }));
  const encode = vi.fn(async (_img: DecodedImage, target: { width: number; height: number }, type: string) =>
    new Blob([`${target.width}x${target.height}`], { type }),
  );
  const env: ResizeEnv = { decode, encode };
  return { env, decode, encode, close };
}

describe('computeTargetSize (longest side <= max, aspect kept, never upscales)', () => {
  it.each([
    // scale = min(1, 1600 / 4000) = 0.4 -> 4000*0.4 = 1600, 3000*0.4 = 1200
    [4000, 3000, 1600, { width: 1600, height: 1200 }],
    // scale = 1600 / 3000 = 0.53333 -> 1000*0.5333 = 533.33 -> 533, 3000 -> 1600
    [1000, 3000, 1600, { width: 533, height: 1600 }],
    // already small: scale = 1
    [800, 600, 1600, { width: 800, height: 600 }],
    // exactly the limit: scale = 1
    [1600, 900, 1600, { width: 1600, height: 900 }],
    // tiny side never rounds to 0: 1601x1 -> scale 0.99938 -> 1600 x round(0.99938)=1
    [1601, 1, 1600, { width: 1600, height: 1 }],
  ])('%ix%i with max %i', (w, h, max, expected) => {
    expect(computeTargetSize(w, h, max)).toEqual(expected);
  });

  it('rejects empty images', () => {
    expect(() => computeTargetSize(0, 100)).toThrow();
  });
});

describe('resizeImageFile', () => {
  it('re-encodes a large JPEG as JPEG at quality 0.92 and keeps the name', async () => {
    const { env, encode, close } = fakeEnv(4000, 3000);
    const file = new File(['x'], 'fundus.jpg', { type: 'image/jpeg', lastModified: 123 });
    const out = await resizeImageFile(file, {}, env);
    expect(encode).toHaveBeenCalledWith(expect.anything(), { width: 1600, height: 1200 }, 'image/jpeg', DEFAULT_JPEG_QUALITY);
    expect(DEFAULT_JPEG_QUALITY).toBe(0.92);
    expect(out.name).toBe('fundus.jpg');
    expect(out.type).toBe('image/jpeg');
    expect(out.size).toBe('1600x1200'.length); // the fake encoder's output was used
    expect(close).toHaveBeenCalled();
  });

  it('keeps PNG as PNG (lossless: no quality argument)', async () => {
    const { env, encode } = fakeEnv(3200, 3200);
    const out = await resizeImageFile(new File(['x'], 'eye.png', { type: 'image/png' }), {}, env);
    expect(encode).toHaveBeenCalledWith(expect.anything(), { width: 1600, height: 1600 }, 'image/png', undefined);
    expect(out.type).toBe('image/png');
  });

  it('returns the original file untouched when it is already small enough', async () => {
    const { env, encode } = fakeEnv(1200, 900);
    const file = new File(['x'], 'small.jpg', { type: 'image/jpeg' });
    expect(await resizeImageFile(file, {}, env)).toBe(file);
    expect(encode).not.toHaveBeenCalled();
  });

  it('honours a custom max side', async () => {
    const { env, encode } = fakeEnv(1000, 500);
    await resizeImageFile(new File(['x'], 'a.jpg', { type: 'image/jpeg' }), { maxSide: 500 }, env);
    // scale = 500 / 1000 = 0.5 -> 500 x 250
    expect(encode).toHaveBeenCalledWith(expect.anything(), { width: 500, height: 250 }, 'image/jpeg', 0.92);
  });

  it('rejects other file types', async () => {
    const { env } = fakeEnv(10, 10);
    await expect(resizeImageFile(new File(['x'], 'a.gif', { type: 'image/gif' }), {}, env)).rejects.toThrow(/JPEG or PNG/);
  });

  it('resizeOrOriginal falls back to the original file when decoding fails', async () => {
    const env: ResizeEnv = {
      decode: async () => {
        throw new Error('decode failed');
      },
      encode: async () => new Blob(),
    };
    const file = new File(['x'], 'odd.jpg', { type: 'image/jpeg' });
    expect(await resizeOrOriginal(file, {}, env)).toBe(file);
  });
});
