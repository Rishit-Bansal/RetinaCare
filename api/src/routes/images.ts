/**
 * Authenticated image streaming:
 * - GET /api/images/:imageId                     the stored original photo
 * - GET /api/images/:imageId/overlays/:kind      overlay PNG (vessels | ridge | gradcam) saved from the ML response
 */
import type { Response } from 'express';
import { Router } from 'express';
import { z } from 'zod';
import { OVERLAY_KINDS } from '../constants';
import type { AppDeps } from '../deps';
import { HttpError, notFound } from '../errors';
import { overlayKeys } from '../services/serialize';
import type { Storage } from '../storage';
import { idParam } from '../validation';

const KindParam = z.enum(OVERLAY_KINDS);

function mimeForKey(key: string): string {
  return key.toLowerCase().endsWith('.png') ? 'image/png' : 'image/jpeg';
}

async function streamKey(storage: Storage, key: string, mime: string, res: Response): Promise<void> {
  const { stream, size } = await storage.stream(key);
  res.setHeader('Content-Type', mime);
  res.setHeader('Content-Length', String(size));
  // Stored objects never change (a retake creates a new image id), so private caching is safe.
  res.setHeader('Cache-Control', 'private, max-age=86400, immutable');
  await new Promise<void>((resolve, reject) => {
    stream.once('error', (err) => {
      if (!res.headersSent) reject(err);
      else {
        res.destroy(err);
        resolve();
      }
    });
    res.once('close', () => {
      (stream as { destroy?: () => void }).destroy?.();
      resolve();
    });
    stream.pipe(res);
  });
}

export function imagesRouter(deps: AppDeps): Router {
  const { prisma, storage } = deps;
  const router = Router();

  router.get('/:imageId', async (req, res) => {
    const image = await prisma.image.findUnique({
      where: { id: idParam.parse(req.params.imageId) },
      select: { path: true, mime: true },
    });
    if (!image) throw notFound('Image');
    await streamKey(storage, image.path, image.mime, res);
  });

  router.get('/:imageId/overlays/:kind', async (req, res) => {
    const kind = KindParam.safeParse(req.params.kind);
    if (!kind.success) throw new HttpError(404, 'NOT_FOUND', `Unknown overlay "${req.params.kind}".`);
    const result = await prisma.result.findUnique({
      where: { imageId: idParam.parse(req.params.imageId) },
      select: { evidence: true },
    });
    if (!result) throw notFound('Image result');
    const key = overlayKeys(result.evidence)[kind.data];
    if (!key) throw new HttpError(404, 'NOT_FOUND', `No ${kind.data} overlay is stored for this image.`);
    await streamKey(storage, key, mimeForKey(key), res);
  });

  return router;
}
