/**
 * Authenticated image streaming:
 * - GET /api/images/:imageId                     the stored original photo
 * - GET /api/images/:imageId/overlays/:kind      overlay PNG (vessels | ridge | gradcam) saved from the ML response
 */
import { Router } from 'express';
import { OVERLAY_KINDS } from '../constants.js';
import { parseJson } from '../db.js';
import { HttpError, notFound } from '../errors.js';
import { overlayKeys } from '../services/serialize.js';
import { parseId } from '../validation.js';

function mimeForKey(key) {
  return key.toLowerCase().endsWith('.png') ? 'image/png' : 'image/jpeg';
}

async function streamKey(storage, key, mime, res) {
  const { stream, size } = await storage.stream(key);
  res.setHeader('Content-Type', mime);
  res.setHeader('Content-Length', String(size));
  // Stored objects never change (a retake creates a new image id), so private caching is safe.
  res.setHeader('Cache-Control', 'private, max-age=86400, immutable');
  await new Promise((resolve, reject) => {
    stream.once('error', (err) => {
      if (!res.headersSent) reject(err);
      else {
        res.destroy(err);
        resolve();
      }
    });
    res.once('close', () => {
      stream.destroy();
      resolve();
    });
    stream.pipe(res);
  });
}

export function imagesRouter(deps) {
  const { db, storage } = deps;
  const router = Router();

  router.get('/:imageId', async (req, res) => {
    const image = db.prepare('SELECT path, mime FROM "Image" WHERE id = ?').get(parseId(req.params.imageId));
    if (!image) throw notFound('Image');
    await streamKey(storage, image.path, image.mime, res);
  });

  router.get('/:imageId/overlays/:kind', async (req, res) => {
    const { kind } = req.params;
    if (!OVERLAY_KINDS.includes(kind)) throw new HttpError(404, 'NOT_FOUND', `Unknown overlay "${kind}".`);
    const result = db.prepare('SELECT evidence FROM "Result" WHERE imageId = ?').get(parseId(req.params.imageId));
    if (!result) throw notFound('Image result');
    const key = overlayKeys(parseJson(result.evidence, {}))[kind];
    if (!key) throw new HttpError(404, 'NOT_FOUND', `No ${kind} overlay is stored for this image.`);
    await streamKey(storage, key, mimeForKey(key), res);
  });

  return router;
}
