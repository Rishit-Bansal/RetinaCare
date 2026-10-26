/**
 * Screenings:
 * - POST /api/screenings (multipart: patientId, pmaWeeks?, camera?, date?, eyes (JSON array aligned with
 *   the files), images: 1-4 JPEG/PNG <= 10 MB) -> ML analysis per image -> Screening + Image + Result rows.
 * - GET  /api/screenings?limit=&patientId=      recent screenings, newest first
 * - GET  /api/screenings/:id
 * - POST /api/screenings/:id/images/:imageId/retake (multipart: image, eye?) one-tap retake
 * - GET  /api/screenings/:id/report.pdf[?inline=1]
 */
import type { Prisma } from '@prisma/client';
import { Router } from 'express';
import { z } from 'zod';
import { currentUser, requireRole } from '../auth';
import { MAX_IMAGES_PER_SCREENING, MIN_IMAGES_PER_SCREENING, SCREENING_ROLES } from '../constants';
import type { AppDeps } from '../deps';
import { badRequest, HttpError, notFound } from '../errors';
import { clientIp, writeAudit } from '../services/audit';
import { renderScreeningReport } from '../services/report';
import { createScreening, loadScreening, retakeImage, safeOriginalName, type NewImage } from '../services/screenings';
import { resultEnvelope, screeningInclude, screeningModelVersions, serializeScreening } from '../services/serialize';
import { screeningUpload, singleImageUpload, verifiedMime } from '../upload';
import { idParam, limitQuery, normaliseEye, optionalCode, optionalDate, optionalNumber, parseEyes } from '../validation';

const CreateScreeningBody = z.object({
  patientId: z.string({ error: 'patientId is required' }).trim().min(1, 'patientId is required').max(64),
  pmaWeeks: optionalNumber(22, 70, 'pmaWeeks'),
  camera: optionalCode,
  date: optionalDate,
  eyes: z.unknown().optional(),
});

const RetakeBody = z.object({ eye: z.unknown().optional() });

const ListQuery = z.object({
  limit: limitQuery(20, 100),
  patientId: z.string().trim().min(1).max(64).optional(),
});

/** Safe file name for the PDF download (ASCII only). */
function reportFileName(babyCode: string, date: Date): string {
  const code = babyCode.replace(/[^A-Za-z0-9._-]+/g, '_').slice(0, 60) || 'baby';
  return `rop-report-${code}-${date.toISOString().slice(0, 10)}.pdf`;
}

export function screeningsRouter(deps: AppDeps): Router {
  const { prisma, storage, logger } = deps;
  const router = Router();

  router.post('/', requireRole(...SCREENING_ROLES), screeningUpload, async (req, res) => {
    const user = currentUser(res);
    const files = (req.files as Express.Multer.File[] | undefined) ?? [];
    if (files.length < MIN_IMAGES_PER_SCREENING || files.length > MAX_IMAGES_PER_SCREENING) {
      throw new HttpError(400, 'IMAGE_COUNT', 'Upload between 1 and 4 images per screening.');
    }
    const body = CreateScreeningBody.parse(req.body ?? {});
    const eyes = parseEyes(body.eyes, files.length);
    const images: NewImage[] = files.map((f, i) => ({
      buffer: f.buffer,
      originalName: safeOriginalName(f.originalname, `photo-${i + 1}`),
      mime: verifiedMime(f),
      eye: eyes[i]!,
    }));
    const screening = await createScreening(
      { prisma, storage, ml: deps.ml, logger },
      { patientId: body.patientId, pmaWeeks: body.pmaWeeks, camera: body.camera, operatorId: user.id, date: body.date },
      images,
    );
    await writeAudit(prisma, logger, {
      userId: user.id,
      action: 'screening.create',
      entity: 'Screening',
      entityId: screening.id,
      meta: {
        patientId: screening.patientId,
        images: screening.images.map((i) => ({ id: i.id, eye: i.eye, md5: i.md5, decision: i.result?.decision ?? null })),
        summaryDecision: screening.summaryDecision,
        modelVersion: screeningModelVersions(screening)[0] ?? null,
      },
      ip: clientIp(req),
    });
    res.status(201).json({ screening: serializeScreening(screening), ...resultEnvelope(screeningModelVersions(screening)) });
  });

  router.get('/', async (req, res) => {
    const q = ListQuery.parse(req.query);
    const where: Prisma.ScreeningWhereInput = q.patientId ? { patientId: q.patientId } : {};
    const screenings = await prisma.screening.findMany({
      where,
      orderBy: [{ date: 'desc' }, { createdAt: 'desc' }],
      take: q.limit,
      include: screeningInclude,
    });
    res.json({
      screenings: screenings.map(serializeScreening),
      ...resultEnvelope(screenings.flatMap(screeningModelVersions)),
    });
  });

  router.get('/:id', async (req, res) => {
    const screening = await loadScreening(prisma, idParam.parse(req.params.id));
    if (!screening) throw notFound('Screening');
    res.json({ screening: serializeScreening(screening), ...resultEnvelope(screeningModelVersions(screening)) });
  });

  router.post('/:id/images/:imageId/retake', requireRole(...SCREENING_ROLES), singleImageUpload, async (req, res) => {
    const user = currentUser(res);
    const screeningId = idParam.parse(req.params.id);
    const imageId = idParam.parse(req.params.imageId);
    const file = req.file;
    if (!file) throw new HttpError(400, 'IMAGE_REQUIRED', 'Attach the new photo in the "image" field.');
    const body = RetakeBody.parse(req.body ?? {});
    let eye: NewImage['eye'] | undefined;
    if (body.eye !== undefined && body.eye !== '') {
      const parsed = normaliseEye(body.eye);
      if (!parsed) throw badRequest('"eye" must be OD, OS or unknown.');
      eye = parsed;
    }
    const outcome = await retakeImage({ prisma, storage, ml: deps.ml, logger }, screeningId, imageId, {
      buffer: file.buffer,
      originalName: safeOriginalName(file.originalname, 'retake'),
      mime: verifiedMime(file),
      eye,
    });
    const newImage = outcome.screening.images.find((i) => i.id === outcome.newImageId);
    await writeAudit(prisma, logger, {
      userId: user.id,
      action: 'screening.retake',
      entity: 'Image',
      entityId: outcome.newImageId,
      meta: {
        screeningId,
        replacedImageId: outcome.replacedImageId,
        newImageId: outcome.newImageId,
        decision: newImage?.result?.decision ?? null,
        summaryDecision: outcome.screening.summaryDecision,
      },
      ip: clientIp(req),
    });
    res.json({
      screening: serializeScreening(outcome.screening),
      replacedImageId: outcome.replacedImageId,
      newImageId: outcome.newImageId,
      ...resultEnvelope(screeningModelVersions(outcome.screening)),
    });
  });

  router.get('/:id/report.pdf', async (req, res) => {
    const user = currentUser(res);
    const screening = await loadScreening(prisma, idParam.parse(req.params.id));
    if (!screening) throw notFound('Screening');
    const pdf = await renderScreeningReport([screening], storage);
    await writeAudit(prisma, logger, {
      userId: user.id,
      action: 'report.download',
      entity: 'Screening',
      entityId: screening.id,
      meta: { bytes: pdf.length, modelVersion: screeningModelVersions(screening)[0] ?? null },
      ip: clientIp(req),
    });
    const env = resultEnvelope(screeningModelVersions(screening));
    res.setHeader('Content-Type', 'application/pdf');
    // ?inline=1 lets the web app preview the PDF in the browser; the default is a download.
    const disposition = req.query.inline === '1' || req.query.inline === 'true' ? 'inline' : 'attachment';
    res.setHeader('Content-Disposition', `${disposition}; filename="${reportFileName(screening.patient.babyCode, screening.date)}"`);
    res.setHeader('Cache-Control', 'private, no-store');
    res.setHeader('X-Disclaimer', env.disclaimer);
    res.setHeader('X-Model-Version', env.modelVersion ?? 'n/a');
    if (env.demoMode) res.setHeader('X-Demo-Mode', 'true');
    res.send(pdf);
  });

  return router;
}
