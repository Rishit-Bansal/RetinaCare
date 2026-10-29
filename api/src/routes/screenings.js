/**
 * Screenings:
 * - POST /api/screenings (multipart: patientId, pmaWeeks?, camera?, date?, eyes (JSON array aligned with
 *   the files), images: 1-4 JPEG/PNG <= 10 MB) -> ML analysis per image -> Screening + Image + Result rows.
 * - GET  /api/screenings/:id
 * - GET  /api/screenings?limit=&offset=&patientId=&query=&decision=&from=&to=
 *        history list with filters (query = part of the baby code, decision = summary decision code,
 *        from / to = visit days yyyy-mm-dd (UTC, inclusive) or ISO instants (to exclusive)); the reply includes `total`
 * - POST /api/screenings/:id/images (multipart: image, eye?) add one photo to a screening session
 * - POST /api/screenings/:id/images/:imageId/retake (multipart: image, eye?) one-tap retake
 * - GET  /api/screenings/:id/report.pdf[?inline=1]
 */
import { Router } from 'express';
import { currentUser, requireRole } from '../auth.js';
import { DECISION_CODES, MAX_IMAGES_PER_SCREENING, MIN_IMAGES_PER_SCREENING, SCREENING_ROLES } from '../constants.js';
import { badRequest, HttpError, notFound } from '../errors.js';
import { clientIp, writeAudit } from '../services/audit.js';
import { countScreenings, findScreening, findScreenings } from '../services/records.js';
import { renderScreeningReport } from '../services/report.js';
import { addImage, createScreening, retakeImage, safeOriginalName } from '../services/screenings.js';
import { resultEnvelope, screeningModelVersions, serializeScreening } from '../services/serialize.js';
import { screeningUpload, singleImageUpload, verifiedMime } from '../upload.js';
import {
  anything,
  FieldError,
  limitQuery,
  normaliseEye,
  offsetQuery,
  optionalDayOrInstant,
  optionalCode,
  optionalDate,
  optionalNumber,
  parseEyes,
  parseId,
  string,
  validate,
} from '../validation.js';

const createFields = {
  patientId: string({
    min: 1,
    max: 64,
    typeMessage: 'patientId is required',
    minMessage: 'patientId is required',
  }),
  pmaWeeks: optionalNumber(22, 70, 'pmaWeeks'),
  camera: optionalCode,
  date: optionalDate,
  eyes: anything,
};

const listFields = {
  limit: limitQuery(20, 100),
  offset: offsetQuery,
  patientId: string({ optional: true, min: 1, max: 64 }),
  query: string({ optional: true, max: 64 }),
  decision: (v) => {
    if (v === undefined || v === '') return undefined;
    if (!DECISION_CODES.includes(v)) throw new FieldError(`decision must be one of ${DECISION_CODES.join(', ')}`);
    return v;
  },
  from: optionalDayOrInstant,
  to: optionalDayOrInstant,
};

/** SQL condition + parameters for the history filters (Screening table). */
function listWhere(q) {
  const parts = [];
  const params = [];
  if (q.patientId) {
    parts.push('patientId = ?');
    params.push(q.patientId);
  }
  if (q.query && q.query.trim()) {
    // Same matching as the patient search: case-insensitive, "%" / "_" wildcards, "\" escapes.
    parts.push(`patientId IN (SELECT id FROM "Patient" WHERE babyCode LIKE ? ESCAPE '\\')`);
    params.push(`%${q.query.trim()}%`);
  }
  if (q.decision) {
    parts.push('summaryDecision = ?');
    params.push(q.decision);
  }
  // A day is a UTC day (inclusive); an instant is exact, with `to` exclusive (the web app sends local midnights).
  if (q.from) {
    parts.push('date >= ?');
    params.push(q.from.instant ?? `${q.from.day}T00:00:00.000Z`);
  }
  if (q.to) {
    const end = q.to.instant ?? new Date(Date.parse(`${q.to.day}T00:00:00.000Z`) + 24 * 3600 * 1000).toISOString();
    parts.push('date < ?');
    params.push(end);
  }
  return { where: parts.join(' AND '), params };
}

/** Safe file name for the PDF download (ASCII only). */
function reportFileName(babyCode, isoDate) {
  const code = babyCode.replace(/[^A-Za-z0-9._-]+/g, '_').slice(0, 60) || 'baby';
  return `rop-report-${code}-${isoDate.slice(0, 10)}.pdf`;
}

export function screeningsRouter(deps) {
  const { db, storage, ml, logger } = deps;
  const router = Router();

  router.post('/', requireRole(...SCREENING_ROLES), screeningUpload, async (req, res) => {
    const user = currentUser(res);
    const files = req.files ?? [];
    if (files.length < MIN_IMAGES_PER_SCREENING || files.length > MAX_IMAGES_PER_SCREENING) {
      throw new HttpError(400, 'IMAGE_COUNT', 'Upload between 1 and 4 images per screening.');
    }
    const body = validate(req.body, createFields);
    const eyes = parseEyes(body.eyes, files.length);
    const images = files.map((f, i) => ({
      buffer: f.buffer,
      originalName: safeOriginalName(f.originalname, `photo-${i + 1}`),
      mime: verifiedMime(f),
      eye: eyes[i],
    }));
    const screening = await createScreening(
      { db, storage, ml, logger },
      { patientId: body.patientId, pmaWeeks: body.pmaWeeks, camera: body.camera, operatorId: user.id, date: body.date },
      images,
    );
    writeAudit(db, logger, {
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

  router.get('/', (req, res) => {
    const q = validate(req.query, listFields);
    const filter = listWhere(q);
    const screenings = findScreenings(db, { ...filter, limit: q.limit, offset: q.offset });
    res.json({
      screenings: screenings.map(serializeScreening),
      total: countScreenings(db, filter),
      offset: q.offset,
      ...resultEnvelope(screenings.flatMap(screeningModelVersions)),
    });
  });

  router.get('/:id', (req, res) => {
    const screening = findScreening(db, parseId(req.params.id));
    if (!screening) throw notFound('Screening');
    res.json({ screening: serializeScreening(screening), ...resultEnvelope(screeningModelVersions(screening)) });
  });

  router.post('/:id/images', requireRole(...SCREENING_ROLES), singleImageUpload, async (req, res) => {
    const user = currentUser(res);
    const screeningId = parseId(req.params.id);
    const file = req.file;
    if (!file) throw new HttpError(400, 'IMAGE_REQUIRED', 'Attach the photo in the "image" field.');
    const eye = normaliseEye(req.body?.eye);
    if (!eye) throw badRequest('"eye" must be OD, OS or unknown.');
    const outcome = await addImage({ db, storage, ml, logger }, screeningId, {
      buffer: file.buffer,
      originalName: safeOriginalName(file.originalname, 'photo'),
      mime: verifiedMime(file),
      eye,
    });
    const newImage = outcome.screening.images.find((i) => i.id === outcome.newImageId);
    writeAudit(db, logger, {
      userId: user.id,
      action: 'screening.add_image',
      entity: 'Image',
      entityId: outcome.newImageId,
      meta: {
        screeningId,
        eye,
        md5: newImage?.md5 ?? null,
        decision: newImage?.result?.decision ?? null,
        summaryDecision: outcome.screening.summaryDecision,
        modelVersion: newImage?.result?.modelVersion ?? null,
      },
      ip: clientIp(req),
    });
    res.status(201).json({
      screening: serializeScreening(outcome.screening),
      newImageId: outcome.newImageId,
      ...resultEnvelope(screeningModelVersions(outcome.screening)),
    });
  });

  router.post('/:id/images/:imageId/retake', requireRole(...SCREENING_ROLES), singleImageUpload, async (req, res) => {
    const user = currentUser(res);
    const screeningId = parseId(req.params.id);
    const imageId = parseId(req.params.imageId);
    const file = req.file;
    if (!file) throw new HttpError(400, 'IMAGE_REQUIRED', 'Attach the new photo in the "image" field.');
    const rawEye = req.body?.eye;
    let eye;
    if (rawEye !== undefined && rawEye !== '') {
      eye = normaliseEye(rawEye);
      if (!eye) throw badRequest('"eye" must be OD, OS or unknown.');
    }
    const outcome = await retakeImage({ db, storage, ml, logger }, screeningId, imageId, {
      buffer: file.buffer,
      originalName: safeOriginalName(file.originalname, 'retake'),
      mime: verifiedMime(file),
      eye,
    });
    const newImage = outcome.screening.images.find((i) => i.id === outcome.newImageId);
    writeAudit(db, logger, {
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
    const screening = findScreening(db, parseId(req.params.id));
    if (!screening) throw notFound('Screening');
    const pdf = await renderScreeningReport([screening], storage);
    writeAudit(db, logger, {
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
