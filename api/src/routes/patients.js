/**
 * Patients (babies): GET /api/patients?query=&limit=&offset= (most recently screened first, with `total`),
 * POST /api/patients, GET /api/patients/:id.
 * Patient objects carry `screeningCount` and `imageCount` (current photos) for the registry.
 * Responses that carry results include the disclaimer and model version (resultEnvelope).
 */
import { Router } from 'express';
import { currentUser } from '../auth.js';
import { newId, nowIso } from '../db.js';
import { HttpError, notFound } from '../errors.js';
import { clientIp, writeAudit } from '../services/audit.js';
import { findPatient, findScreenings, toPatient } from '../services/records.js';
import {
  resultEnvelope,
  screeningModelVersions,
  serializePatient,
  serializeScreening,
  vsiTrend,
} from '../services/serialize.js';
import { limitQuery, offsetQuery, optionalNumber, parseId, string, validate } from '../validation.js';

const createFields = {
  babyCode: string({
    min: 1,
    max: 64,
    pattern: /^[A-Za-z0-9][A-Za-z0-9 ._/-]*$/,
    typeMessage: 'babyCode is required',
    minMessage: 'babyCode is required',
    maxMessage: 'babyCode must be at most 64 characters',
    patternMessage: 'babyCode may contain letters, digits, spaces and . _ / -',
  }),
  gaWeeks: optionalNumber(20, 45, 'gaWeeks'),
  bwGrams: optionalNumber(200, 7000, 'bwGrams'),
};

const listFields = {
  query: string({ optional: true, max: 64 }),
  limit: limitQuery(50, 200),
  offset: offsetQuery,
};

/** Number of screenings and of current photos (not replaced by a retake) for one baby. */
function patientCounts(db, patientId) {
  const screenings = db.prepare('SELECT COUNT(*) AS n FROM "Screening" WHERE patientId = ?').get(patientId).n;
  const images = db
    .prepare(
      `SELECT COUNT(*) AS n FROM "Image" i JOIN "Screening" s ON s.id = i.screeningId
       WHERE s.patientId = ? AND i.replacedAt IS NULL`,
    )
    .get(patientId).n;
  return { screenings, images };
}

export function patientsRouter(deps) {
  const { db, logger } = deps;
  const router = Router();

  router.get('/', (req, res) => {
    const q = validate(req.query, listFields);
    // Same matching as the former PostgreSQL ILIKE search: case-insensitive (ASCII; baby codes are ASCII),
    // "%" and "_" act as wildcards and "\" escapes the next character.
    const where = q.query ? `WHERE p.babyCode LIKE ? ESCAPE '\\'` : '';
    const params = q.query ? [`%${q.query}%`] : [];
    // Most recently screened first (ordered and paged in SQL, so the order holds across every baby, not only a page);
    // babies never screened follow, newest registration first.
    const sorted = db
      .prepare(
        `SELECT p.*, (SELECT MAX(s.date) FROM "Screening" s WHERE s.patientId = p.id) AS lastDate
         FROM "Patient" p ${where}
         ORDER BY lastDate IS NULL, lastDate DESC, p.createdAt DESC, p.rowid DESC
         LIMIT ? OFFSET ?`,
      )
      .all(...params, q.limit, q.offset)
      .map((row) => ({
        ...toPatient(row),
        latest: findScreenings(db, { where: 'patientId = ?', params: [row.id], limit: 1 })[0] ?? null,
        counts: patientCounts(db, row.id),
      }));
    const total = db.prepare(`SELECT COUNT(*) AS n FROM "Patient" p ${where}`).get(...params).n;
    const versions = sorted.flatMap((p) => (p.latest ? screeningModelVersions(p.latest) : []));
    res.json({
      total,
      offset: q.offset,
      patients: sorted.map((p) => ({
        ...serializePatient(p),
        latestScreening: p.latest ? serializeScreening(p.latest) : null,
        screeningCount: p.counts.screenings,
        imageCount: p.counts.images,
      })),
      ...resultEnvelope(versions),
    });
  });

  router.post('/', (req, res) => {
    const user = currentUser(res);
    const body = validate(req.body, createFields);
    const existing = db.prepare('SELECT id FROM "Patient" WHERE babyCode = ?').get(body.babyCode);
    if (existing) throw new HttpError(409, 'BABY_CODE_EXISTS', `A baby with code "${body.babyCode}" is already registered.`);
    const id = newId();
    db.prepare('INSERT INTO "Patient" (id, babyCode, gaWeeks, bwGrams, createdAt, createdBy) VALUES (?, ?, ?, ?, ?, ?)').run(
      id,
      body.babyCode,
      body.gaWeeks ?? null,
      body.bwGrams ?? null,
      nowIso(),
      user.id,
    );
    const patient = findPatient(db, id);
    writeAudit(db, logger, {
      userId: user.id,
      action: 'patient.create',
      entity: 'Patient',
      entityId: patient.id,
      meta: { babyCode: patient.babyCode },
      ip: clientIp(req),
    });
    res.status(201).json({ patient: { ...serializePatient(patient), latestScreening: null, screeningCount: 0, imageCount: 0 } });
  });

  router.get('/:id', (req, res) => {
    const patient = findPatient(db, parseId(req.params.id));
    if (!patient) throw notFound('Patient');
    const screenings = findScreenings(db, { where: 'patientId = ?', params: [patient.id] });
    res.json({
      patient: {
        ...serializePatient(patient),
        latestScreening: screenings[0] ? serializeScreening(screenings[0]) : null,
        screeningCount: screenings.length,
        imageCount: screenings.reduce((n, s) => n + s.images.length, 0),
      },
      screenings: screenings.map(serializeScreening),
      vsiTrend: vsiTrend(screenings),
      ...resultEnvelope(screenings.flatMap(screeningModelVersions)),
    });
  });

  return router;
}
