/**
 * Patients (babies): GET /api/patients?query=&limit=, POST /api/patients, GET /api/patients/:id.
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
import { limitQuery, optionalNumber, parseId, string, validate } from '../validation.js';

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
};

export function patientsRouter(deps) {
  const { db, logger } = deps;
  const router = Router();

  router.get('/', (req, res) => {
    const q = validate(req.query, listFields);
    // Same matching as the former PostgreSQL ILIKE search: case-insensitive (ASCII; baby codes are ASCII),
    // "%" and "_" act as wildcards and "\" escapes the next character.
    const where = q.query ? `WHERE babyCode LIKE ? ESCAPE '\\'` : '';
    const params = q.query ? [`%${q.query}%`] : [];
    const patients = db
      .prepare(`SELECT * FROM "Patient" ${where} ORDER BY createdAt DESC, rowid DESC LIMIT ?`)
      .all(...params, q.limit)
      .map((row) => ({
        ...toPatient(row),
        latest: findScreenings(db, { where: 'patientId = ?', params: [row.id], limit: 1 })[0] ?? null,
      }));
    // Most recently screened first; babies never screened keep their registration order at the end.
    const latestTime = (p) => (p.latest ? Date.parse(p.latest.date) : -Infinity);
    const sorted = [...patients].sort((a, b) => latestTime(b) - latestTime(a));
    const versions = sorted.flatMap((p) => (p.latest ? screeningModelVersions(p.latest) : []));
    res.json({
      patients: sorted.map((p) => ({
        ...serializePatient(p),
        latestScreening: p.latest ? serializeScreening(p.latest) : null,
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
    res.status(201).json({ patient: { ...serializePatient(patient), latestScreening: null } });
  });

  router.get('/:id', (req, res) => {
    const patient = findPatient(db, parseId(req.params.id));
    if (!patient) throw notFound('Patient');
    const screenings = findScreenings(db, { where: 'patientId = ?', params: [patient.id] });
    res.json({
      patient: {
        ...serializePatient(patient),
        latestScreening: screenings[0] ? serializeScreening(screenings[0]) : null,
      },
      screenings: screenings.map(serializeScreening),
      vsiTrend: vsiTrend(screenings),
      ...resultEnvelope(screenings.flatMap(screeningModelVersions)),
    });
  });

  return router;
}
