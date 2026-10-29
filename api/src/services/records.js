/**
 * Reading rows from the database as plain objects (JSON columns parsed, dates kept as ISO strings).
 *
 * A "full screening" has the shape
 *   { id, patientId, pmaWeeks, camera, operatorId, date, summaryDecision, createdAt,
 *     patient: { id, babyCode, gaWeeks, bwGrams, createdAt, createdBy },
 *     operator: { id, email, name, role } | null,
 *     images: [{ id, screeningId, slot, eye, path, originalName, mime, sizeBytes, md5, createdAt, replacedAt,
 *                result: { id, imageId, vsi, probs, decision, reasons, evidence, quality, ood, bleeding,
 *                          severity, modelVersion, rawResponse, createdAt } | null }] }
 * where `images` holds only the current photos (not replaced by a retake), ordered by slot.
 */
import { parseJson, placeholders } from '../db.js';

export function toPatient(row) {
  return {
    id: row.id,
    babyCode: row.babyCode,
    gaWeeks: row.gaWeeks,
    bwGrams: row.bwGrams,
    createdAt: row.createdAt,
    createdBy: row.createdBy,
  };
}

export function toImage(row) {
  return {
    id: row.id,
    screeningId: row.screeningId,
    slot: row.slot,
    eye: row.eye,
    path: row.path,
    originalName: row.originalName,
    mime: row.mime,
    sizeBytes: row.sizeBytes,
    md5: row.md5,
    createdAt: row.createdAt,
    replacedAt: row.replacedAt,
  };
}

export function toResult(row) {
  return {
    id: row.id,
    imageId: row.imageId,
    vsi: row.vsi,
    probs: parseJson(row.probs, {}),
    decision: row.decision,
    reasons: parseJson(row.reasons, []),
    evidence: parseJson(row.evidence, {}),
    quality: parseJson(row.quality, {}),
    ood: parseJson(row.ood, {}),
    bleeding: parseJson(row.bleeding, {}),
    severity: parseJson(row.severity, {}),
    modelVersion: row.modelVersion,
    rawResponse: parseJson(row.rawResponse, {}),
    createdAt: row.createdAt,
  };
}

/** Rows of `<sql> (values...)` where `sql` ends with "IN"; [] for an empty list. */
function selectIn(db, sql, values) {
  if (values.length === 0) return [];
  return db.prepare(`${sql} (${placeholders(values.length)})`).all(...values);
}

const mapBy = (rows, key) => new Map(rows.map((r) => [r[key], r]));
const unique = (values) => [...new Set(values)];

/** Attach patient, operator and current images (with results) to screening rows, keeping their order. */
function assemble(db, rows) {
  if (rows.length === 0) return [];
  const ids = rows.map((s) => s.id);
  const patients = mapBy(selectIn(db, 'SELECT * FROM "Patient" WHERE id IN', unique(rows.map((s) => s.patientId))), 'id');
  const operators = mapBy(
    selectIn(db, 'SELECT id, email, name, role FROM "User" WHERE id IN', unique(rows.map((s) => s.operatorId))),
    'id',
  );
  const imageRows = db
    .prepare(
      `SELECT * FROM "Image" WHERE screeningId IN (${placeholders(ids.length)}) AND replacedAt IS NULL
       ORDER BY slot ASC, createdAt ASC, rowid ASC`,
    )
    .all(...ids);
  const results = mapBy(selectIn(db, 'SELECT * FROM "Result" WHERE imageId IN', imageRows.map((i) => i.id)), 'imageId');
  const imagesByScreening = new Map(ids.map((id) => [id, []]));
  for (const row of imageRows) {
    const result = results.get(row.id);
    imagesByScreening.get(row.screeningId).push({ ...toImage(row), result: result ? toResult(result) : null });
  }
  return rows.map((s) => {
    const op = operators.get(s.operatorId);
    return {
      id: s.id,
      patientId: s.patientId,
      pmaWeeks: s.pmaWeeks,
      camera: s.camera,
      operatorId: s.operatorId,
      date: s.date,
      summaryDecision: s.summaryDecision,
      createdAt: s.createdAt,
      patient: toPatient(patients.get(s.patientId)),
      operator: op ? { id: op.id, email: op.email, name: op.name, role: op.role } : null,
      images: imagesByScreening.get(s.id),
    };
  });
}

/**
 * Full screenings, newest first (visit date, then creation time).
 * `where` is an optional SQL condition on the Screening table with `?` placeholders for `params`.
 */
export function findScreenings(db, { where = '', params = [], limit, offset = 0 } = {}) {
  const sql =
    `SELECT * FROM "Screening" ${where ? `WHERE ${where}` : ''} ORDER BY date DESC, createdAt DESC, rowid DESC` +
    (limit ? ' LIMIT ?' : '') +
    (limit && offset ? ' OFFSET ?' : '');
  const rows = db.prepare(sql).all(...params, ...(limit ? [limit] : []), ...(limit && offset ? [offset] : []));
  return assemble(db, rows);
}

/** Number of screenings matching `where` (same arguments as findScreenings). */
export function countScreenings(db, { where = '', params = [] } = {}) {
  return db.prepare(`SELECT COUNT(*) AS n FROM "Screening" ${where ? `WHERE ${where}` : ''}`).get(...params).n;
}

/** One full screening, or null. */
export function findScreening(db, id) {
  return findScreenings(db, { where: 'id = ?', params: [id] })[0] ?? null;
}

/** One patient, or null. */
export function findPatient(db, id) {
  const row = db.prepare('SELECT * FROM "Patient" WHERE id = ?').get(id);
  return row ? toPatient(row) : null;
}
