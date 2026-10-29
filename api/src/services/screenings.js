/**
 * Screening workflow: analyse each photo with the ML service, store originals and overlay PNGs via the
 * storage module, and persist Screening + Image + Result rows atomically.
 *
 * Guarantees "no partial garbage": all ML calls happen before anything is written; files are written
 * before the single DB transaction and removed again if the transaction fails.
 *
 * deps = { db, storage, ml, logger }
 * NewImage = { buffer, originalName, mime ('image/jpeg' | 'image/png'), eye ('OD' | 'OS' | 'UNKNOWN') }
 */
import crypto from 'node:crypto';
import { MAX_IMAGES_PER_SCREENING, MAX_IMAGES_PER_SESSION, MIN_IMAGES_PER_SCREENING, OVERLAY_KINDS } from '../constants.js';
import { newId, nowIso, toJson, transaction } from '../db.js';
import { HttpError, notFound } from '../errors.js';
import { summaryDecision } from './decision.js';
import { extensionFor, sniffImageMime } from './mime.js';
import { findPatient, findScreening, toImage } from './records.js';

export function md5Hex(buf) {
  return crypto.createHash('md5').update(buf).digest('hex');
}

/** Decode a base64 overlay (optionally a data: URL). Returns `{ data, mime }`, or null for empty or non-image payloads. */
export function decodeOverlay(b64) {
  if (typeof b64 !== 'string') return null;
  const clean = b64.replace(/^data:image\/[a-z]+;base64,/i, '').trim();
  if (!clean) return null;
  const data = Buffer.from(clean, 'base64');
  const mime = sniffImageMime(data);
  return mime ? { data, mime } : null;
}

/** Safe display name for an uploaded file (no paths, bounded length). */
export function safeOriginalName(name, fallback) {
  const base = (name ?? '').split(/[\\/]/).pop() ?? '';
  // eslint-disable-next-line no-control-regex
  const cleaned = base.replace(/[\u0000-\u001f\u007f]/g, '').trim().slice(0, 200);
  return cleaned || fallback;
}

/** Ids, storage keys and decoded overlays for one analysed photo. */
function prepareImage(screeningId, slot, img, analysis) {
  const id = newId();
  const dir = `screenings/${screeningId}/${id}`;
  const overlays = {};
  for (const kind of OVERLAY_KINDS) {
    const decoded = decodeOverlay(analysis.evidence.overlays[`${kind}_png`]);
    overlays[kind] = decoded
      ? { key: `${dir}/overlay-${kind}.${extensionFor(decoded.mime)}`, data: decoded.data, mime: decoded.mime }
      : null;
  }
  return {
    id,
    slot,
    eye: img.eye,
    buffer: img.buffer,
    originalName: img.originalName,
    mime: img.mime,
    md5: md5Hex(img.buffer),
    originalKey: `${dir}/original.${extensionFor(img.mime)}`,
    overlays,
    analysis,
  };
}

async function removeFiles(storage, keys) {
  await Promise.allSettled(keys.map((k) => storage.delete(k)));
}

/** Write originals and overlays; on failure remove whatever was written and rethrow. */
async function writeFiles(storage, prepared) {
  const written = [];
  try {
    for (const p of prepared) {
      await storage.put(p.originalKey, p.buffer, p.mime);
      written.push(p.originalKey);
      for (const kind of OVERLAY_KINDS) {
        const o = p.overlays[kind];
        if (!o) continue;
        await storage.put(o.key, o.data, o.mime);
        written.push(o.key);
      }
    }
    return written;
  } catch (err) {
    await removeFiles(storage, written);
    throw err;
  }
}

/** Insert the Image row and its Result row. Overlay base64 is replaced by storage keys everywhere. */
function insertImageWithResult(db, screeningId, p, now) {
  const a = p.analysis;
  const overlayKeys = {};
  const rawOverlays = {};
  for (const kind of OVERLAY_KINDS) {
    overlayKeys[kind] = p.overlays[kind]?.key ?? null;
    rawOverlays[`${kind}_png`] = p.overlays[kind] ? `storage:${p.overlays[kind].key}` : null;
  }
  const { overlays: _omit, ...evidenceRest } = a.evidence;
  const raw = { ...a, evidence: { ...a.evidence, overlays: rawOverlays } };
  const vsi = typeof a.severity.vsi === 'number' && Number.isFinite(a.severity.vsi) ? a.severity.vsi : null;

  db.prepare(
    `INSERT INTO "Image" (id, screeningId, slot, eye, path, originalName, mime, sizeBytes, md5, createdAt)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
  ).run(p.id, screeningId, p.slot, p.eye, p.originalKey, p.originalName, p.mime, p.buffer.length, p.md5, now);
  db.prepare(
    `INSERT INTO "Result" (id, imageId, vsi, probs, decision, reasons, evidence, quality, ood, bleeding, severity,
                           modelVersion, rawResponse, createdAt)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
  ).run(
    newId(),
    p.id,
    vsi,
    toJson(a.severity.probs),
    a.decision.code,
    toJson(a.decision.reasons),
    toJson({ ...evidenceRest, overlays: overlayKeys }),
    toJson(a.quality),
    toJson(a.ood),
    toJson(a.bleeding),
    toJson(a.severity),
    a.model_version,
    toJson(raw),
    now,
  );
}

/** Analyse images one after another (keeps GPU memory predictable); the first failure aborts. */
export async function analyzeImages(ml, images, fields) {
  const out = [];
  for (const img of images) {
    out.push(await ml.analyze({ buffer: img.buffer, filename: img.originalName, mime: img.mime }, fields));
  }
  return out;
}

function validateImages(images) {
  if (images.length < MIN_IMAGES_PER_SCREENING || images.length > MAX_IMAGES_PER_SCREENING) {
    throw new HttpError(400, 'IMAGE_COUNT', 'Upload between 1 and 4 images per screening.');
  }
  for (const img of images) {
    if (sniffImageMime(img.buffer) !== img.mime) {
      throw new HttpError(415, 'UNSUPPORTED_MEDIA_TYPE', 'Only JPEG and PNG photos are accepted.');
    }
  }
}

/**
 * Create a screening. input = { patientId, pmaWeeks?, camera?, operatorId, date? (Date) }.
 * Returns the full screening (services/records.js).
 */
export async function createScreening(deps, input, images) {
  validateImages(images);
  const patient = findPatient(deps.db, input.patientId);
  if (!patient) throw notFound('Patient');

  const analyses = await analyzeImages(deps.ml, images, {
    ga_weeks: patient.gaWeeks,
    bw_grams: patient.bwGrams,
    pma_weeks: input.pmaWeeks ?? null,
    camera: input.camera ?? null,
  });

  const screeningId = newId();
  const prepared = images.map((img, i) => prepareImage(screeningId, i, img, analyses[i]));
  const written = await writeFiles(deps.storage, prepared);
  const now = nowIso();
  try {
    transaction(deps.db, (db) => {
      db.prepare(
        `INSERT INTO "Screening" (id, patientId, pmaWeeks, camera, operatorId, date, summaryDecision, createdAt)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?)`,
      ).run(
        screeningId,
        patient.id,
        input.pmaWeeks ?? null,
        input.camera ?? null,
        input.operatorId,
        (input.date ?? new Date()).toISOString(),
        summaryDecision(analyses.map((a) => a.decision.code)),
        now,
      );
      for (const p of prepared) insertImageWithResult(db, screeningId, p, now);
    });
  } catch (err) {
    await removeFiles(deps.storage, written);
    throw err;
  }
  return findScreening(deps.db, screeningId);
}

/** Recompute and store a screening's summary decision from its current photos (inside a transaction). */
function updateSummary(db, screeningId) {
  const current = db
    .prepare(
      `SELECT r.decision FROM "Image" i LEFT JOIN "Result" r ON r.imageId = i.id
       WHERE i.screeningId = ? AND i.replacedAt IS NULL`,
    )
    .all(screeningId);
  db.prepare('UPDATE "Screening" SET summaryDecision = ? WHERE id = ?').run(
    summaryDecision(current.map((c) => c.decision ?? 'NOT_SURE')),
    screeningId,
  );
}

/**
 * Add one photo to an existing screening session (the screening workspace adds photos one at a time).
 * The photo is analysed first; nothing is written if the analysis fails. It takes the next free slot, and the
 * summary decision is recomputed over all current photos. At most MAX_IMAGES_PER_SESSION current photos.
 * img = NewImage. Returns { screening, newImageId }.
 */
export async function addImage(deps, screeningId, img) {
  const { db } = deps;
  const screening = db.prepare('SELECT * FROM "Screening" WHERE id = ?').get(screeningId);
  if (!screening) throw notFound('Screening');
  const countCurrent = () =>
    db.prepare('SELECT COUNT(*) AS n FROM "Image" WHERE screeningId = ? AND replacedAt IS NULL').get(screening.id).n;
  const full = () =>
    new HttpError(409, 'SESSION_FULL', `A screening session holds at most ${MAX_IMAGES_PER_SESSION} photos. Start a new screening.`);
  if (countCurrent() >= MAX_IMAGES_PER_SESSION) throw full();
  const patient = findPatient(db, screening.patientId);

  validateImages([img]);
  const [analysis] = await analyzeImages(deps.ml, [img], {
    ga_weeks: patient.gaWeeks,
    bw_grams: patient.bwGrams,
    pma_weeks: screening.pmaWeeks,
    camera: screening.camera,
  });
  // The slot is set inside the transaction (it does not appear in the storage keys).
  const prepared = prepareImage(screening.id, 0, img, analysis);
  const written = await writeFiles(deps.storage, [prepared]);
  const now = nowIso();
  try {
    transaction(db, () => {
      // Re-check inside the transaction: another request may have added photos while this one was analysed.
      if (countCurrent() >= MAX_IMAGES_PER_SESSION) throw full();
      prepared.slot = db
        .prepare('SELECT COALESCE(MAX(slot), -1) + 1 AS next FROM "Image" WHERE screeningId = ?')
        .get(screening.id).next;
      insertImageWithResult(db, screening.id, prepared, now);
      updateSummary(db, screening.id);
    });
  } catch (err) {
    await removeFiles(deps.storage, written);
    throw err;
  }
  const updated = findScreening(db, screening.id);
  if (!updated) throw notFound('Screening');
  return { screening: updated, newImageId: prepared.id };
}

/**
 * Replace one photo of a screening (one-tap retake), re-analyse it and recompute the summary decision.
 * img = NewImage with an optional eye (default: the replaced photo's eye).
 * Returns { screening, replacedImageId, newImageId }.
 */
export async function retakeImage(deps, screeningId, imageId, img) {
  const { db } = deps;
  const screening = db.prepare('SELECT * FROM "Screening" WHERE id = ?').get(screeningId);
  if (!screening) throw notFound('Screening');
  const oldRow = db.prepare('SELECT * FROM "Image" WHERE id = ? AND screeningId = ?').get(imageId, screeningId);
  if (!oldRow) throw notFound('Image');
  const old = toImage(oldRow);
  if (old.replacedAt) throw new HttpError(409, 'IMAGE_REPLACED', 'This photo has already been replaced by a retake.');
  const patient = findPatient(db, screening.patientId);

  const image = { ...img, eye: img.eye ?? old.eye };
  validateImages([image]);
  const [analysis] = await analyzeImages(deps.ml, [image], {
    ga_weeks: patient.gaWeeks,
    bw_grams: patient.bwGrams,
    pma_weeks: screening.pmaWeeks,
    camera: screening.camera,
  });
  const prepared = prepareImage(screening.id, old.slot, image, analysis);
  const written = await writeFiles(deps.storage, [prepared]);
  const now = nowIso();
  try {
    transaction(db, () => {
      const upd = db.prepare('UPDATE "Image" SET replacedAt = ? WHERE id = ? AND replacedAt IS NULL').run(now, old.id);
      if (upd.changes !== 1) throw new HttpError(409, 'IMAGE_REPLACED', 'This photo has already been replaced by a retake.');
      insertImageWithResult(db, screening.id, prepared, now);
      updateSummary(db, screening.id);
    });
  } catch (err) {
    await removeFiles(deps.storage, written);
    throw err;
  }
  const updated = findScreening(db, screening.id);
  if (!updated) throw notFound('Screening');
  return { screening: updated, replacedImageId: old.id, newImageId: prepared.id };
}
