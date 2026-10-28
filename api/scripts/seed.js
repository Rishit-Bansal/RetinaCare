/**
 * `npm run db:seed` — idempotent demo data. DEMO ONLY: never use these accounts outside local demos.
 *
 * 1. Users: worker@demo.local (WORKER), specialist@demo.local (SPECIALIST), admin@demo.local (ADMIN),
 *    password "Demo#2026" (re-set on every run so the documented password always works).
 * 2. Patients: one per babyCode listed in data/interim/demo_images.json; if that file is missing or empty,
 *    three placeholder babies (DEMO-001..003) without clinical values. Once the file lists babies, placeholder
 *    babies left over from an earlier run are removed (only when they have no screenings).
 * 3. Screenings: created ONLY from the images listed in data/interim/demo_images.json (external-test
 *    images chosen by scripts/seed_demo_images.py), analysed by the RUNNING ML service so every stored
 *    result is a real model output (or clearly labelled STUB output when the models are not trained).
 *    If the file or the ML service is missing, screenings are skipped with a clear message.
 *    Images already seeded (same MD5 for the same baby) are skipped, so re-running adds nothing twice.
 *    Whenever demo screenings are replaced (SEED_RESET_DEMO=1, or STUB results once real models exist), their
 *    stored photo and overlay files are deleted together with the rows (deleteScreeningsWithFiles).
 *
 * File format: [{"path": "data/...", "babyCode": "...", "eye": "OD", "pmaWeeks": 36, "camera": "neo",
 *                "gaWeeks": 30, "bwGrams": 1200, "source": "hvdropdb test split", "date"?: "2026-01-31"}]
 * Paths are relative to the repository root.
 */
import fs from 'node:fs/promises';
import path from 'node:path';
import { hashPassword } from '../src/auth.js';
import { loadConfig, loadDotEnv, REPO_ROOT } from '../src/config.js';
import { MAX_IMAGES_PER_SCREENING, MAX_UPLOAD_BYTES, STUB_MODEL_VERSION } from '../src/constants.js';
import { newId, nowIso, openDatabase, parseJson, placeholders, transaction } from '../src/db.js';
import { createLogger } from '../src/logger.js';
import { writeAudit } from '../src/services/audit.js';
import { sniffImageMime } from '../src/services/mime.js';
import { HttpMlClient, MlError } from '../src/services/ml.js';
import { createScreening, md5Hex } from '../src/services/screenings.js';
import { overlayKeys } from '../src/services/serialize.js';
import { LocalStorage } from '../src/storage/local.js';
import { normaliseEye } from '../src/validation.js';
import { isMain, runMain } from './cli.js';

export const DEMO_PASSWORD = 'Demo#2026';

export const DEMO_USERS = [
  { email: 'worker@demo.local', name: 'Demo Health Worker', role: 'WORKER' },
  { email: 'specialist@demo.local', name: 'Demo Specialist', role: 'SPECIALIST' },
  { email: 'admin@demo.local', name: 'Demo Admin', role: 'ADMIN' },
];

export const PLACEHOLDER_BABIES = ['DEMO-001', 'DEMO-002', 'DEMO-003'];

const isObject = (v) => typeof v === 'object' && v !== null && !Array.isArray(v);
const absent = (v) => v === undefined || v === null;

/** Check one demo_images.json entry; returns a clean copy or throws "index.field: problem". */
export function checkDemoEntry(e, i) {
  const fail = (field, msg) => {
    throw new Error(`${i}${field ? `.${field}` : ''}: ${msg}`);
  };
  if (!isObject(e)) fail('', 'expected an object');
  if (typeof e.path !== 'string' || e.path.length === 0) fail('path', 'expected a non-empty string');
  const babyCode = typeof e.babyCode === 'string' ? e.babyCode.trim() : null;
  if (!babyCode || babyCode.length > 64) fail('babyCode', 'expected a string of 1-64 characters');
  for (const field of ['eye', 'camera', 'source', 'date']) {
    if (!absent(e[field]) && typeof e[field] !== 'string') fail(field, 'expected a string or null');
  }
  if (typeof e.camera === 'string' && e.camera.length > 64) fail('camera', 'expected at most 64 characters');
  for (const field of ['pmaWeeks', 'gaWeeks', 'bwGrams']) {
    if (!absent(e[field]) && !(typeof e[field] === 'number' && Number.isFinite(e[field]))) fail(field, 'expected a number or null');
  }
  return {
    path: e.path,
    babyCode,
    eye: e.eye,
    pmaWeeks: e.pmaWeeks,
    camera: e.camera,
    gaWeeks: e.gaWeeks,
    bwGrams: e.bwGrams,
    source: e.source,
    date: e.date,
  };
}

/** Read demo_images.json. Returns null when the file is absent; throws on malformed content. */
export async function readDemoEntries(file) {
  let text;
  try {
    text = await fs.readFile(file, 'utf8');
  } catch {
    return null;
  }
  let json;
  try {
    json = JSON.parse(text);
  } catch {
    throw new Error(`${file} is not valid JSON`);
  }
  try {
    if (!Array.isArray(json)) throw new Error('root: expected an array');
    return json.map(checkDemoEntry);
  } catch (err) {
    throw new Error(`${file} is not in the expected format (${err.message})`);
  }
}

/** Resolve an entry path inside the repository (no traversal outside it). */
export function resolveRepoPath(p, root = REPO_ROOT) {
  const full = path.resolve(root, p);
  const rel = path.relative(root, full);
  if (rel === '' || rel.startsWith('..') || path.isAbsolute(rel)) return null;
  return full;
}

/** Group a baby's images into visits (same PMA, camera and date), at most 4 photos per screening. Items are `{ entry, ... }`. */
export function groupVisits(items) {
  const groups = new Map();
  for (const it of items) {
    const key = `${it.entry.babyCode}|${it.entry.pmaWeeks ?? ''}|${it.entry.camera ?? ''}|${it.entry.date ?? ''}`;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(it);
  }
  const out = [];
  for (const list of groups.values()) {
    for (let i = 0; i < list.length; i += MAX_IMAGES_PER_SCREENING) out.push(list.slice(i, i + MAX_IMAGES_PER_SCREENING));
  }
  return out;
}

/**
 * Visit date for the demo: the entry's own date when given; otherwise visits are spaced one week apart
 * by PMA (latest PMA = today), which keeps the baby's history in a plausible order.
 */
export function visitDate(entry, maxPma, now = new Date()) {
  if (entry.date) {
    const d = new Date(entry.date);
    if (!Number.isNaN(d.getTime())) return d;
  }
  if (maxPma !== null && typeof entry.pmaWeeks === 'number') {
    return new Date(now.getTime() - (maxPma - entry.pmaWeeks) * 7 * 24 * 3600 * 1000);
  }
  return now;
}

/**
 * Delete the given screenings together with their stored files: each photo and its overlay PNGs are removed
 * from storage first (missing files are ignored), then the rows (images / results cascade).
 * Returns the number of screenings removed.
 */
export async function deleteScreeningsWithFiles(db, storage, screeningIds) {
  const filesOf = db.prepare(
    'SELECT i.path, r.evidence FROM "Image" i LEFT JOIN "Result" r ON r.imageId = i.id WHERE i.screeningId = ?',
  );
  for (const id of screeningIds) {
    for (const im of filesOf.all(id)) {
      const keys = [im.path, ...Object.values(overlayKeys(parseJson(im.evidence, {})))];
      for (const key of keys) if (key) await storage.delete(key).catch(() => undefined);
    }
  }
  const del = db.prepare('DELETE FROM "Screening" WHERE id = ?');
  return transaction(db, () => screeningIds.reduce((n, id) => n + Number(del.run(id).changes), 0));
}

/** Delete the given patients, their screenings and every stored file. Returns `{ babyCodes, screenings }`. */
export async function deletePatientsWithFiles(db, storage, patientIds) {
  if (patientIds.length === 0) return { babyCodes: [], screenings: 0 };
  const ids = patientIds.map((id) => db.prepare('SELECT id, babyCode FROM "Patient" WHERE id = ?').get(id)).filter(Boolean);
  const screeningIds = ids.flatMap((p) => db.prepare('SELECT id FROM "Screening" WHERE patientId = ?').all(p.id).map((s) => s.id));
  const screenings = await deleteScreeningsWithFiles(db, storage, screeningIds);
  const del = db.prepare('DELETE FROM "Patient" WHERE id = ?');
  transaction(db, () => ids.forEach((p) => del.run(p.id)));
  return { babyCodes: ids.map((p) => p.babyCode), screenings };
}

/** Upsert the demo users; returns Map role -> user id. */
async function seedUsers(db) {
  const passwordHash = await hashPassword(DEMO_PASSWORD);
  const upsert = db.prepare(
    `INSERT INTO "User" (id, email, name, passwordHash, role, createdAt) VALUES (?, ?, ?, ?, ?, ?)
     ON CONFLICT (email) DO UPDATE SET name = excluded.name, role = excluded.role, passwordHash = excluded.passwordHash`,
  );
  const ids = new Map();
  for (const u of DEMO_USERS) {
    upsert.run(newId(), u.email, u.name, passwordHash, u.role, nowIso());
    ids.set(u.role, db.prepare('SELECT id FROM "User" WHERE email = ?').get(u.email).id);
  }
  return ids;
}

/** Upsert one patient per baby code; returns Map babyCode -> patient id. */
function seedPatients(db, entries, creatorId) {
  const babies = new Map();
  for (const e of entries) {
    const prev = babies.get(e.babyCode);
    babies.set(e.babyCode, { gaWeeks: prev?.gaWeeks ?? e.gaWeeks ?? null, bwGrams: prev?.bwGrams ?? e.bwGrams ?? null });
  }
  if (babies.size === 0) for (const code of PLACEHOLDER_BABIES) babies.set(code, { gaWeeks: null, bwGrams: null });
  const ids = new Map();
  for (const [babyCode, info] of babies) {
    const existing = db.prepare('SELECT id FROM "Patient" WHERE babyCode = ?').get(babyCode);
    if (existing) {
      // demo_images.json is the source of truth for demo babies: fill in values it provides.
      db.prepare('UPDATE "Patient" SET gaWeeks = COALESCE(?, gaWeeks), bwGrams = COALESCE(?, bwGrams) WHERE id = ?').run(
        info.gaWeeks,
        info.bwGrams,
        existing.id,
      );
      ids.set(babyCode, existing.id);
    } else {
      const id = newId();
      db.prepare('INSERT INTO "Patient" (id, babyCode, gaWeeks, bwGrams, createdAt, createdBy) VALUES (?, ?, ?, ?, ?, ?)').run(
        id,
        babyCode,
        info.gaWeeks,
        info.bwGrams,
        nowIso(),
        creatorId,
      );
      ids.set(babyCode, id);
    }
  }
  return ids;
}

/** Screening ids of the given babies; with `stubOnly`, only those holding at least one STUB result. */
function demoScreeningIds(db, babyCodes, stubOnly = false) {
  if (babyCodes.length === 0) return [];
  const stub = stubOnly
    ? `AND EXISTS (SELECT 1 FROM "Image" i JOIN "Result" r ON r.imageId = i.id WHERE i.screeningId = s.id AND r.modelVersion = ?)`
    : '';
  return db
    .prepare(
      `SELECT s.id FROM "Screening" s JOIN "Patient" p ON p.id = s.patientId
       WHERE p.babyCode IN (${placeholders(babyCodes.length)}) ${stub}`,
    )
    .all(...babyCodes, ...(stubOnly ? [STUB_MODEL_VERSION] : []))
    .map((r) => r.id);
}

async function loadEntry(e, root, log) {
  const full = resolveRepoPath(e.path, root);
  if (!full) {
    log(`skipping ${e.path}: path is outside the repository`);
    return null;
  }
  let buffer;
  try {
    buffer = await fs.readFile(full);
  } catch {
    log(`skipping ${e.path}: file not found`);
    return null;
  }
  if (buffer.length > MAX_UPLOAD_BYTES) {
    log(`skipping ${e.path}: larger than 10 MB`);
    return null;
  }
  const mime = sniffImageMime(buffer);
  if (!mime) {
    log(`skipping ${e.path}: not a JPEG/PNG file`);
    return null;
  }
  const eye = normaliseEye(e.eye ?? undefined) ?? 'UNKNOWN';
  return { entry: e, md5: md5Hex(buffer), image: { buffer, mime, eye, originalName: path.basename(full) } };
}

/**
 * Seed users, patients and (when possible) demo screenings. Idempotent.
 * opts = { db, ml, storage, logger, demoImagesPath, mlUrl (messages only), repoRoot?, log?, now? }
 * Returns { users, patients, screeningsCreated, imagesSkippedExisting, skipped? } where skipped is
 * 'no_demo_file' | 'empty_demo_file' | 'invalid_demo_file' | 'ml_unreachable'.
 */
export async function runSeed(opts) {
  const { db, ml, storage, logger } = opts;
  const log = opts.log ?? ((msg) => console.log(`[seed] ${msg}`));
  const root = opts.repoRoot ?? REPO_ROOT;

  const userIds = await seedUsers(db);
  const workerId = userIds.get('WORKER');
  log(`demo users ready: ${DEMO_USERS.map((u) => u.email).join(', ')} (password "${DEMO_PASSWORD}", demo only)`);

  let entries = null;
  let invalid = false;
  try {
    entries = await readDemoEntries(opts.demoImagesPath);
  } catch (err) {
    invalid = true;
    log(`WARNING: ${err instanceof Error ? err.message : String(err)}; no demo screenings will be created.`);
  }
  const patientIds = seedPatients(db, entries ?? [], workerId);
  const summary = {
    users: DEMO_USERS.map((u) => u.email),
    patients: [...patientIds.keys()],
    screeningsCreated: 0,
    imagesSkippedExisting: 0,
  };
  log(`demo patients ready: ${summary.patients.join(', ')}`);
  if (entries && entries.length > 0) {
    // demo_images.json now lists the demo babies: drop placeholder babies created by an earlier run without it,
    // but only those that have no screenings (never delete clinical history).
    const leftover = PLACEHOLDER_BABIES.filter((code) => !patientIds.has(code));
    const { changes } = db
      .prepare(
        `DELETE FROM "Patient" WHERE babyCode IN (${placeholders(leftover.length)})
         AND NOT EXISTS (SELECT 1 FROM "Screening" s WHERE s.patientId = "Patient".id)`,
      )
      .run(...leftover);
    if (changes) log(`removed ${changes} placeholder demo baby/babies (${leftover.join(', ')}) without screenings.`);
  }

  if (invalid) return { ...summary, skipped: 'invalid_demo_file' };
  if (!entries || entries.length === 0) {
    log(
      `no demo screenings created: ${opts.demoImagesPath} ${entries ? 'is empty' : 'was not found'}. ` +
        'Generate it with "python scripts/seed_demo_images.py" (external-test images only), then re-run "npm run db:seed".',
    );
    return { ...summary, skipped: entries ? 'empty_demo_file' : 'no_demo_file' };
  }

  const health = await ml.health();
  if (!health.reachable) {
    log(
      `no demo screenings created: the ML service at ${opts.mlUrl} is not reachable (${health.error ?? 'unknown error'}). ` +
        'Start it (python scripts/run.py serve, or uvicorn ropnet.serve.app:app --port 8000) and re-run "npm run db:seed".',
    );
    return { ...summary, skipped: 'ml_unreachable' };
  }
  log(`ML service reachable: mode=${health.mode ?? 'unknown'}, model_version=${health.model_version ?? 'unknown'}`);
  const demoBabies = [...patientIds.keys()];
  if (process.env.SEED_RESET_DEMO === '1') {
    // Regenerate every demo screening (e.g. after a new model release): remove the demo babies' screenings and
    // their stored photos / overlays. Only patients created by this seed (demo baby codes) are touched.
    const removed = await deleteScreeningsWithFiles(db, storage, demoScreeningIds(db, demoBabies));
    log(`SEED_RESET_DEMO=1: removed ${removed} demo screening(s) and their stored files.`);
  }
  if (health.mode === 'stub' || health.model_version === STUB_MODEL_VERSION) {
    log('NOTE: the ML service runs in STUB mode; seeded results will be labelled "Demo mode — not trained".');
  } else {
    // Real models are available: demo screenings seeded earlier with STUB output are replaced by real outputs.
    // Their stored photos / overlays are deleted too, so no orphaned files are left behind.
    const stale = await deleteScreeningsWithFiles(db, storage, demoScreeningIds(db, demoBabies, true));
    if (stale) log(`removed ${stale} demo screening(s) seeded earlier with STUB output (and their files); re-seeding with real models.`);
  }

  const alreadySeeded = db.prepare(
    `SELECT i.id FROM "Image" i JOIN "Screening" s ON s.id = i.screeningId JOIN "Patient" p ON p.id = s.patientId
     WHERE i.md5 = ? AND p.babyCode = ? LIMIT 1`,
  );
  const loaded = [];
  for (const e of entries) {
    const item = await loadEntry(e, root, log);
    if (!item) continue;
    if (alreadySeeded.get(item.md5, e.babyCode)) {
      summary.imagesSkippedExisting += 1;
      continue;
    }
    loaded.push(item);
  }
  if (summary.imagesSkippedExisting) log(`${summary.imagesSkippedExisting} image(s) already seeded; skipped.`);

  const maxPmaByBaby = new Map();
  for (const it of loaded) {
    const pma = it.entry.pmaWeeks;
    if (typeof pma === 'number') maxPmaByBaby.set(it.entry.babyCode, Math.max(pma, maxPmaByBaby.get(it.entry.babyCode) ?? pma));
  }

  for (const group of groupVisits(loaded)) {
    const first = group[0].entry;
    const patientId = patientIds.get(first.babyCode);
    if (!patientId) continue;
    try {
      const screening = await createScreening(
        { db, storage, ml, logger },
        {
          patientId,
          pmaWeeks: first.pmaWeeks ?? null,
          camera: first.camera ?? null,
          operatorId: workerId,
          date: visitDate(first, maxPmaByBaby.get(first.babyCode) ?? null, opts.now),
        },
        group.map((g) => g.image),
      );
      writeAudit(db, logger, {
        userId: workerId,
        action: 'seed.screening',
        entity: 'Screening',
        entityId: screening.id,
        meta: { babyCode: first.babyCode, sources: group.map((g) => g.entry.source ?? null), paths: group.map((g) => g.entry.path) },
      });
      summary.screeningsCreated += 1;
      log(`screening for ${first.babyCode} (${group.length} photo(s)): ${screening.summaryDecision}`);
    } catch (err) {
      const msg = err instanceof MlError ? `${err.code}: ${err.message}` : err instanceof Error ? err.message : String(err);
      log(`could not create a screening for ${first.babyCode}: ${msg}`);
    }
  }
  log(`done: ${summary.screeningsCreated} demo screening(s) created from ${opts.demoImagesPath}.`);
  return summary;
}

async function main() {
  loadDotEnv();
  const config = loadConfig();
  const logger = createLogger(config.logLevel === 'info' ? 'warn' : config.logLevel);
  const db = openDatabase(config.databaseFile);
  try {
    await runSeed({
      db,
      ml: new HttpMlClient(config.mlUrl, config.mlTimeoutMs),
      storage: new LocalStorage(config.storageDir),
      logger,
      demoImagesPath: config.demoImagesPath,
      mlUrl: config.mlUrl,
    });
  } finally {
    db.close();
  }
}

if (isMain(import.meta.url)) runMain('seed', main);
