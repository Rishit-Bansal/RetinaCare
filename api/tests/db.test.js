/** SQLite layer: schema, constraints (foreign keys, unique, checks), transactions and JSON helpers. */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import {
  applySchema,
  dropAllTables,
  isUniqueViolation,
  newId,
  nowIso,
  openDatabase,
  parseJson,
  placeholders,
  TABLES,
  toJson,
  transaction,
} from '../src/db.js';
import { toHttpError } from '../src/errors.js';
import { findScreening, findScreenings } from '../src/services/records.js';

/** Columns of the former Prisma schema (api/prisma/schema.prisma at git HEAD e65d442). */
const PRISMA_COLUMNS = {
  User: ['id', 'email', 'name', 'passwordHash', 'role', 'createdAt'],
  Patient: ['id', 'babyCode', 'gaWeeks', 'bwGrams', 'createdAt', 'createdBy'],
  Screening: ['id', 'patientId', 'pmaWeeks', 'camera', 'operatorId', 'date', 'summaryDecision', 'createdAt'],
  Image: ['id', 'screeningId', 'slot', 'eye', 'path', 'originalName', 'mime', 'sizeBytes', 'md5', 'createdAt', 'replacedAt'],
  Result: [
    'id', 'imageId', 'vsi', 'probs', 'decision', 'reasons', 'evidence', 'quality', 'ood', 'bleeding', 'severity',
    'modelVersion', 'rawResponse', 'createdAt',
  ],
  AuditLog: ['id', 'userId', 'action', 'entity', 'entityId', 'meta', 'ip', 'createdAt'],
};

const ISO = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$/;

let dir;
let db;

function addUser(role = 'WORKER', email = `${newId()}@test.local`) {
  const id = newId();
  db.prepare('INSERT INTO "User" (id, email, name, passwordHash, role) VALUES (?, ?, ?, ?, ?)').run(id, email, 'U', 'h', role);
  return id;
}
function addPatient(createdBy = null, babyCode = `B-${newId().slice(0, 8)}`) {
  const id = newId();
  db.prepare('INSERT INTO "Patient" (id, babyCode, createdBy) VALUES (?, ?, ?)').run(id, babyCode, createdBy);
  return id;
}
function addScreening(patientId, operatorId, date = nowIso()) {
  const id = newId();
  db.prepare('INSERT INTO "Screening" (id, patientId, operatorId, summaryDecision, date) VALUES (?, ?, ?, ?, ?)').run(
    id,
    patientId,
    operatorId,
    'NO_REFERRAL',
    date,
  );
  return id;
}
function addImage(screeningId, slot = 0, replacedAt = null) {
  const id = newId();
  db.prepare(
    'INSERT INTO "Image" (id, screeningId, slot, path, originalName, mime, sizeBytes, md5, replacedAt) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
  ).run(id, screeningId, slot, `screenings/${screeningId}/${id}/original.png`, 'a.png', 'image/png', 10, 'm', replacedAt);
  db.prepare(
    `INSERT INTO "Result" (id, imageId, vsi, probs, decision, reasons, evidence, quality, ood, bleeding, severity, modelVersion, rawResponse)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
  ).run(newId(), id, 2.5, toJson({ normal: 0.9 }), 'NO_REFERRAL', toJson([]), toJson({ overlays: {} }), '{}', '{}', '{}', '{}', 'v1', '{}');
  return id;
}
const n = (table) => db.prepare(`SELECT COUNT(*) AS n FROM "${table}"`).get().n;

beforeEach(() => {
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'rop-db-'));
  db = openDatabase(path.join(dir, 'nested', 'app.sqlite'));
});

afterEach(() => {
  if (db.isOpen) db.close();
  fs.rmSync(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
});

describe('openDatabase / schema', () => {
  it('creates the file (and its folder) with every table and the same columns as the former Prisma schema', () => {
    expect(fs.existsSync(path.join(dir, 'nested', 'app.sqlite'))).toBe(true);
    for (const table of TABLES) {
      const cols = db.prepare(`PRAGMA table_info("${table}")`).all().map((c) => c.name);
      expect(cols).toEqual(PRISMA_COLUMNS[table]);
    }
    const indexes = db.prepare(`SELECT name FROM sqlite_master WHERE type = 'index' AND name NOT LIKE 'sqlite_%'`).all();
    expect(indexes.map((i) => i.name).sort()).toEqual(
      [
        'AuditLog_action_idx',
        'AuditLog_createdAt_idx',
        'Image_md5_idx',
        'Image_screeningId_idx',
        'Patient_babyCode_key',
        'Patient_createdAt_idx',
        'Result_imageId_key',
        'Screening_createdAt_idx',
        'Screening_patientId_date_idx',
        'User_email_key',
      ].sort(),
    );
  });

  it('switches on foreign keys and WAL for file databases', () => {
    expect(db.prepare('PRAGMA foreign_keys').get().foreign_keys).toBe(1);
    expect(db.prepare('PRAGMA journal_mode').get().journal_mode).toBe('wal');
    const mem = openDatabase(':memory:');
    expect(mem.prepare('PRAGMA foreign_keys').get().foreign_keys).toBe(1);
    mem.close();
  });

  it('is idempotent: re-opening keeps the data and applying the schema again changes nothing', () => {
    addUser('ADMIN', 'keep@test.local');
    applySchema(db);
    db.close();
    db = openDatabase(path.join(dir, 'nested', 'app.sqlite'));
    expect(db.prepare('SELECT role FROM "User" WHERE email = ?').get('keep@test.local').role).toBe('ADMIN');
  });

  it('fills defaults: ISO timestamps, role WORKER, eye UNKNOWN, slot 0', () => {
    const userId = addUser();
    const user = db.prepare('SELECT * FROM "User" WHERE id = ?').get(userId);
    expect(user.role).toBe('WORKER');
    expect(user.createdAt).toMatch(ISO);
    const s = addScreening(addPatient(), userId);
    db.prepare('INSERT INTO "Image" (id, screeningId, path, originalName, mime, sizeBytes, md5) VALUES (?, ?, ?, ?, ?, ?, ?)').run(
      'img-1',
      s,
      'k',
      'a.png',
      'image/png',
      1,
      'm',
    );
    const img = db.prepare('SELECT * FROM "Image" WHERE id = ?').get('img-1');
    expect(img).toMatchObject({ eye: 'UNKNOWN', slot: 0, replacedAt: null });
    expect(img.createdAt).toMatch(ISO);
  });

  it('dropAllTables + applySchema gives an empty database', () => {
    addUser();
    dropAllTables(db);
    expect(db.prepare(`SELECT COUNT(*) AS n FROM sqlite_master WHERE type = 'table'`).get().n).toBe(0);
    applySchema(db);
    for (const t of TABLES) expect(n(t)).toBe(0);
  });
});

describe('constraints', () => {
  it('rejects duplicate e-mails and baby codes; the error handler maps that to 409 CONFLICT', () => {
    addUser('WORKER', 'dup@test.local');
    let err;
    try {
      addUser('WORKER', 'dup@test.local');
    } catch (e) {
      err = e;
    }
    expect(isUniqueViolation(err)).toBe(true);
    expect(toHttpError(err)).toMatchObject({ status: 409, code: 'CONFLICT' });
    addPatient(null, 'SAME');
    expect(() => addPatient(null, 'SAME')).toThrow(/UNIQUE/);
    expect(isUniqueViolation(new Error('other'))).toBe(false);
  });

  it('rejects unknown roles and eyes (CHECK constraints)', () => {
    expect(() => addUser('ROOT')).toThrow(/CHECK/);
    const s = addScreening(addPatient(), addUser());
    expect(() =>
      db
        .prepare('INSERT INTO "Image" (id, screeningId, eye, path, originalName, mime, sizeBytes, md5) VALUES (?, ?, ?, ?, ?, ?, ?, ?)')
        .run(newId(), s, 'LEFT', 'k', 'a', 'image/png', 1, 'm'),
    ).toThrow(/CHECK/);
  });

  it('enforces foreign keys: unknown parents are refused', () => {
    expect(() => addScreening('no-such-patient', addUser())).toThrow(/FOREIGN KEY/);
    expect(() => addScreening(addPatient(), 'no-such-user')).toThrow(/FOREIGN KEY/);
  });

  it('deleting a patient cascades to screenings, images and results', () => {
    const user = addUser();
    const p = addPatient(user);
    const s = addScreening(p, user);
    addImage(s, 0);
    addImage(s, 1);
    expect([n('Screening'), n('Image'), n('Result')]).toEqual([1, 2, 2]);
    db.prepare('DELETE FROM "Patient" WHERE id = ?').run(p);
    expect([n('Screening'), n('Image'), n('Result')]).toEqual([0, 0, 0]);
  });

  it('a user who operated a screening cannot be deleted; otherwise creator and audit links become NULL', () => {
    const operator = addUser();
    addScreening(addPatient(), operator);
    expect(() => db.prepare('DELETE FROM "User" WHERE id = ?').run(operator)).toThrow(/FOREIGN KEY/);

    const creator = addUser();
    const p = addPatient(creator);
    db.prepare('INSERT INTO "AuditLog" (id, userId, action, entity, meta) VALUES (?, ?, ?, ?, ?)').run(newId(), creator, 'x', 'User', '{}');
    db.prepare('DELETE FROM "User" WHERE id = ?').run(creator);
    expect(db.prepare('SELECT createdBy FROM "Patient" WHERE id = ?').get(p).createdBy).toBeNull();
    expect(db.prepare('SELECT userId FROM "AuditLog"').get().userId).toBeNull();
  });
});

describe('transaction', () => {
  it('commits and returns the callback value', () => {
    const out = transaction(db, () => {
      addUser();
      addUser();
      return 'done';
    });
    expect(out).toBe('done');
    expect(n('User')).toBe(2);
    expect(db.isTransaction).toBe(false);
  });

  it('rolls everything back when the callback throws', () => {
    expect(() =>
      transaction(db, () => {
        addUser('WORKER', 'a@test.local');
        addUser('WORKER', 'a@test.local'); // unique violation
      }),
    ).toThrow(/UNIQUE/);
    expect(n('User')).toBe(0);
    expect(db.isTransaction).toBe(false);
  });
});

describe('records', () => {
  it('loads full screenings newest first with patient, operator and only the current images by slot', () => {
    const user = addUser('SPECIALIST', 'op@test.local');
    const p = addPatient(user, 'REC-1');
    const older = addScreening(p, user, '2026-01-01T12:00:00.000Z');
    const newer = addScreening(p, user, '2026-02-01T12:00:00.000Z');
    const second = addImage(newer, 1);
    const first = addImage(newer, 0);
    addImage(newer, 0, nowIso()); // replaced by a retake -> hidden
    const list = findScreenings(db, { where: 'patientId = ?', params: [p] });
    expect(list.map((s) => s.id)).toEqual([newer, older]);
    const full = findScreening(db, newer);
    expect(full.patient).toMatchObject({ id: p, babyCode: 'REC-1', gaWeeks: null });
    expect(full.operator).toEqual({ id: user, email: 'op@test.local', name: 'U', role: 'SPECIALIST' });
    expect(full.images.map((i) => i.id)).toEqual([first, second]);
    expect(full.images[0].result).toMatchObject({ vsi: 2.5, probs: { normal: 0.9 }, reasons: [], modelVersion: 'v1' });
    expect(findScreenings(db, { limit: 1 })).toHaveLength(1);
    expect(findScreening(db, 'missing')).toBeNull();
    expect(findScreening(db, older).images).toEqual([]);
  });
});

describe('helpers', () => {
  it('toJson / parseJson round-trip and fall back on bad input', () => {
    const value = { a: [1, 2, { b: null }], c: 'x' };
    expect(parseJson(toJson(value))).toEqual(value);
    expect(toJson(undefined)).toBe('null');
    expect(parseJson('{ broken', 'fallback')).toBe('fallback');
    expect(parseJson(null, [])).toEqual([]);
  });

  it('builds placeholder lists and ISO timestamps', () => {
    expect(placeholders(3)).toBe('?, ?, ?');
    expect(nowIso()).toMatch(ISO);
    expect(newId()).toMatch(/^[0-9a-f-]{36}$/);
  });
});
