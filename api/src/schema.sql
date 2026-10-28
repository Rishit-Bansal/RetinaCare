-- SQLite schema for the ROP screening-support API (CLAUDE.md B9, docs/INTERFACES.md section 7).
-- Same tables and columns as the former Prisma/PostgreSQL schema. Applied at every start-up by src/db.js,
-- so every statement must be idempotent (IF NOT EXISTS).
-- Conventions: ids are UUID strings; dates are ISO 8601 UTC strings ("2026-01-31T12:00:00.000Z");
-- JSON columns are TEXT and are parsed in the service layer.
-- Screening support only. Not a diagnosis.

CREATE TABLE IF NOT EXISTS "User" (
  "id"           TEXT NOT NULL PRIMARY KEY,
  "email"        TEXT NOT NULL,
  "name"         TEXT NOT NULL,
  "passwordHash" TEXT NOT NULL,
  "role"         TEXT NOT NULL DEFAULT 'WORKER' CHECK ("role" IN ('WORKER', 'SPECIALIST', 'ADMIN')),
  "createdAt"    TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS "Patient" (
  "id"        TEXT NOT NULL PRIMARY KEY,
  "babyCode"  TEXT NOT NULL,
  "gaWeeks"   REAL,
  "bwGrams"   REAL,
  "createdAt" TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
  -- id of the user who registered the baby
  "createdBy" TEXT REFERENCES "User" ("id") ON DELETE SET NULL ON UPDATE CASCADE
);

CREATE TABLE IF NOT EXISTS "Screening" (
  "id"              TEXT NOT NULL PRIMARY KEY,
  "patientId"       TEXT NOT NULL REFERENCES "Patient" ("id") ON DELETE CASCADE ON UPDATE CASCADE,
  "pmaWeeks"        REAL,
  "camera"          TEXT,
  "operatorId"      TEXT NOT NULL REFERENCES "User" ("id") ON DELETE RESTRICT ON UPDATE CASCADE,
  "date"            TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
  -- highest-priority decision among the screening's current images
  "summaryDecision" TEXT NOT NULL,
  "createdAt"       TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS "Image" (
  "id"           TEXT NOT NULL PRIMARY KEY,
  "screeningId"  TEXT NOT NULL REFERENCES "Screening" ("id") ON DELETE CASCADE ON UPDATE CASCADE,
  -- position of the photo within the screening (kept when a photo is retaken)
  "slot"         INTEGER NOT NULL DEFAULT 0,
  "eye"          TEXT NOT NULL DEFAULT 'UNKNOWN' CHECK ("eye" IN ('OD', 'OS', 'UNKNOWN')),
  -- storage key of the original upload (see src/storage/local.js)
  "path"         TEXT NOT NULL,
  "originalName" TEXT NOT NULL,
  "mime"         TEXT NOT NULL,
  "sizeBytes"    INTEGER NOT NULL,
  "md5"          TEXT NOT NULL,
  "createdAt"    TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
  -- set when the photo was replaced by a retake; replaced rows are kept for the audit trail
  "replacedAt"   TEXT
);

CREATE TABLE IF NOT EXISTS "Result" (
  "id"           TEXT NOT NULL PRIMARY KEY,
  "imageId"      TEXT NOT NULL REFERENCES "Image" ("id") ON DELETE CASCADE ON UPDATE CASCADE,
  "vsi"          REAL,
  "probs"        TEXT NOT NULL,
  "decision"     TEXT NOT NULL,
  "reasons"      TEXT NOT NULL,
  -- vessel features, disc and overlay storage keys (never base64 blobs)
  "evidence"     TEXT NOT NULL,
  "quality"      TEXT NOT NULL,
  "ood"          TEXT NOT NULL,
  "bleeding"     TEXT NOT NULL,
  "severity"     TEXT NOT NULL,
  "modelVersion" TEXT NOT NULL,
  -- ML response with overlay base64 replaced by storage keys
  "rawResponse"  TEXT NOT NULL,
  "createdAt"    TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS "AuditLog" (
  "id"        TEXT NOT NULL PRIMARY KEY,
  "userId"    TEXT REFERENCES "User" ("id") ON DELETE SET NULL ON UPDATE CASCADE,
  "action"    TEXT NOT NULL,
  "entity"    TEXT NOT NULL,
  "entityId"  TEXT,
  "meta"      TEXT NOT NULL,
  "ip"        TEXT,
  "createdAt" TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE UNIQUE INDEX IF NOT EXISTS "User_email_key" ON "User" ("email");
CREATE UNIQUE INDEX IF NOT EXISTS "Patient_babyCode_key" ON "Patient" ("babyCode");
CREATE INDEX IF NOT EXISTS "Patient_createdAt_idx" ON "Patient" ("createdAt");
CREATE INDEX IF NOT EXISTS "Screening_patientId_date_idx" ON "Screening" ("patientId", "date");
CREATE INDEX IF NOT EXISTS "Screening_createdAt_idx" ON "Screening" ("createdAt");
CREATE INDEX IF NOT EXISTS "Image_screeningId_idx" ON "Image" ("screeningId");
CREATE INDEX IF NOT EXISTS "Image_md5_idx" ON "Image" ("md5");
CREATE UNIQUE INDEX IF NOT EXISTS "Result_imageId_key" ON "Result" ("imageId");
CREATE INDEX IF NOT EXISTS "AuditLog_createdAt_idx" ON "AuditLog" ("createdAt");
CREATE INDEX IF NOT EXISTS "AuditLog_action_idx" ON "AuditLog" ("action");
