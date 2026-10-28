/**
 * Audit log writer. Failures to audit are logged but never break the user's request.
 * Actions: auth.register, auth.login, auth.login_failed, auth.logout, patient.create, screening.create,
 * screening.retake, report.download, seed.screening.
 */
import { newId, nowIso, toJson } from '../db.js';

export function clientIp(req) {
  return req.ip ?? req.socket?.remoteAddress ?? null;
}

/** entry: { userId?, action, entity, entityId?, meta?, ip? } */
export function writeAudit(db, logger, entry) {
  try {
    db.prepare(
      'INSERT INTO "AuditLog" (id, userId, action, entity, entityId, meta, ip, createdAt) VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
    ).run(newId(), entry.userId ?? null, entry.action, entry.entity, entry.entityId ?? null, toJson(entry.meta ?? {}), entry.ip ?? null, nowIso());
  } catch (err) {
    logger.error(`failed to write audit log (${entry.action})`, err);
  }
}
