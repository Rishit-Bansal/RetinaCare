/**
 * System routes:
 * - GET /api/health      (public) database + ML reachability
 * - GET /api/model-card  (auth) proxy to the ML service, fallback models/model_card.json, else "not trained yet"
 * - GET /api/audit       (ADMIN) recent audit log entries
 */
import { Router } from 'express';
import { requireRole } from '../auth.js';
import { DISCLAIMER, STUB_MODEL_VERSION } from '../constants.js';
import { parseJson } from '../db.js';
import { getModelCard } from '../services/modelCard.js';
import { limitQuery, string, validate } from '../validation.js';

export function healthHandler(deps) {
  return async (_req, res) => {
    let dbOk = false;
    try {
      deps.db.prepare('SELECT 1').get();
      dbOk = true;
    } catch (err) {
      // Public endpoint: database error messages (file paths etc.) go to the log only.
      deps.logger.warn('health: database check failed', err);
    }
    const ml = await deps.ml.health();
    const modelVersion = ml.model_version ?? null;
    const mode = ml.mode === 'real' || ml.mode === 'stub' ? ml.mode : 'unknown';
    const status = !dbOk ? 'error' : ml.reachable ? 'ok' : 'degraded';
    res.status(dbOk ? 200 : 503).json({
      status,
      db: dbOk ? { ok: true } : { ok: false, error: 'unreachable' },
      ml,
      mode,
      modelVersion,
      demoMode: mode === 'stub' || modelVersion === STUB_MODEL_VERSION,
      signupEnabled: deps.config.allowSignup !== false,
      guestEnabled: deps.config.allowGuest !== false,
      disclaimer: DISCLAIMER,
      time: new Date().toISOString(),
    });
  };
}

export function modelCardHandler(deps) {
  return async (_req, res) => {
    const { card, source } = await getModelCard(deps.ml, deps.config.modelCardPath);
    res.setHeader('X-Model-Card-Source', source);
    res.setHeader('Cache-Control', 'private, no-cache');
    res.json({ ...card, disclaimer: DISCLAIMER });
  };
}

const auditFields = {
  limit: limitQuery(100, 500),
  action: string({ optional: true, max: 64 }),
};

export function auditRouter(deps) {
  const { db } = deps;
  const router = Router();
  router.get('/', requireRole('ADMIN'), (req, res) => {
    const q = validate(req.query, auditFields);
    const rows = db
      .prepare(
        `SELECT a.*, u.email AS userEmail, u.name AS userName, u.role AS userRole
         FROM "AuditLog" a LEFT JOIN "User" u ON u.id = a.userId
         ${q.action ? 'WHERE a.action = ?' : ''}
         ORDER BY a.createdAt DESC, a.rowid DESC LIMIT ?`,
      )
      .all(...(q.action ? [q.action] : []), q.limit);
    const entries = rows.map((r) => ({
      id: r.id,
      userId: r.userId,
      action: r.action,
      entity: r.entity,
      entityId: r.entityId,
      meta: parseJson(r.meta, {}),
      ip: r.ip,
      createdAt: r.createdAt,
      user: r.userEmail === null ? null : { id: r.userId, email: r.userEmail, name: r.userName, role: r.userRole },
    }));
    res.json({ entries });
  });
  return router;
}
