/**
 * System routes:
 * - GET /api/health      (public) database + ML reachability
 * - GET /api/model-card  (auth) proxy to the ML service, fallback models/model_card.json, else "not trained yet"
 * - GET /api/audit       (ADMIN) recent audit log entries
 */
import { Router, type RequestHandler } from 'express';
import { z } from 'zod';
import { requireRole } from '../auth';
import { DISCLAIMER, STUB_MODEL_VERSION } from '../constants';
import type { AppDeps } from '../deps';
import { getModelCard } from '../services/modelCard';
import { limitQuery } from '../validation';

export function healthHandler(deps: AppDeps): RequestHandler {
  return async (_req, res) => {
    let dbOk = false;
    try {
      await deps.prisma.$queryRaw`SELECT 1`;
      dbOk = true;
    } catch (err) {
      // Public endpoint: driver messages (host, port, database user) go to the log only. (The old
      // "first line of the message" was usually empty for Prisma errors, so clients got `error: ""`.)
      deps.logger.warn({ err }, 'health: database check failed');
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
      disclaimer: DISCLAIMER,
      time: new Date().toISOString(),
    });
  };
}

export function modelCardHandler(deps: AppDeps): RequestHandler {
  return async (_req, res) => {
    const { card, source } = await getModelCard(deps.ml, deps.config.modelCardPath);
    res.setHeader('X-Model-Card-Source', source);
    res.setHeader('Cache-Control', 'private, no-cache');
    res.json({ ...card, disclaimer: DISCLAIMER });
  };
}

const AuditQuery = z.object({
  limit: limitQuery(100, 500),
  action: z.string().trim().max(64).optional(),
});

export function auditRouter(deps: AppDeps): Router {
  const router = Router();
  router.get('/', requireRole('ADMIN'), async (req, res) => {
    const q = AuditQuery.parse(req.query);
    const entries = await deps.prisma.auditLog.findMany({
      where: q.action ? { action: q.action } : {},
      orderBy: { createdAt: 'desc' },
      take: q.limit,
      include: { user: { select: { id: true, email: true, name: true, role: true } } },
    });
    res.json({ entries });
  });
  return router;
}
