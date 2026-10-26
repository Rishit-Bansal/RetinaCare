/** Auth routes: POST /api/auth/login, POST /api/auth/logout, GET /api/me (and GET /api/auth/me). Login and me carry the disclaimer. */
import { Router, type RequestHandler } from 'express';
import { z } from 'zod';
import { clearAuthCookie, currentUser, resolveUser, setAuthCookie, signToken, verifyPassword } from '../auth';
import { DISCLAIMER } from '../constants';
import type { AppDeps } from '../deps';
import { HttpError } from '../errors';
import { clientIp, writeAudit } from '../services/audit';
import { serializeUser } from '../services/serialize';

const LoginBody = z.object({
  email: z.string().trim().toLowerCase().max(254).pipe(z.email('Enter a valid e-mail address')),
  password: z.string().min(1, 'Enter your password').max(256),
});

export function authRouter(deps: AppDeps, loginLimiter: RequestHandler): Router {
  const { prisma, config, logger } = deps;
  const router = Router();

  router.post('/login', loginLimiter, async (req, res) => {
    const body = LoginBody.parse(req.body ?? {});
    const user = await prisma.user.findUnique({ where: { email: body.email } });
    const ok = await verifyPassword(body.password, user?.passwordHash);
    if (!user || !ok) {
      await writeAudit(prisma, logger, {
        userId: user?.id ?? null,
        action: 'auth.login_failed',
        entity: 'User',
        entityId: user?.id ?? null,
        meta: { email: body.email },
        ip: clientIp(req),
      });
      throw new HttpError(401, 'INVALID_CREDENTIALS', 'E-mail or password is incorrect.');
    }
    setAuthCookie(res, signToken(user, config), config);
    await writeAudit(prisma, logger, {
      userId: user.id,
      action: 'auth.login',
      entity: 'User',
      entityId: user.id,
      meta: { email: user.email, role: user.role },
      ip: clientIp(req),
    });
    res.json({ user: serializeUser(user), disclaimer: DISCLAIMER });
  });

  /**
   * Logout always succeeds and clears the cookie (idempotent), even when the session already expired;
   * it exposes no data. The audit entry is written only when the session was still valid.
   */
  router.post('/logout', async (req, res) => {
    const user = await resolveUser(req, prisma, config).catch(() => null);
    clearAuthCookie(res, config);
    if (user) {
      await writeAudit(prisma, logger, { userId: user.id, action: 'auth.logout', entity: 'User', entityId: user.id, ip: clientIp(req) });
    }
    res.json({ ok: true });
  });

  return router;
}

/** GET /api/me -> { user, disclaimer } (requires auth; mounted behind requireAuth). */
export const meHandler: RequestHandler = (_req, res) => {
  res.json({ user: serializeUser(currentUser(res)), disclaimer: DISCLAIMER });
};
