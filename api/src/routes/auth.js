/** Auth routes: POST /api/auth/login, POST /api/auth/logout, GET /api/me (and GET /api/auth/me). Login and me carry the disclaimer. */
import { Router } from 'express';
import { clearAuthCookie, currentUser, resolveUser, setAuthCookie, signToken, verifyPassword } from '../auth.js';
import { DISCLAIMER } from '../constants.js';
import { HttpError } from '../errors.js';
import { clientIp, writeAudit } from '../services/audit.js';
import { serializeUser } from '../services/serialize.js';
import { FieldError, string, validate } from '../validation.js';

/** Same pattern as the e-mail check used before (letters, digits and . _ ' + - before the @, a dotted domain). */
const EMAIL = /^(?!\.)(?!.*\.\.)([A-Za-z0-9_'+\-.]*)[A-Za-z0-9_+-]@([A-Za-z0-9][A-Za-z0-9-]*\.)+[A-Za-z]{2,}$/;

const loginFields = {
  email: (v) => {
    const email = string({ lowerCase: true, max: 254 })(v);
    if (!EMAIL.test(email)) throw new FieldError('Enter a valid e-mail address');
    return email;
  },
  password: string({ trim: false, min: 1, max: 256, minMessage: 'Enter your password' }),
};

export function authRouter(deps, loginLimiter) {
  const { db, config, logger } = deps;
  const router = Router();

  router.post('/login', loginLimiter, async (req, res) => {
    const body = validate(req.body, loginFields);
    const user = db.prepare('SELECT * FROM "User" WHERE email = ?').get(body.email);
    const ok = await verifyPassword(body.password, user?.passwordHash);
    if (!user || !ok) {
      writeAudit(db, logger, {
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
    writeAudit(db, logger, {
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
  router.post('/logout', (req, res) => {
    let user = null;
    try {
      user = resolveUser(req, db, config);
    } catch {
      user = null;
    }
    clearAuthCookie(res, config);
    if (user) {
      writeAudit(db, logger, { userId: user.id, action: 'auth.logout', entity: 'User', entityId: user.id, ip: clientIp(req) });
    }
    res.json({ ok: true });
  });

  return router;
}

/** GET /api/me -> { user, disclaimer } (requires auth; mounted behind requireAuth). */
export function meHandler(_req, res) {
  res.json({ user: serializeUser(currentUser(res)), disclaimer: DISCLAIMER });
}
