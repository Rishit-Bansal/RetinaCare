/**
 * Auth routes: POST /api/auth/register, POST /api/auth/login, POST /api/auth/guest, POST /api/auth/logout, GET /api/me
 * (and GET /api/auth/me). Register, login, guest and me carry the disclaimer.
 */
import crypto from 'node:crypto';
import { Router } from 'express';
import { clearAuthCookie, currentUser, hashPassword, resolveUser, setAuthCookie, signToken, verifyPassword } from '../auth.js';
import { DISCLAIMER, GUEST_EMAIL, GUEST_NAME } from '../constants.js';
import { newId, nowIso, isUniqueViolation } from '../db.js';
import { HttpError } from '../errors.js';
import { clientIp, writeAudit } from '../services/audit.js';
import { serializeUser } from '../services/serialize.js';
import { FieldError, string, validate } from '../validation.js';

/** Same pattern as the e-mail check used before (letters, digits and . _ ' + - before the @, a dotted domain). */
const EMAIL = /^(?!\.)(?!.*\.\.)([A-Za-z0-9_'+\-.]*)[A-Za-z0-9_+-]@([A-Za-z0-9][A-Za-z0-9-]*\.)+[A-Za-z]{2,}$/;

const email = (v) => {
  const e = string({ lowerCase: true, max: 254 })(v);
  if (!EMAIL.test(e)) throw new FieldError('Enter a valid e-mail address');
  return e;
};

const loginFields = {
  email,
  password: string({ trim: false, min: 1, max: 256, minMessage: 'Enter your password' }),
};

export const PASSWORD_MIN = 8;

const registerFields = {
  name: string({ min: 1, max: 100, minMessage: 'Enter your name', maxMessage: 'Use at most 100 characters' }),
  email,
  password: string({
    trim: false,
    min: PASSWORD_MIN,
    max: 256,
    minMessage: `Use at least ${PASSWORD_MIN} characters`,
    maxMessage: 'Use at most 256 characters',
  }),
};

export function authRouter(deps, loginLimiter, registerLimiter, guestLimiter = registerLimiter) {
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
   * Self-service sign-up. New accounts always get the WORKER role (specialist and admin accounts are created by
   * an administrator or the seed script). Signs the new user in, like login. Disabled with ALLOW_SIGNUP=false.
   */
  router.post('/register', registerLimiter, async (req, res) => {
    if (!config.allowSignup) throw new HttpError(403, 'SIGNUP_DISABLED', 'Sign-up is turned off. Ask an administrator for an account.');
    const body = validate(req.body, registerFields);
    const taken = () => new HttpError(409, 'EMAIL_TAKEN', 'An account with this e-mail already exists. Sign in instead.');
    if (db.prepare('SELECT 1 FROM "User" WHERE email = ?').get(body.email)) throw taken();
    const user = { id: newId(), email: body.email, name: body.name, role: 'WORKER', createdAt: nowIso() };
    const passwordHash = await hashPassword(body.password);
    try {
      db.prepare('INSERT INTO "User" (id, email, name, passwordHash, role, createdAt) VALUES (?, ?, ?, ?, ?, ?)').run(
        user.id, user.email, user.name, passwordHash, user.role, user.createdAt,
      );
    } catch (err) {
      if (isUniqueViolation(err)) throw taken(); // registered at the same moment by another request
      throw err;
    }
    setAuthCookie(res, signToken(user, config), config);
    writeAudit(db, logger, {
      userId: user.id,
      action: 'auth.register',
      entity: 'User',
      entityId: user.id,
      meta: { email: user.email, role: user.role },
      ip: clientIp(req),
    });
    res.status(201).json({ user: serializeUser(user), disclaimer: DISCLAIMER });
  });

  /**
   * "Continue as guest": signs in the shared guest account (WORKER role), creating it on first use. Everyone who
   * continues as a guest shares that account; like every worker it sees all babies and screenings. Its password
   * hash is of a random secret that is never kept, and its e-mail fails the e-mail check, so password sign-in can
   * never reach it. Off with ALLOW_GUEST=false (and by default in production). Every call counts towards its own
   * rate limit.
   *
   * The request must be JSON (the web app sends `{}`): a cross-site page cannot send a JSON POST without a CORS
   * preflight, so it cannot submit a form that silently swaps a signed-in user's session for the guest one (login
   * CSRF). /auth/login gets the same protection from its JSON body.
   */
  router.post('/guest', guestLimiter, async (req, res) => {
    if (!config.allowGuest) throw new HttpError(403, 'GUEST_DISABLED', 'Guest access is turned off. Sign in with an account.');
    if (!req.is('application/json')) throw new HttpError(415, 'JSON_REQUIRED', 'Send the request as JSON.');
    const find = () => db.prepare('SELECT * FROM "User" WHERE email = ?').get(GUEST_EMAIL);
    let user = find();
    if (!user) {
      user = { id: newId(), email: GUEST_EMAIL, name: GUEST_NAME, role: 'WORKER', createdAt: nowIso() };
      const passwordHash = await hashPassword(crypto.randomBytes(32).toString('hex'));
      try {
        db.prepare('INSERT INTO "User" (id, email, name, passwordHash, role, createdAt) VALUES (?, ?, ?, ?, ?, ?)').run(
          user.id, user.email, user.name, passwordHash, user.role, user.createdAt,
        );
      } catch (err) {
        if (!isUniqueViolation(err)) throw err;
        user = find(); // created at the same moment by another request
      }
    }
    setAuthCookie(res, signToken(user, config), config);
    writeAudit(db, logger, {
      userId: user.id,
      action: 'auth.guest',
      entity: 'User',
      entityId: user.id,
      meta: { role: user.role },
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
