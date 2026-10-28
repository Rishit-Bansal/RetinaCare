/**
 * Authentication and authorisation.
 *
 * Sessions are stateless JWTs (HS256) stored in the httpOnly cookie `rop_token` (sameSite=lax, secure in
 * production). Each authenticated request re-loads the user, so deleted users or changed roles take
 * effect immediately. A `Authorization: Bearer <token>` header is also accepted for scripted clients.
 */
import bcrypt from 'bcryptjs';
import jwt from 'jsonwebtoken';
import { AUTH_COOKIE } from './constants.js';
import { forbidden, unauthorized } from './errors.js';

export const BCRYPT_ROUNDS = 10;

export function hashPassword(password, rounds = BCRYPT_ROUNDS) {
  return bcrypt.hash(password, rounds);
}

let dummyHash;

/**
 * Compare a password with a stored hash. When the user does not exist, compare against a dummy hash
 * anyway so that response timing does not reveal which e-mail addresses are registered.
 */
export async function verifyPassword(password, hash) {
  if (!hash) {
    dummyHash ??= bcrypt.hash('not-a-real-password', BCRYPT_ROUNDS);
    await bcrypt.compare(password, await dummyHash);
    return false;
  }
  return bcrypt.compare(password, hash);
}

export function signToken(user, config) {
  return jwt.sign({ sub: user.id, role: user.role }, config.jwtSecret, {
    algorithm: 'HS256',
    expiresIn: Math.round(config.jwtTtlHours * 3600),
  });
}

/** Payload `{ sub, role }` of a valid token, or null. */
export function verifyToken(token, config) {
  try {
    const decoded = jwt.verify(token, config.jwtSecret, { algorithms: ['HS256'] });
    if (typeof decoded !== 'object' || decoded === null || typeof decoded.sub !== 'string') return null;
    return { sub: decoded.sub, role: decoded.role ?? 'WORKER' };
  } catch {
    return null;
  }
}

export function cookieOptions(config) {
  return {
    httpOnly: true,
    sameSite: 'lax',
    secure: config.cookieSecure,
    path: '/',
    maxAge: Math.round(config.jwtTtlHours * 3600 * 1000),
  };
}

export function setAuthCookie(res, token, config) {
  res.cookie(AUTH_COOKIE, token, cookieOptions(config));
}

export function clearAuthCookie(res, config) {
  const { maxAge: _maxAge, ...opts } = cookieOptions(config);
  res.clearCookie(AUTH_COOKIE, opts);
}

function tokenFrom(req) {
  const fromCookie = req.cookies?.[AUTH_COOKIE];
  if (typeof fromCookie === 'string' && fromCookie.length > 0) return fromCookie;
  const header = req.headers.authorization;
  if (header?.startsWith('Bearer ')) return header.slice(7).trim() || null;
  return null;
}

/** The signed-in user `{ id, email, name, role, createdAt }` (set by `requireAuth`). */
export function currentUser(res) {
  const user = res.locals.user;
  if (!user) throw unauthorized();
  return user;
}

/** Resolve the user for a request without failing (null when not signed in). */
export function resolveUser(req, db, config) {
  const token = tokenFrom(req);
  if (!token) return null;
  const payload = verifyToken(token, config);
  if (!payload) return null;
  const row = db.prepare('SELECT id, email, name, role, createdAt FROM "User" WHERE id = ?').get(payload.sub);
  return row ? { id: row.id, email: row.email, name: row.name, role: row.role, createdAt: row.createdAt } : null;
}

/** Reject requests without a valid session (401). */
export function requireAuth(db, config) {
  return (req, res, next) => {
    const user = resolveUser(req, db, config);
    if (!user) {
      next(unauthorized());
      return;
    }
    res.locals.user = user;
    next();
  };
}

/** Allow only the given roles (ADMIN is always allowed). Must run after `requireAuth`. */
export function requireRole(...roles) {
  return (_req, res, next) => {
    const user = res.locals.user;
    if (!user) next(unauthorized());
    else if (user.role === 'ADMIN' || roles.includes(user.role)) next();
    else next(forbidden());
  };
}
