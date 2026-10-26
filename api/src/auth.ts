/**
 * Authentication and authorisation.
 *
 * Sessions are stateless JWTs (HS256) stored in the httpOnly cookie `rop_token` (sameSite=lax, secure in
 * production). Each authenticated request re-loads the user, so deleted users or changed roles take
 * effect immediately. A `Authorization: Bearer <token>` header is also accepted for scripted clients.
 */
import bcrypt from 'bcryptjs';
import type { CookieOptions, NextFunction, Request, RequestHandler, Response } from 'express';
import jwt from 'jsonwebtoken';
import type { AppConfig } from './config';
import { AUTH_COOKIE, type RoleCode } from './constants';
import type { PrismaClient } from './db';
import { forbidden, unauthorized } from './errors';

export interface AuthUser {
  id: string;
  email: string;
  name: string;
  role: RoleCode;
  createdAt: Date;
}

interface TokenPayload {
  sub: string;
  role: RoleCode;
}

export const BCRYPT_ROUNDS = 10;

export function hashPassword(password: string, rounds = BCRYPT_ROUNDS): Promise<string> {
  return bcrypt.hash(password, rounds);
}

let dummyHash: Promise<string> | undefined;

/**
 * Compare a password with a stored hash. When the user does not exist, compare against a dummy hash
 * anyway so that response timing does not reveal which e-mail addresses are registered.
 */
export async function verifyPassword(password: string, hash: string | null | undefined): Promise<boolean> {
  if (!hash) {
    dummyHash ??= bcrypt.hash('not-a-real-password', BCRYPT_ROUNDS);
    await bcrypt.compare(password, await dummyHash);
    return false;
  }
  return bcrypt.compare(password, hash);
}

export function signToken(user: Pick<AuthUser, 'id' | 'role'>, config: AppConfig): string {
  const payload: TokenPayload = { sub: user.id, role: user.role };
  return jwt.sign(payload, config.jwtSecret, { algorithm: 'HS256', expiresIn: Math.round(config.jwtTtlHours * 3600) });
}

export function verifyToken(token: string, config: AppConfig): TokenPayload | null {
  try {
    const decoded = jwt.verify(token, config.jwtSecret, { algorithms: ['HS256'] });
    if (typeof decoded !== 'object' || decoded === null || typeof decoded.sub !== 'string') return null;
    return { sub: decoded.sub, role: (decoded as { role?: RoleCode }).role ?? 'WORKER' };
  } catch {
    return null;
  }
}

export function cookieOptions(config: AppConfig): CookieOptions {
  return {
    httpOnly: true,
    sameSite: 'lax',
    secure: config.cookieSecure,
    path: '/',
    maxAge: Math.round(config.jwtTtlHours * 3600 * 1000),
  };
}

export function setAuthCookie(res: Response, token: string, config: AppConfig): void {
  res.cookie(AUTH_COOKIE, token, cookieOptions(config));
}

export function clearAuthCookie(res: Response, config: AppConfig): void {
  const { maxAge: _maxAge, ...opts } = cookieOptions(config);
  res.clearCookie(AUTH_COOKIE, opts);
}

function tokenFrom(req: Request): string | null {
  const cookies = (req as Request & { cookies?: Record<string, unknown> }).cookies;
  const fromCookie = cookies?.[AUTH_COOKIE];
  if (typeof fromCookie === 'string' && fromCookie.length > 0) return fromCookie;
  const header = req.headers.authorization;
  if (header?.startsWith('Bearer ')) return header.slice(7).trim() || null;
  return null;
}

/** The signed-in user (set by `requireAuth`). */
export function currentUser(res: Response): AuthUser {
  const user = res.locals.user as AuthUser | undefined;
  if (!user) throw unauthorized();
  return user;
}

/** Resolve the user for a request without failing (null when not signed in). */
export async function resolveUser(req: Request, prisma: PrismaClient, config: AppConfig): Promise<AuthUser | null> {
  const token = tokenFrom(req);
  if (!token) return null;
  const payload = verifyToken(token, config);
  if (!payload) return null;
  const user = await prisma.user.findUnique({
    where: { id: payload.sub },
    select: { id: true, email: true, name: true, role: true, createdAt: true },
  });
  return user ?? null;
}

/** Reject requests without a valid session (401). */
export function requireAuth(prisma: PrismaClient, config: AppConfig): RequestHandler {
  return (req: Request, res: Response, next: NextFunction) => {
    resolveUser(req, prisma, config)
      .then((user) => {
        if (!user) {
          next(unauthorized());
          return;
        }
        res.locals.user = user;
        next();
      })
      .catch(next);
  };
}

/** Allow only the given roles (ADMIN is always allowed). Must run after `requireAuth`. */
export function requireRole(...roles: RoleCode[]): RequestHandler {
  return (_req, res, next) => {
    const user = res.locals.user as AuthUser | undefined;
    if (!user) {
      next(unauthorized());
      return;
    }
    if (user.role === 'ADMIN' || roles.includes(user.role)) {
      next();
      return;
    }
    next(forbidden());
  };
}
