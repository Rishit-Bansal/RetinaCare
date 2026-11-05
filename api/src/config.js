/**
 * Environment configuration, checked by hand (no schema library).
 *
 * Relative filesystem paths (DATABASE_FILE, STORAGE_DIR, MODEL_CARD_PATH, DEMO_IMAGES_PATH) are resolved
 * against the repository root (the parent of `api/`), matching docs/INTERFACES.md section 8 where
 * `STORAGE_DIR=data/uploads` is given relative to the repo root. The default storage directory
 * therefore is `<repo>/data/uploads` and the default database file `<repo>/data/app.sqlite`.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

export const API_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
export const REPO_ROOT = path.resolve(API_ROOT, '..');

/** Development-only fallback secret. Refused when NODE_ENV=production. */
export const DEV_JWT_SECRET = 'dev-only-insecure-jwt-secret-change-me';

const NODE_ENVS = ['development', 'test', 'production'];
export const LOG_LEVELS = ['fatal', 'error', 'warn', 'info', 'debug', 'trace', 'silent'];

export class ConfigError extends Error {}

/** TRUST_PROXY: unset/"false"/"0" -> false, "true" -> true, a hop count -> number, else addresses/subnets. */
export function parseTrustProxy(v) {
  if (v === undefined) return false;
  const t = v.trim().toLowerCase();
  if (t === '' || t === 'false' || t === '0') return false;
  if (t === 'true') return true;
  if (/^\d+$/.test(t)) return Number(t);
  return v.trim();
}

/** Resolve a possibly-relative path against the repository root. */
export function resolveFromRepo(p) {
  return path.isAbsolute(p) ? path.normalize(p) : path.resolve(REPO_ROOT, p);
}

/**
 * Reads typed values from an env-like object and remembers every problem, so that one error can list
 * all invalid variables at once.
 */
function envReader(env) {
  const problems = [];
  const get = (key) => env[key];
  return {
    problems,
    string(key, def, { min = 1, max = Infinity } = {}) {
      const v = get(key);
      if (v === undefined) return def;
      if (v.length < min) problems.push(`${key}: must be at least ${min} characters`);
      else if (v.length > max) problems.push(`${key}: must be at most ${max} characters`);
      return v;
    },
    oneOf(key, def, allowed) {
      const v = get(key);
      if (v === undefined) return def;
      if (!allowed.includes(v)) problems.push(`${key}: must be one of ${allowed.join(', ')}`);
      return v;
    },
    number(key, def, { int = false, min = -Infinity, max = Infinity, positive = false } = {}) {
      const v = get(key);
      if (v === undefined) return def;
      const n = Number(v);
      if (!Number.isFinite(n)) problems.push(`${key}: must be a number`);
      else if (int && !Number.isInteger(n)) problems.push(`${key}: must be a whole number`);
      else if (positive && n <= 0) problems.push(`${key}: must be greater than 0`);
      else if (n < min) problems.push(`${key}: must be at least ${min}`);
      else if (n > max) problems.push(`${key}: must be at most ${max}`);
      return n;
    },
    url(key, def) {
      const v = get(key);
      if (v === undefined) return def;
      try {
        const u = new URL(v);
        if (u.protocol !== 'http:' && u.protocol !== 'https:') throw new Error('protocol');
      } catch {
        problems.push(`${key}: must be an http(s) URL`);
      }
      return v;
    },
    bool(key) {
      const v = get(key);
      if (v === undefined) return undefined;
      if (!['true', 'false', '1', '0'].includes(v)) {
        problems.push(`${key}: must be true, false, 1 or 0`);
        return undefined;
      }
      return v === 'true' || v === '1';
    },
  };
}

/**
 * Parse and check configuration from an env-like object.
 * Empty strings are treated as "not set" so that `FOO=` in a .env file falls back to the default.
 */
export function loadConfig(env = process.env) {
  const cleaned = {};
  for (const [k, v] of Object.entries(env)) {
    if (typeof v === 'string' && v.trim() !== '') cleaned[k] = v.trim();
  }
  const r = envReader(cleaned);
  const nodeEnv = r.oneOf('NODE_ENV', 'development', NODE_ENVS);
  const config = {
    nodeEnv,
    port: r.number('PORT', 4000, { int: true, min: 1, max: 65535 }),
    databaseFile: r.string('DATABASE_FILE', 'data/app.sqlite'),
    // 127.0.0.1, not localhost: avoids Windows IPv6-first lookup delays.
    mlUrl: r.url('ML_URL', 'http://127.0.0.1:8000'),
    mlTimeoutMs: r.number('ML_TIMEOUT_MS', 120_000, { int: true, positive: true }),
    jwtSecret: r.string('JWT_SECRET', undefined, { min: 16 }),
    jwtTtlHours: r.number('JWT_TTL_HOURS', 12, { positive: true, max: 24 * 30 }),
    storageDir: r.string('STORAGE_DIR', 'data/uploads'),
    modelCardPath: r.string('MODEL_CARD_PATH', 'models/model_card.json'),
    demoImagesPath: r.string('DEMO_IMAGES_PATH', 'data/interim/demo_images.json'),
    corsOrigin: r.string('CORS_ORIGIN', 'http://localhost:5173'),
    cookieSecure: r.bool('COOKIE_SECURE'),
    logLevel: r.oneOf('LOG_LEVEL', undefined, LOG_LEVELS),
    rateLimitWindowMs: r.number('RATE_LIMIT_WINDOW_MS', 15 * 60 * 1000, { int: true, positive: true }),
    rateLimitMax: r.number('RATE_LIMIT_MAX', 1000, { int: true, positive: true }),
    loginRateLimitMax: r.number('LOGIN_RATE_LIMIT_MAX', 10, { int: true, positive: true }),
    trustProxy: r.string('TRUST_PROXY', undefined, { max: 200 }),
    allowSignup: r.bool('ALLOW_SIGNUP'),
    allowGuest: r.bool('ALLOW_GUEST'),
  };
  if (r.problems.length) throw new ConfigError(`Invalid environment configuration: ${r.problems.join('; ')}`);
  if (nodeEnv === 'production' && !config.jwtSecret) {
    throw new ConfigError('JWT_SECRET must be set when NODE_ENV=production');
  }
  return {
    nodeEnv,
    port: config.port,
    databaseFile: config.databaseFile === ':memory:' ? ':memory:' : resolveFromRepo(config.databaseFile),
    mlUrl: config.mlUrl.replace(/\/+$/, ''),
    mlTimeoutMs: config.mlTimeoutMs,
    jwtSecret: config.jwtSecret ?? DEV_JWT_SECRET,
    jwtSecretIsDefault: !config.jwtSecret,
    jwtTtlHours: config.jwtTtlHours,
    storageDir: resolveFromRepo(config.storageDir),
    modelCardPath: resolveFromRepo(config.modelCardPath),
    demoImagesPath: resolveFromRepo(config.demoImagesPath),
    corsOrigins: config.corsOrigin.split(',').map((s) => s.trim()).filter(Boolean),
    cookieSecure: config.cookieSecure ?? nodeEnv === 'production',
    logLevel: config.logLevel ?? (nodeEnv === 'test' ? 'silent' : 'info'),
    rateLimitWindowMs: config.rateLimitWindowMs,
    rateLimitMax: config.rateLimitMax,
    loginRateLimitMax: config.loginRateLimitMax,
    /** Self-service sign-up (POST /api/auth/register); on unless ALLOW_SIGNUP=false. */
    allowSignup: config.allowSignup ?? true,
    /**
     * "Continue as guest" (POST /api/auth/guest, a shared health-worker account). Default: on, except with
     * NODE_ENV=production, where it must be turned on with ALLOW_GUEST=true.
     */
    allowGuest: config.allowGuest ?? nodeEnv !== 'production',
    /**
     * Express `trust proxy` setting. Default false: the client address (used for rate limiting and the audit
     * log) is the TCP peer, so a client cannot pick its own rate-limit key with an X-Forwarded-For header.
     * Behind a reverse proxy that appends the real client address (e.g. infra/nginx.conf) set TRUST_PROXY to
     * the number of proxy hops ("1"), or to the proxy's address/subnet.
     */
    trustProxy: parseTrustProxy(config.trustProxy),
  };
}

/**
 * Load `api/.env` into process.env (existing variables win) unless running tests.
 * Uses Node's built-in loader, so no dotenv dependency is needed.
 */
export function loadDotEnv(env = process.env) {
  if (env.NODE_ENV === 'test') return;
  const file = path.join(API_ROOT, '.env');
  if (fs.existsSync(file)) process.loadEnvFile(file);
}
