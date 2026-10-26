/**
 * Environment configuration, validated with zod.
 *
 * Relative filesystem paths (STORAGE_DIR, MODEL_CARD_PATH, DEMO_IMAGES_PATH) are resolved against the
 * repository root (the parent of `api/`), matching docs/INTERFACES.md section 8 where
 * `STORAGE_DIR=data/uploads` is given relative to the repo root. The default storage directory
 * therefore is `<repo>/data/uploads` (= `../data/uploads` seen from `api/`).
 */
import fs from 'node:fs';
import path from 'node:path';
import { z } from 'zod';

/** Walk up from this file until the api package.json is found (works from src/ and dist/). */
function findApiRoot(start: string): string {
  let dir = start;
  for (let i = 0; i < 6; i += 1) {
    const pkg = path.join(dir, 'package.json');
    if (fs.existsSync(pkg)) {
      try {
        const name = (JSON.parse(fs.readFileSync(pkg, 'utf8')) as { name?: string }).name;
        if (name === 'rop-screening-api') return dir;
      } catch {
        /* keep walking */
      }
    }
    const parent = path.dirname(dir);
    if (parent === dir) break;
    dir = parent;
  }
  return path.resolve(start, '..');
}

export const API_ROOT = findApiRoot(__dirname);
export const REPO_ROOT = path.resolve(API_ROOT, '..');

/** Development-only fallback secret. Refused when NODE_ENV=production. */
export const DEV_JWT_SECRET = 'dev-only-insecure-jwt-secret-change-me';

const boolFromEnv = z
  .enum(['true', 'false', '1', '0'])
  .transform((v) => v === 'true' || v === '1');

const EnvSchema = z.object({
  NODE_ENV: z.enum(['development', 'test', 'production']).default('development'),
  PORT: z.coerce.number().int().min(1).max(65535).default(4000),
  DATABASE_URL: z
    .string()
    .regex(/^postgres(ql)?:\/\//, 'DATABASE_URL must be a postgresql:// URL')
    .default('postgresql://rop:rop@localhost:5433/rop'),
  ML_URL: z.url().default('http://127.0.0.1:8000'), // 127.0.0.1, not localhost: avoids Windows IPv6-first lookup delays
  ML_TIMEOUT_MS: z.coerce.number().int().positive().default(120_000),
  JWT_SECRET: z.string().min(16, 'JWT_SECRET must be at least 16 characters').optional(),
  JWT_TTL_HOURS: z.coerce.number().positive().max(24 * 30).default(12),
  STORAGE_DIR: z.string().min(1).default('data/uploads'),
  MODEL_CARD_PATH: z.string().min(1).default('models/model_card.json'),
  DEMO_IMAGES_PATH: z.string().min(1).default('data/interim/demo_images.json'),
  CORS_ORIGIN: z.string().min(1).default('http://localhost:5173'),
  COOKIE_SECURE: boolFromEnv.optional(),
  LOG_LEVEL: z.enum(['fatal', 'error', 'warn', 'info', 'debug', 'trace', 'silent']).optional(),
  RATE_LIMIT_WINDOW_MS: z.coerce.number().int().positive().default(15 * 60 * 1000),
  RATE_LIMIT_MAX: z.coerce.number().int().positive().default(1000),
  LOGIN_RATE_LIMIT_MAX: z.coerce.number().int().positive().default(10),
  TRUST_PROXY: z.string().max(200).optional(),
});

export type RawEnv = z.infer<typeof EnvSchema>;

export interface AppConfig {
  nodeEnv: RawEnv['NODE_ENV'];
  port: number;
  databaseUrl: string;
  mlUrl: string;
  mlTimeoutMs: number;
  jwtSecret: string;
  jwtSecretIsDefault: boolean;
  jwtTtlHours: number;
  storageDir: string;
  modelCardPath: string;
  demoImagesPath: string;
  corsOrigins: string[];
  cookieSecure: boolean;
  logLevel: NonNullable<RawEnv['LOG_LEVEL']>;
  rateLimitWindowMs: number;
  rateLimitMax: number;
  loginRateLimitMax: number;
  /**
   * Express `trust proxy` setting. Default false: the client address (used for rate limiting and the audit
   * log) is the TCP peer, so a client cannot pick its own rate-limit key with an X-Forwarded-For header.
   * Behind a reverse proxy that appends the real client address (e.g. infra/nginx.conf) set TRUST_PROXY to
   * the number of proxy hops ("1"), or to the proxy's address/subnet.
   */
  trustProxy: boolean | number | string;
}

/** TRUST_PROXY: unset/"false"/"0" -> false, "true" -> true, a hop count -> number, else addresses/subnets. */
export function parseTrustProxy(v: string | undefined): boolean | number | string {
  if (v === undefined) return false;
  const t = v.trim().toLowerCase();
  if (t === '' || t === 'false' || t === '0') return false;
  if (t === 'true') return true;
  if (/^\d+$/.test(t)) return Number(t);
  return v.trim();
}

/** Resolve a possibly-relative path against the repository root. */
export function resolveFromRepo(p: string): string {
  return path.isAbsolute(p) ? path.normalize(p) : path.resolve(REPO_ROOT, p);
}

export class ConfigError extends Error {}

/**
 * Parse and validate configuration from an env-like object.
 * Empty strings are treated as "not set" so that `FOO=` in a .env file falls back to the default.
 */
export function loadConfig(env: NodeJS.ProcessEnv = process.env): AppConfig {
  const cleaned: Record<string, string> = {};
  for (const [k, v] of Object.entries(env)) {
    if (typeof v === 'string' && v.trim() !== '') cleaned[k] = v.trim();
  }
  const parsed = EnvSchema.safeParse(cleaned);
  if (!parsed.success) {
    const msg = parsed.error.issues.map((i) => `${i.path.join('.')}: ${i.message}`).join('; ');
    throw new ConfigError(`Invalid environment configuration: ${msg}`);
  }
  const e = parsed.data;
  if (e.NODE_ENV === 'production' && !e.JWT_SECRET) {
    throw new ConfigError('JWT_SECRET must be set when NODE_ENV=production');
  }
  return {
    nodeEnv: e.NODE_ENV,
    port: e.PORT,
    databaseUrl: e.DATABASE_URL,
    mlUrl: e.ML_URL.replace(/\/+$/, ''),
    mlTimeoutMs: e.ML_TIMEOUT_MS,
    jwtSecret: e.JWT_SECRET ?? DEV_JWT_SECRET,
    jwtSecretIsDefault: !e.JWT_SECRET,
    jwtTtlHours: e.JWT_TTL_HOURS,
    storageDir: resolveFromRepo(e.STORAGE_DIR),
    modelCardPath: resolveFromRepo(e.MODEL_CARD_PATH),
    demoImagesPath: resolveFromRepo(e.DEMO_IMAGES_PATH),
    corsOrigins: e.CORS_ORIGIN.split(',').map((s) => s.trim()).filter(Boolean),
    cookieSecure: e.COOKIE_SECURE ?? e.NODE_ENV === 'production',
    logLevel: e.LOG_LEVEL ?? (e.NODE_ENV === 'test' ? 'silent' : 'info'),
    rateLimitWindowMs: e.RATE_LIMIT_WINDOW_MS,
    rateLimitMax: e.RATE_LIMIT_MAX,
    loginRateLimitMax: e.LOGIN_RATE_LIMIT_MAX,
    trustProxy: parseTrustProxy(e.TRUST_PROXY),
  };
}

/**
 * Load `api/.env` into process.env (existing variables win) unless running tests.
 * Uses Node's built-in loader, so no dotenv dependency is needed.
 */
export function loadDotEnv(env: NodeJS.ProcessEnv = process.env): void {
  if (env.NODE_ENV === 'test') return;
  const file = path.join(API_ROOT, '.env');
  if (fs.existsSync(file)) process.loadEnvFile(file);
}
