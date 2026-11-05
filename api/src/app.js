/**
 * Express application factory (no network listening here, so tests can drive it with Supertest).
 *
 * deps = { config, db, storage, ml, logger } (see src/index.js; tests swap them).
 *
 * Middleware order: request logging -> security headers (helmet) -> X-Disclaimer header (every response) ->
 * CORS (credentials, CORS_ORIGIN) -> cookies -> JSON body -> general rate limit -> routes -> 404 -> JSON error handler.
 * All routes except POST /api/auth/login, POST /api/auth/logout and GET /api/health require a session.
 */
import cookieParser from 'cookie-parser';
import cors from 'cors';
import express from 'express';
import { rateLimit } from 'express-rate-limit';
import helmet from 'helmet';
import { requireAuth } from './auth.js';
import { DISCLAIMER } from './constants.js';
import { errorHandler, HttpError, notFoundHandler } from './errors.js';
import { requestLogger } from './logger.js';
import { authRouter, meHandler } from './routes/auth.js';
import { imagesRouter } from './routes/images.js';
import { patientsRouter } from './routes/patients.js';
import { screeningsRouter } from './routes/screenings.js';
import { statsHandler } from './routes/stats.js';
import { auditRouter, healthHandler, modelCardHandler } from './routes/system.js';

/** Sets `X-Disclaimer: Screening support only. Not a diagnosis.` on every response (CLAUDE.md B0.9). */
export function disclaimerHeader(_req, res, next) {
  res.setHeader('X-Disclaimer', DISCLAIMER);
  next();
}

function limiter(windowMs, limit, message, skipSuccessfulRequests = false) {
  return rateLimit({
    windowMs,
    limit,
    standardHeaders: 'draft-7',
    legacyHeaders: false,
    skipSuccessfulRequests,
    handler: (_req, _res, next) => next(new HttpError(429, 'RATE_LIMITED', message)),
  });
}

export function createApp(deps) {
  const { config, logger, db } = deps;
  const app = express();
  app.disable('x-powered-by');
  // Not 'loopback': the Vite /api proxy forwards client headers unchanged, so trusting it let any client choose
  // its rate-limit key via X-Forwarded-For. Configure TRUST_PROXY only behind a proxy that sets the header.
  app.set('trust proxy', config.trustProxy);

  app.use(requestLogger(logger));
  app.use(
    helmet({
      // The web app (localhost:5173) and the API (localhost:4000) are the same site; allow it to embed images.
      crossOriginResourcePolicy: { policy: 'same-site' },
    }),
  );
  app.use(disclaimerHeader);
  app.use(
    cors({
      origin: config.corsOrigins,
      credentials: true,
      methods: ['GET', 'POST', 'OPTIONS'],
      exposedHeaders: ['Content-Disposition', 'X-Model-Version', 'X-Demo-Mode', 'X-Disclaimer', 'X-Model-Card-Source'],
    }),
  );
  app.use(cookieParser());
  app.use(express.json({ limit: '100kb' }));

  const generalLimiter = limiter(config.rateLimitWindowMs, config.rateLimitMax, 'Too many requests. Please wait a moment.');
  // Brute-force protection: only failed sign-in attempts count towards the (much lower) login limit.
  const loginLimiter = limiter(
    config.rateLimitWindowMs,
    config.loginRateLimitMax,
    'Too many sign-in attempts. Please wait a few minutes and try again.',
    true,
  );

  // Every sign-up attempt counts (successful ones too), so accounts cannot be created in bulk.
  const registerLimiter = limiter(
    config.rateLimitWindowMs,
    config.loginRateLimitMax,
    'Too many sign-up attempts. Please wait a few minutes and try again.',
  );

  // Every guest sign-in counts too (each one writes an audit row); a session lasts JWT_TTL_HOURS, so people rarely
  // need more than one.
  const guestLimiter = limiter(
    config.rateLimitWindowMs,
    config.loginRateLimitMax,
    'Too many guest sign-ins. Please wait a few minutes and try again.',
  );

  const api = express.Router();
  api.get('/health', healthHandler(deps));
  api.use(generalLimiter);
  api.use('/auth', authRouter(deps, loginLimiter, registerLimiter, guestLimiter));

  const authed = requireAuth(db, config);
  api.get('/me', authed, meHandler);
  api.get('/auth/me', authed, meHandler);
  api.use('/patients', authed, patientsRouter(deps));
  api.use('/screenings', authed, screeningsRouter(deps));
  api.use('/images', authed, imagesRouter(deps));
  api.get('/model-card', authed, modelCardHandler(deps));
  api.get('/stats', authed, statsHandler(deps));
  api.use('/audit', authed, auditRouter(deps));

  app.use('/api', api);
  app.use(notFoundHandler);
  app.use(errorHandler(logger));
  return app;
}
