/**
 * API entry point: `npm run dev` (tsx watch) or `npm start` (node dist/index.js).
 * Listens on PORT (default 4000). Screening support only. Not a diagnosis.
 */
import type { Server } from 'node:http';
import { createApp } from './app';
import { loadConfig, loadDotEnv } from './config';
import { DISCLAIMER } from './constants';
import { createPrisma } from './db';
import { createLogger } from './logger';
import { HttpMlClient } from './services/ml';
import { LocalStorage } from './storage';

async function main(): Promise<void> {
  loadDotEnv();
  const config = loadConfig();
  const logger = createLogger(config.logLevel);
  if (config.jwtSecretIsDefault) {
    logger.warn('JWT_SECRET is not set: using the insecure development default. Set JWT_SECRET outside local development.');
  }
  const prisma = createPrisma(config.databaseUrl);
  const storage = new LocalStorage(config.storageDir);
  const ml = new HttpMlClient(config.mlUrl, config.mlTimeoutMs);
  const app = createApp({ config, prisma, storage, ml, logger });

  try {
    await prisma.$connect();
  } catch (err) {
    logger.warn(
      { err },
      `Database not reachable at start-up (${config.databaseUrl.replace(/\/\/[^@]*@/, '//***@')}). ` +
        'Start it with "npm run db:start" and apply migrations with "npm run db:migrate". Requests will retry.',
    );
  }

  const server: Server = app.listen(config.port, () => {
    logger.info(
      { port: config.port, mlUrl: config.mlUrl, storageDir: config.storageDir, corsOrigins: config.corsOrigins },
      `ROP screening API listening on http://localhost:${config.port}/api — ${DISCLAIMER}`,
    );
  });
  server.requestTimeout = Math.max(config.mlTimeoutMs * 4 + 30_000, 300_000);

  let closing = false;
  const shutdown = (signal: string) => {
    if (closing) return;
    closing = true;
    logger.info({ signal }, 'shutting down');
    const force = setTimeout(() => process.exit(1), 10_000);
    force.unref();
    server.close(() => {
      prisma
        .$disconnect()
        .catch(() => undefined)
        .finally(() => process.exit(0));
    });
  };
  for (const sig of ['SIGINT', 'SIGTERM', 'SIGBREAK'] as const) process.on(sig, () => shutdown(sig));
}

main().catch((err: unknown) => {
  console.error(err instanceof Error ? err.message : err);
  process.exit(1);
});
