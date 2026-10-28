/**
 * API entry point: `npm start` (node src/index.js) or `npm run dev` (node --watch).
 * Listens on PORT (default 4000). Screening support only. Not a diagnosis.
 */
import { createApp } from './app.js';
import { loadConfig, loadDotEnv } from './config.js';
import { DISCLAIMER } from './constants.js';
import { openDatabase } from './db.js';
import { createLogger } from './logger.js';
import { HttpMlClient } from './services/ml.js';
import { LocalStorage } from './storage/local.js';

function main() {
  loadDotEnv();
  const config = loadConfig();
  const logger = createLogger(config.logLevel);
  if (config.jwtSecretIsDefault) {
    logger.warn('JWT_SECRET is not set: using the insecure development default. Set JWT_SECRET outside local development.');
  }
  const db = openDatabase(config.databaseFile);
  const storage = new LocalStorage(config.storageDir);
  const ml = new HttpMlClient(config.mlUrl, config.mlTimeoutMs);
  const app = createApp({ config, db, storage, ml, logger });

  const server = app.listen(config.port, () => {
    logger.info(`ROP screening API listening on http://localhost:${config.port}/api — ${DISCLAIMER}`);
    logger.info(`database ${config.databaseFile} · ML service ${config.mlUrl} · storage ${config.storageDir}`);
  });
  server.on('error', (err) => {
    logger.error(`could not listen on port ${config.port}: ${err.message}`);
    process.exit(1);
  });
  // Up to four photos are analysed one after another, so a screening upload may take a while.
  server.requestTimeout = Math.max(config.mlTimeoutMs * 4 + 30_000, 300_000);

  let closing = false;
  const shutdown = (signal) => {
    if (closing) return;
    closing = true;
    logger.info(`shutting down (${signal})`);
    const force = setTimeout(() => process.exit(1), 10_000);
    force.unref();
    server.close(() => {
      try {
        db.close();
      } catch {
        /* already closed */
      }
      process.exit(0);
    });
  };
  for (const sig of ['SIGINT', 'SIGTERM', 'SIGBREAK']) process.on(sig, () => shutdown(sig));
}

try {
  main();
} catch (err) {
  console.error(err instanceof Error ? err.message : err);
  process.exit(1);
}
