/**
 * Minimal console logger and request logger. Only method, path, status and duration are logged for a
 * request (never headers, cookies or bodies), so secrets cannot end up in the log.
 */
const RANK = { trace: 10, debug: 20, info: 30, warn: 40, error: 50, fatal: 60, silent: Infinity };

/** Logger with error / warn / info / debug methods: `logger.warn('message', optionalDetails)`. */
export function createLogger(level = 'info') {
  // "fatal" and "trace" are accepted as aliases of "error" and "debug" (api/.env.example).
  const alias = { fatal: 'error', trace: 'debug' };
  const min = RANK[alias[level] ?? level] ?? RANK.info;
  const write = (name, out) => (message, details) => {
    if (RANK[name] < min) return;
    const extra = details instanceof Error ? details.stack : details?.err instanceof Error ? details.err.stack : details;
    const line = `${new Date().toISOString()} ${name.toUpperCase()} [rop-api] ${message}`;
    if (extra === undefined) out(line);
    else out(line, typeof extra === 'string' ? `\n${extra}` : extra);
  };
  return {
    error: write('error', console.error),
    warn: write('warn', console.warn),
    info: write('info', console.log),
    debug: write('debug', console.log),
  };
}

/** Logs one line per finished request (GET /api/health is skipped, it is polled often). */
export function requestLogger(logger) {
  return (req, res, next) => {
    const started = Date.now();
    res.on('finish', () => {
      if (req.originalUrl === '/api/health') return;
      const line = `${req.method} ${req.originalUrl.split('?')[0]} ${res.statusCode} ${Date.now() - started} ms`;
      if (res.statusCode >= 500) logger.error(line);
      else if (res.statusCode >= 400) logger.warn(line);
      else logger.info(line);
    });
    next();
  };
}
