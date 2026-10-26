/**
 * `npm run db:start` — run an embedded PostgreSQL in the foreground (no Docker / system PostgreSQL needed).
 *
 * - Port 5433 (override: --port N or PGPORT), data directory <repo>/data/pg (override: --data-dir DIR or
 *   PGDATA_DIR; relative paths are resolved against the repo root).
 * - First run: initdb (superuser postgres/postgres, scram-sha-256, UTF8, listens on localhost only).
 * - Every run: ensures role rop/rop (LOGIN CREATEDB) and databases `rop` and `rop_test` exist.
 * - Idempotent: if a server for this data directory is already running, it is adopted.
 * - Stays in the foreground; Ctrl+C / SIGINT / SIGTERM / SIGBREAK shut it down cleanly (pg_ctl stop -m fast).
 *
 * Options: --port N, --data-dir DIR, --no-foreground (prepare, then stop and exit; useful for CI checks),
 *          --stop (cleanly stop a server running on the data directory, e.g. from another terminal;
 *          also `npm run db:stop`). On Windows a parent process can also send CTRL_BREAK (SIGBREAK).
 */
import path from 'node:path';
import { REPO_ROOT } from '../src/config';
import { PgCluster } from './pg-cluster';

interface Args {
  port: number;
  dataDir: string;
  foreground: boolean;
  stop: boolean;
}

function parseArgs(argv: string[]): Args {
  let port = Number.parseInt(process.env.PGPORT ?? '5433', 10);
  let dataDir = process.env.PGDATA_DIR ?? 'data/pg';
  let foreground = true;
  let stop = false;
  for (let i = 0; i < argv.length; i += 1) {
    const a = argv[i];
    if (a === '--port') port = Number.parseInt(argv[++i] ?? '', 10);
    else if (a?.startsWith('--port=')) port = Number.parseInt(a.slice(7), 10);
    else if (a === '--data-dir') dataDir = argv[++i] ?? dataDir;
    else if (a?.startsWith('--data-dir=')) dataDir = a.slice(11);
    else if (a === '--no-foreground') foreground = false;
    else if (a === '--stop') stop = true;
    else if (a === '--help' || a === '-h') {
      console.log('Usage: npm run db:start -- [--port 5433] [--data-dir data/pg] [--no-foreground | --stop]');
      process.exit(0);
    }
  }
  if (!Number.isInteger(port) || port < 1 || port > 65535) throw new Error(`Invalid port: ${port}`);
  return { port, dataDir: path.isAbsolute(dataDir) ? dataDir : path.resolve(REPO_ROOT, dataDir), foreground, stop };
}

async function main(): Promise<void> {
  const args = parseArgs(process.argv.slice(2));
  const cluster = new PgCluster({
    dataDir: args.dataDir,
    port: args.port,
    log: (line) => console.log(`[pg] ${line}`),
    onUnexpectedExit: (code) => {
      if (code === 0) {
        console.log('[db] PostgreSQL was stopped cleanly from outside (pg_ctl stop / npm run db:stop).');
        process.exit(0);
      }
      console.error(`[db] PostgreSQL exited unexpectedly (code ${code}).`);
      process.exit(1);
    },
  });

  if (args.stop) {
    const stopped = cluster.stopRunning();
    console.log(stopped ? `[db] PostgreSQL in ${args.dataDir} stopped cleanly.` : `[db] no PostgreSQL running in ${args.dataDir}.`);
    return;
  }

  let shuttingDown = false;
  const shutdown = async (signal: string) => {
    if (shuttingDown) return;
    shuttingDown = true;
    console.log(`[db] ${signal} received, stopping PostgreSQL ...`);
    try {
      await cluster.stop();
      console.log('[db] PostgreSQL stopped cleanly.');
      process.exit(0);
    } catch (err) {
      console.error('[db] error while stopping PostgreSQL:', err);
      process.exit(1);
    }
  };
  for (const sig of ['SIGINT', 'SIGTERM', 'SIGBREAK', 'SIGHUP'] as const) {
    process.on(sig, () => void shutdown(sig));
  }

  console.log(`[db] data directory: ${args.dataDir}`);
  if (await cluster.initialise()) console.log('[db] initialised a new PostgreSQL cluster.');

  const how = await cluster.start();
  console.log(how === 'adopted' ? `[db] PostgreSQL already running on port ${args.port}; adopted it.` : `[db] PostgreSQL started on port ${args.port}.`);

  await cluster.ensureRoleAndDatabases('rop', 'rop', ['rop', 'rop_test']);
  console.log('[db] role "rop" and databases "rop", "rop_test" are ready.');
  console.log(`[db] DATABASE_URL=postgresql://rop:rop@localhost:${args.port}/rop`);

  if (!args.foreground) {
    await shutdown('--no-foreground');
    return;
  }
  console.log('[db] running in the foreground. Press Ctrl+C to stop.');
  // Keep the event loop alive until a signal arrives.
  setInterval(() => undefined, 1 << 30);
}

main().catch((err: unknown) => {
  console.error(`[db] failed: ${err instanceof Error ? err.message : String(err)}`);
  process.exit(1);
});
