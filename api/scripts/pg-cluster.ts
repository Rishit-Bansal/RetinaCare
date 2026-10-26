/**
 * Minimal manager for a local PostgreSQL cluster using the binaries shipped by the npm package
 * `embedded-postgres` (platform package `@embedded-postgres/<os>-<arch>`, e.g. windows-x64).
 *
 * Why not the EmbeddedPostgres class directly? Its exit hook stops the server with `taskkill /f`
 * on Windows (a hard kill) and calls process.exit() before an async shutdown can finish. This module
 * uses the same binaries but shuts down cleanly with `pg_ctl stop -m fast`, works on Windows and POSIX,
 * and is shared by `npm run db:start` (scripts/db.ts) and the Jest global setup.
 */
import { spawn, spawnSync, type ChildProcess } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import { createRequire } from 'node:module';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { Client } from 'pg';

export interface PgBinaries {
  postgres: string;
  initdb: string;
  pgCtl: string;
}

export interface PgClusterOptions {
  dataDir: string;
  port: number;
  /** Superuser created by initdb. */
  superuser?: string;
  superPassword?: string;
  /** Faster but non-durable settings (fsync off) for throw-away test clusters. */
  ephemeral?: boolean;
  log?: (line: string) => void;
  /** Called when a server process started by this object exits without stop() being called. */
  onUnexpectedExit?: (code: number | null) => void;
}

const exe = (name: string): string => (process.platform === 'win32' ? `${name}.exe` : name);

/** Resolve the platform binaries that `embedded-postgres` installed as an optional dependency. */
export function resolveBinaries(): PgBinaries {
  const platformPkg = `@embedded-postgres/${process.platform === 'win32' ? 'windows' : process.platform}-${process.arch}`;
  let entry: string;
  try {
    const epEntry = require.resolve('embedded-postgres');
    entry = createRequire(epEntry).resolve(platformPkg);
  } catch {
    try {
      entry = require.resolve(platformPkg);
    } catch {
      throw new Error(
        `PostgreSQL binaries not found (${platformPkg}). Run "npm install" in api/ ` +
          `(embedded-postgres ships binaries for windows-x64, linux-x64/arm64, darwin-x64/arm64).`,
      );
    }
  }
  const binDir = path.resolve(path.dirname(entry), '..', 'native', 'bin');
  const bins: PgBinaries = {
    postgres: path.join(binDir, exe('postgres')),
    initdb: path.join(binDir, exe('initdb')),
    pgCtl: path.join(binDir, exe('pg_ctl')),
  };
  for (const [name, file] of Object.entries(bins)) {
    if (!fs.existsSync(file)) throw new Error(`PostgreSQL binary "${name}" missing at ${file}`);
    if (process.platform !== 'win32') {
      try {
        fs.chmodSync(file, 0o755);
      } catch {
        /* read-only install: ignore */
      }
    }
  }
  return bins;
}

/** True when nothing is listening on localhost:port. */
export function isPortFree(port: number): Promise<boolean> {
  return new Promise((resolve) => {
    const srv = net.createServer();
    srv.once('error', () => resolve(false));
    srv.listen({ port, host: '127.0.0.1', exclusive: true }, () => {
      srv.close(() => resolve(true));
    });
  });
}

/** Ask the OS for a free TCP port. */
export function getFreePort(): Promise<number> {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.once('error', reject);
    srv.listen({ port: 0, host: '127.0.0.1' }, () => {
      const addr = srv.address();
      const port = typeof addr === 'object' && addr ? addr.port : 0;
      srv.close(() => resolve(port));
    });
  });
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

export class PgCluster {
  readonly dataDir: string;
  readonly port: number;
  readonly superuser: string;
  readonly superPassword: string;
  readonly ephemeral: boolean;
  private readonly log: (line: string) => void;
  private readonly onUnexpectedExit?: (code: number | null) => void;
  private bins?: PgBinaries;
  private stopping = false;
  private child?: ChildProcess;
  private childExited?: Promise<void>;
  /** True when this object started (or adopted) the running server. */
  private managing = false;

  constructor(opts: PgClusterOptions) {
    this.dataDir = path.resolve(opts.dataDir);
    this.port = opts.port;
    this.superuser = opts.superuser ?? 'postgres';
    this.superPassword = opts.superPassword ?? 'postgres';
    this.ephemeral = opts.ephemeral ?? false;
    this.log = opts.log ?? (() => undefined);
    this.onUnexpectedExit = opts.onUnexpectedExit;
  }

  get binaries(): PgBinaries {
    this.bins ??= resolveBinaries();
    return this.bins;
  }

  isInitialised(): boolean {
    return fs.existsSync(path.join(this.dataDir, 'PG_VERSION'));
  }

  /** Run initdb once (no-op when the data directory already holds a cluster). */
  async initialise(): Promise<boolean> {
    if (this.isInitialised()) return false;
    if (fs.existsSync(this.dataDir) && fs.readdirSync(this.dataDir).length > 0) {
      throw new Error(`Data directory ${this.dataDir} is not empty but holds no PostgreSQL cluster.`);
    }
    fs.mkdirSync(this.dataDir, { recursive: true });
    const pwFile = path.join(os.tmpdir(), `rop-pg-pw-${crypto.randomBytes(6).toString('hex')}`);
    fs.writeFileSync(pwFile, `${this.superPassword}\n`, { mode: 0o600 });
    try {
      const res = spawnSync(
        this.binaries.initdb,
        [
          `--pgdata=${this.dataDir}`,
          `--username=${this.superuser}`,
          `--pwfile=${pwFile}`,
          '--auth=scram-sha-256',
          '--encoding=UTF8',
          '--locale=C',
          '--lc-messages=C',
        ],
        { encoding: 'utf8', env: { ...process.env, LC_ALL: 'C', LC_MESSAGES: 'C' }, windowsHide: true },
      );
      if (res.error) throw res.error;
      if (res.status !== 0) {
        throw new Error(`initdb failed (exit ${res.status}): ${res.stderr || res.stdout}`);
      }
    } finally {
      fs.rmSync(pwFile, { force: true });
    }
    return true;
  }

  /** Try a superuser connection. */
  async canConnect(database = 'postgres'): Promise<boolean> {
    const client = new Client({
      host: 'localhost',
      port: this.port,
      user: this.superuser,
      password: this.superPassword,
      database,
      connectionTimeoutMillis: 2000,
    });
    client.on('error', () => undefined);
    try {
      await client.connect();
      await client.query('SELECT 1');
      return true;
    } catch {
      return false;
    } finally {
      await client.end().catch(() => undefined);
    }
  }

  /** PID recorded in postmaster.pid, if any. */
  postmasterPid(): number | null {
    const file = path.join(this.dataDir, 'postmaster.pid');
    if (!fs.existsSync(file)) return null;
    const pid = Number.parseInt(fs.readFileSync(file, 'utf8').split(/\r?\n/)[0] ?? '', 10);
    return Number.isFinite(pid) && pid > 0 ? pid : null;
  }

  /**
   * Start the server (idempotent). Returns "started" when a new server process was spawned, or
   * "adopted" when a server for this data directory was already accepting connections.
   */
  async start(timeoutMs = 60_000): Promise<'started' | 'adopted'> {
    if (!this.isInitialised()) throw new Error(`No cluster in ${this.dataDir}; call initialise() first.`);
    this.stopping = false;
    if (this.postmasterPid() !== null && (await this.canConnect())) {
      this.managing = true;
      return 'adopted';
    }
    if (!(await isPortFree(this.port))) {
      throw new Error(
        `Port ${this.port} is already in use by another program (not the cluster in ${this.dataDir}). ` +
          'Stop it or choose another port (--port).',
      );
    }
    const args = ['-D', this.dataDir, '-p', String(this.port), '-c', 'listen_addresses=localhost', '-c', 'unix_socket_directories='];
    if (this.ephemeral) {
      args.push('-c', 'fsync=off', '-c', 'synchronous_commit=off', '-c', 'full_page_writes=off');
    }
    const child = spawn(this.binaries.postgres, args, {
      env: { ...process.env, LC_MESSAGES: 'C' },
      stdio: ['ignore', 'pipe', 'pipe'],
      windowsHide: true,
    });
    this.child = child;
    let output = '';
    const onData = (chunk: Buffer) => {
      const text = chunk.toString('utf8');
      output = (output + text).slice(-8000);
      for (const line of text.split(/\r?\n/)) if (line.trim()) this.log(line);
    };
    child.stdout?.on('data', onData);
    child.stderr?.on('data', onData);
    let exitCode: number | null | undefined;
    this.childExited = new Promise<void>((resolve) => {
      child.once('exit', (code) => {
        exitCode = code;
        this.child = undefined;
        // Postgres' own sub-processes may still hold the inherited pipes; do not keep the event loop alive.
        child.stdout?.destroy();
        child.stderr?.destroy();
        const unexpected = this.managing && !this.stopping;
        resolve();
        if (unexpected) {
          this.managing = false;
          this.onUnexpectedExit?.(code);
        }
      });
      child.once('error', (err) => {
        output += String(err);
        exitCode = -1;
        this.child = undefined;
        resolve();
      });
    });
    const deadline = Date.now() + timeoutMs;
    while (Date.now() < deadline) {
      if (exitCode !== undefined) {
        throw new Error(`postgres exited during start-up (code ${exitCode}). Output:\n${output}`);
      }
      if (await this.canConnect()) {
        this.managing = true;
        return 'started';
      }
      await sleep(250);
    }
    await this.stop().catch(() => undefined);
    throw new Error(`postgres did not accept connections within ${timeoutMs} ms. Output:\n${output}`);
  }

  /** Clean shutdown via `pg_ctl stop -m fast`; falls back to killing the child process. */
  async stop(): Promise<void> {
    if (!this.managing && !this.child) return;
    this.stopping = true;
    this.managing = false;
    if (this.postmasterPid() !== null) {
      const res = spawnSync(this.binaries.pgCtl, ['stop', '-D', this.dataDir, '-m', 'fast', '-w', '-t', '60'], {
        encoding: 'utf8',
        windowsHide: true,
      });
      if (res.status !== 0) this.log(`pg_ctl stop: ${(res.stderr || res.stdout || '').trim()}`);
    }
    if (this.child && this.childExited) {
      let timer: NodeJS.Timeout | undefined;
      const exited = await Promise.race([
        this.childExited.then(() => true),
        new Promise<boolean>((resolve) => {
          timer = setTimeout(() => resolve(false), 15_000);
        }),
      ]);
      clearTimeout(timer);
      if (!exited && this.child?.pid) {
        if (process.platform === 'win32') {
          spawnSync('taskkill', ['/pid', String(this.child.pid), '/t', '/f'], { windowsHide: true });
        } else {
          this.child.kill('SIGKILL');
        }
        await this.childExited;
      }
    }
  }

  /**
   * Stop whatever server runs on this data directory, including one started by another process
   * (e.g. a foreground `npm run db:start`). Returns false when no server was running.
   */
  stopRunning(): boolean {
    if (this.postmasterPid() === null) return false;
    const res = spawnSync(this.binaries.pgCtl, ['stop', '-D', this.dataDir, '-m', 'fast', '-w', '-t', '60'], {
      encoding: 'utf8',
      windowsHide: true,
    });
    if (res.status !== 0) {
      const msg = (res.stderr || res.stdout || '').trim();
      if (/no server running|PID file .* does not exist/i.test(msg)) return false;
      throw new Error(`pg_ctl stop failed: ${msg}`);
    }
    return true;
  }

  /** Create a login role (if missing) and databases owned by it (if missing). Idempotent. */
  async ensureRoleAndDatabases(role: string, password: string, databases: string[], createDb = true): Promise<void> {
    const client = new Client({
      host: 'localhost',
      port: this.port,
      user: this.superuser,
      password: this.superPassword,
      database: 'postgres',
    });
    await client.connect();
    try {
      const ident = client.escapeIdentifier(role);
      const lit = client.escapeLiteral(password);
      const exists = await client.query('SELECT 1 FROM pg_roles WHERE rolname = $1', [role]);
      if (exists.rowCount === 0) {
        await client.query(`CREATE ROLE ${ident} LOGIN PASSWORD ${lit}${createDb ? ' CREATEDB' : ''}`);
      } else {
        await client.query(`ALTER ROLE ${ident} LOGIN PASSWORD ${lit}${createDb ? ' CREATEDB' : ''}`);
      }
      for (const db of databases) {
        const has = await client.query('SELECT 1 FROM pg_database WHERE datname = $1', [db]);
        if (has.rowCount === 0) {
          await client.query(`CREATE DATABASE ${client.escapeIdentifier(db)} OWNER ${ident} ENCODING 'UTF8'`);
        }
      }
    } finally {
      await client.end();
    }
  }
}
