/**
 * Jest global setup: start a throw-away embedded PostgreSQL (port 5434, or a free port if taken) in a
 * temporary data directory, create role rop/rop and database rop_test, and apply the committed Prisma
 * migrations with `prisma migrate deploy`. The URL is passed to the tests via ROP_TEST_DATABASE_URL.
 */
import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { getFreePort, isPortFree, PgCluster } from '../scripts/pg-cluster';

export interface TestPgState {
  cluster: PgCluster;
  tmpDir: string;
}

declare global {
  // eslint-disable-next-line no-var
  var __ROP_TEST_PG__: TestPgState | undefined;
}

export default async function globalSetup(): Promise<void> {
  const apiRoot = path.resolve(__dirname, '..');
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'rop-api-test-pg-'));
  const port = (await isPortFree(5434)) ? 5434 : await getFreePort();
  const cluster = new PgCluster({ dataDir: path.join(tmpDir, 'data'), port, ephemeral: true });
  globalThis.__ROP_TEST_PG__ = { cluster, tmpDir };

  await cluster.initialise();
  await cluster.start();
  await cluster.ensureRoleAndDatabases('rop', 'rop', ['rop_test']);
  const url = `postgresql://rop:rop@localhost:${port}/rop_test`;

  const prismaCli = require.resolve('prisma/build/index.js', { paths: [apiRoot] });
  const res = spawnSync(process.execPath, [prismaCli, 'migrate', 'deploy'], {
    cwd: apiRoot,
    env: { ...process.env, DATABASE_URL: url, PRISMA_HIDE_UPDATE_MESSAGE: '1' },
    encoding: 'utf8',
    windowsHide: true,
  });
  if (res.status !== 0) {
    await cluster.stop();
    throw new Error(`prisma migrate deploy failed:\n${res.stdout}\n${res.stderr}`);
  }
  process.env.ROP_TEST_DATABASE_URL = url;
}
