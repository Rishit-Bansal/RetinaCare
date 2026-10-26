/** Jest global teardown: stop the test PostgreSQL cleanly and delete its temporary data directory. */
import fs from 'node:fs';

export default async function globalTeardown(): Promise<void> {
  const state = globalThis.__ROP_TEST_PG__;
  if (!state) return;
  try {
    await state.cluster.stop();
  } finally {
    fs.rmSync(state.tmpDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
    globalThis.__ROP_TEST_PG__ = undefined;
  }
}
