/**
 * Vitest configuration. Every test file builds its own app with a fresh SQLite file in a temp directory and
 * its own fake ML server on a free port, so files can run in parallel.
 */
import { defineConfig } from 'vitest/config';

export default defineConfig({
  test: {
    environment: 'node',
    include: ['tests/**/*.test.js'],
    env: { NODE_ENV: 'test' },
    testTimeout: 60_000,
    hookTimeout: 60_000,
    pool: 'forks',
    // node:sqlite prints a one-off ExperimentalWarning on Node 22; it is noise in the test output.
    poolOptions: { forks: { execArgv: ['--disable-warning=ExperimentalWarning'] } },
  },
});
