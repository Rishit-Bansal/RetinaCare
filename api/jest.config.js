/**
 * Jest configuration.
 * - globalSetup starts a throw-away embedded PostgreSQL (port 5434 or a free port) and applies the
 *   Prisma migrations; globalTeardown stops it and removes its temp data directory.
 * - Tests run in band (`npm test` passes --runInBand) because they share that database.
 * @type {import('jest').Config}
 */
module.exports = {
  testEnvironment: 'node',
  roots: ['<rootDir>/tests'],
  testMatch: ['**/*.test.ts'],
  transform: { '^.+\\.ts$': ['ts-jest', { tsconfig: '<rootDir>/tsconfig.json' }] },
  moduleFileExtensions: ['ts', 'js', 'json'],
  globalSetup: '<rootDir>/tests/globalSetup.ts',
  globalTeardown: '<rootDir>/tests/globalTeardown.ts',
  setupFiles: ['<rootDir>/tests/setupEnv.ts'],
  testTimeout: 60000,
};
