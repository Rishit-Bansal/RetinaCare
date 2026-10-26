/**
 * Test context: the real Express app wired to the real test PostgreSQL (from globalSetup), a temporary
 * LocalStorage directory, the real HTTP ML client and the fake ML server.
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import type { Express } from 'express';
import request from 'supertest';
import { createApp } from '../../src/app';
import { hashPassword } from '../../src/auth';
import { loadConfig, type AppConfig } from '../../src/config';
import type { RoleCode } from '../../src/constants';
import { createPrisma, type PrismaClient } from '../../src/db';
import { createLogger } from '../../src/logger';
import { HttpMlClient } from '../../src/services/ml';
import { LocalStorage } from '../../src/storage';
import { startFakeMl, type FakeMl } from './fakeMl';

export type TestAgent = request.Agent;

export const TEST_PASSWORD = 'Test#Password1';

export interface TestContext {
  app: Express;
  prisma: PrismaClient;
  storage: LocalStorage;
  fakeMl: FakeMl;
  config: AppConfig;
  tmpDir: string;
  close(): Promise<void>;
}

export interface TestUser {
  id: string;
  email: string;
  role: RoleCode;
}

export function testDatabaseUrl(): string {
  const url = process.env.ROP_TEST_DATABASE_URL;
  if (!url) throw new Error('ROP_TEST_DATABASE_URL is not set (tests/globalSetup.ts did not run).');
  return url;
}

export async function createTestContext(overrides: Partial<AppConfig> = {}): Promise<TestContext> {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'rop-api-test-'));
  const fakeMl = await startFakeMl();
  const base = loadConfig({
    NODE_ENV: 'test',
    DATABASE_URL: testDatabaseUrl(),
    ML_URL: fakeMl.url,
    ML_TIMEOUT_MS: '10000',
    JWT_SECRET: 'test-secret-that-is-long-enough-1234',
    STORAGE_DIR: path.join(tmpDir, 'uploads'),
    MODEL_CARD_PATH: path.join(tmpDir, 'model_card.json'),
    LOG_LEVEL: 'silent',
  });
  const config: AppConfig = { ...base, ...overrides };
  const prisma = createPrisma(config.databaseUrl);
  const storage = new LocalStorage(config.storageDir);
  const ml = new HttpMlClient(config.mlUrl, config.mlTimeoutMs);
  const app = createApp({ config, prisma, storage, ml, logger: createLogger('silent') });
  return {
    app,
    prisma,
    storage,
    fakeMl,
    config,
    tmpDir,
    async close() {
      await fakeMl.close();
      await prisma.$disconnect();
      fs.rmSync(tmpDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
    },
  };
}

/** Remove every row (tests in one file share the database; files run one after another). */
export async function resetDb(prisma: PrismaClient): Promise<void> {
  await prisma.$executeRawUnsafe(
    'TRUNCATE TABLE "AuditLog", "Result", "Image", "Screening", "Patient", "User" RESTART IDENTITY CASCADE',
  );
}

let userCounter = 0;

export async function createUser(prisma: PrismaClient, role: RoleCode = 'WORKER', email?: string): Promise<TestUser> {
  userCounter += 1;
  const user = await prisma.user.create({
    data: {
      email: email ?? `${role.toLowerCase()}${userCounter}@test.local`,
      name: `Test ${role} ${userCounter}`,
      role,
      passwordHash: await hashPassword(TEST_PASSWORD, 4),
    },
  });
  return { id: user.id, email: user.email, role: user.role };
}

/** A Supertest agent that keeps the session cookie after signing in. */
export async function loginAgent(app: Express, email: string, password = TEST_PASSWORD): Promise<TestAgent> {
  const agent = request.agent(app);
  const res = await agent.post('/api/auth/login').send({ email, password });
  if (res.status !== 200) throw new Error(`login failed for ${email}: ${res.status} ${JSON.stringify(res.body)}`);
  return agent;
}

/** Superagent parser that collects a binary body into a Buffer. */
export function binaryParser(res: request.Response, cb: (err: Error | null, body: Buffer) => void): void {
  // At parse time superagent hands over the raw Node response stream.
  const stream = res as unknown as NodeJS.ReadableStream;
  const chunks: Buffer[] = [];
  stream.on('data', (c: Buffer) => chunks.push(c));
  stream.on('end', () => cb(null, Buffer.concat(chunks)));
  stream.on('error', (err: Error) => cb(err, Buffer.alloc(0)));
}

/** All files below a directory (relative, forward slashes). */
export function listFiles(dir: string): string[] {
  if (!fs.existsSync(dir)) return [];
  const out: string[] = [];
  const walk = (d: string) => {
    for (const entry of fs.readdirSync(d, { withFileTypes: true })) {
      const full = path.join(d, entry.name);
      if (entry.isDirectory()) walk(full);
      else out.push(path.relative(dir, full).split(path.sep).join('/'));
    }
  };
  walk(dir);
  return out.sort();
}

/** Create a baby via the API and return its id. */
export async function createPatient(
  agent: TestAgent,
  babyCode: string,
  extra: { gaWeeks?: number; bwGrams?: number } = {},
): Promise<string> {
  const res = await agent.post('/api/patients').send({ babyCode, ...extra });
  if (res.status !== 201) throw new Error(`create patient failed: ${res.status} ${JSON.stringify(res.body)}`);
  return res.body.patient.id as string;
}
