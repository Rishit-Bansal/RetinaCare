/**
 * `npm run db:clean-test` — remove test leftovers from the dev database: every patient whose babyCode starts
 * with "E2E-" or "REVIEW-" (created by the Playwright real-stack flow and manual review runs), together with
 * their screenings, images, results and the stored photo / overlay files. Demo babies are never touched.
 */
import type { PrismaClient } from '@prisma/client';
import { deletePatientsWithFiles } from '../prisma/seed';
import { loadConfig, loadDotEnv } from '../src/config';
import { createPrisma } from '../src/db';
import { LocalStorage, type Storage } from '../src/storage';

export const TEST_BABY_PREFIXES = ['E2E-', 'REVIEW-'] as const;

export async function cleanTestPatients(prisma: PrismaClient, storage: Storage): Promise<{ babyCodes: string[]; screenings: number }> {
  return deletePatientsWithFiles(prisma, storage, {
    OR: TEST_BABY_PREFIXES.map((prefix) => ({ babyCode: { startsWith: prefix } })),
  });
}

async function main(): Promise<void> {
  loadDotEnv();
  const config = loadConfig();
  const prisma = createPrisma(config.databaseUrl);
  try {
    const { babyCodes, screenings } = await cleanTestPatients(prisma, new LocalStorage(config.storageDir));
    console.log(
      `[clean-test] removed ${babyCodes.length} test patient(s) and ${screenings} screening(s) with their stored files` +
        (babyCodes.length ? `: ${babyCodes.join(', ')}` : '.'),
    );
  } finally {
    await prisma.$disconnect();
  }
}

if (require.main === module) {
  main().catch((err: unknown) => {
    console.error(`[clean-test] failed: ${err instanceof Error ? err.message : String(err)}`);
    process.exit(1);
  });
}
