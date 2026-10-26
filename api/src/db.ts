/** Prisma client factory (the URL comes from validated config, so the default works without .env). */
import { PrismaClient } from '@prisma/client';

export function createPrisma(databaseUrl: string): PrismaClient {
  return new PrismaClient({ datasources: { db: { url: databaseUrl } } });
}

export type { PrismaClient };
