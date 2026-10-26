/** Dependencies shared by the Express app and its routers (injected, so tests can swap them). */
import type { AppConfig } from './config';
import type { PrismaClient } from './db';
import type { Logger } from './logger';
import type { MlService } from './services/ml';
import type { Storage } from './storage';

export interface AppDeps {
  config: AppConfig;
  prisma: PrismaClient;
  storage: Storage;
  ml: MlService;
  logger: Logger;
}
