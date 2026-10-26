/** Audit log writer. Failures to audit are logged but never break the user's request. */
import type { Prisma, PrismaClient } from '@prisma/client';
import type { Request } from 'express';
import type { Logger } from '../logger';

export type AuditAction =
  | 'auth.login'
  | 'auth.login_failed'
  | 'auth.logout'
  | 'patient.create'
  | 'screening.create'
  | 'screening.retake'
  | 'report.download'
  | 'seed.screening';

export interface AuditEntry {
  userId?: string | null;
  action: AuditAction;
  entity: string;
  entityId?: string | null;
  meta?: Prisma.InputJsonValue;
  ip?: string | null;
}

export function clientIp(req: Request): string | null {
  return req.ip ?? req.socket?.remoteAddress ?? null;
}

export async function writeAudit(prisma: PrismaClient, logger: Logger, entry: AuditEntry): Promise<void> {
  try {
    await prisma.auditLog.create({
      data: {
        userId: entry.userId ?? null,
        action: entry.action,
        entity: entry.entity,
        entityId: entry.entityId ?? null,
        meta: entry.meta ?? {},
        ip: entry.ip ?? null,
      },
    });
  } catch (err) {
    logger.error({ err, action: entry.action }, 'failed to write audit log');
  }
}
