/**
 * `npm run db:seed` — idempotent demo data. DEMO ONLY: never use these accounts outside local demos.
 *
 * 1. Users: worker@demo.local (WORKER), specialist@demo.local (SPECIALIST), admin@demo.local (ADMIN),
 *    password "Demo#2026" (re-set on every run so the documented password always works).
 * 2. Patients: one per babyCode listed in data/interim/demo_images.json; if that file is missing or empty,
 *    three placeholder babies (DEMO-001..003) without clinical values. Once the file lists babies, placeholder
 *    babies left over from an earlier run are removed (only when they have no screenings).
 * 3. Screenings: created ONLY from the images listed in data/interim/demo_images.json (external-test
 *    images chosen by scripts/seed_demo_images.py), analysed by the RUNNING ML service so every stored
 *    result is a real model output (or clearly labelled STUB output when the models are not trained).
 *    If the file or the ML service is missing, screenings are skipped with a clear message.
 *    Images already seeded (same MD5 for the same baby) are skipped, so re-running adds nothing twice.
 *    Whenever demo screenings are replaced (SEED_RESET_DEMO=1, or STUB results once real models exist), their
 *    stored photo and overlay files are deleted together with the rows (deleteScreeningsWithFiles).
 *
 * File format: [{"path": "data/...", "babyCode": "...", "eye": "OD", "pmaWeeks": 36, "camera": "neo",
 *                "gaWeeks": 30, "bwGrams": 1200, "source": "hvdropdb test split", "date"?: "2026-01-31"}]
 * Paths are relative to the repository root.
 */
import fs from 'node:fs/promises';
import path from 'node:path';
import type { Prisma, PrismaClient } from '@prisma/client';
import { z } from 'zod';
import { hashPassword } from '../src/auth';
import { loadConfig, loadDotEnv, REPO_ROOT } from '../src/config';
import { MAX_IMAGES_PER_SCREENING, MAX_UPLOAD_BYTES, STUB_MODEL_VERSION, type EyeCode, type RoleCode } from '../src/constants';
import { createPrisma } from '../src/db';
import { createLogger, type Logger } from '../src/logger';
import { writeAudit } from '../src/services/audit';
import { sniffImageMime } from '../src/services/mime';
import { HttpMlClient, MlError, type MlService } from '../src/services/ml';
import { createScreening, md5Hex, type NewImage } from '../src/services/screenings';
import { overlayKeys } from '../src/services/serialize';
import { LocalStorage, type Storage } from '../src/storage';
import { normaliseEye } from '../src/validation';

export const DEMO_PASSWORD = 'Demo#2026';

export const DEMO_USERS: ReadonlyArray<{ email: string; name: string; role: RoleCode }> = [
  { email: 'worker@demo.local', name: 'Demo Health Worker', role: 'WORKER' },
  { email: 'specialist@demo.local', name: 'Demo Specialist', role: 'SPECIALIST' },
  { email: 'admin@demo.local', name: 'Demo Admin', role: 'ADMIN' },
];

export const PLACEHOLDER_BABIES = ['DEMO-001', 'DEMO-002', 'DEMO-003'];

const nullableNumber = z.number().nullable().optional();

export const DemoEntrySchema = z.object({
  path: z.string().min(1),
  babyCode: z.string().trim().min(1).max(64),
  eye: z.string().optional().nullable(),
  pmaWeeks: nullableNumber,
  camera: z.string().max(64).optional().nullable(),
  gaWeeks: nullableNumber,
  bwGrams: nullableNumber,
  source: z.string().optional().nullable(),
  date: z.string().optional().nullable(),
});
export type DemoEntry = z.infer<typeof DemoEntrySchema>;

/** Read demo_images.json. Returns null when the file is absent; throws on malformed content. */
export async function readDemoEntries(file: string): Promise<DemoEntry[] | null> {
  let text: string;
  try {
    text = await fs.readFile(file, 'utf8');
  } catch {
    return null;
  }
  let json: unknown;
  try {
    json = JSON.parse(text);
  } catch {
    throw new Error(`${file} is not valid JSON`);
  }
  const parsed = z.array(DemoEntrySchema).safeParse(json);
  if (!parsed.success) {
    const issue = parsed.error.issues[0];
    throw new Error(`${file} is not in the expected format (${issue ? `${issue.path.join('.')}: ${issue.message}` : 'invalid'})`);
  }
  return parsed.data;
}

/** Resolve an entry path inside the repository (no traversal outside it). */
export function resolveRepoPath(p: string, root = REPO_ROOT): string | null {
  const full = path.resolve(root, p);
  const rel = path.relative(root, full);
  if (rel === '' || rel.startsWith('..') || path.isAbsolute(rel)) return null;
  return full;
}

/** Group a baby's images into visits (same PMA, camera and date), at most 4 photos per screening. */
export function groupVisits<T extends { entry: DemoEntry }>(items: T[]): T[][] {
  const groups = new Map<string, T[]>();
  for (const it of items) {
    const key = `${it.entry.babyCode}|${it.entry.pmaWeeks ?? ''}|${it.entry.camera ?? ''}|${it.entry.date ?? ''}`;
    const list = groups.get(key) ?? [];
    list.push(it);
    groups.set(key, list);
  }
  const out: T[][] = [];
  for (const list of groups.values()) {
    for (let i = 0; i < list.length; i += MAX_IMAGES_PER_SCREENING) out.push(list.slice(i, i + MAX_IMAGES_PER_SCREENING));
  }
  return out;
}

/**
 * Visit date for the demo: the entry's own date when given; otherwise visits are spaced one week apart
 * by PMA (latest PMA = today), which keeps the baby's history in a plausible order.
 */
export function visitDate(entry: DemoEntry, maxPma: number | null, now = new Date()): Date {
  if (entry.date) {
    const d = new Date(entry.date);
    if (!Number.isNaN(d.getTime())) return d;
  }
  if (maxPma !== null && typeof entry.pmaWeeks === 'number') {
    return new Date(now.getTime() - (maxPma - entry.pmaWeeks) * 7 * 24 * 3600 * 1000);
  }
  return now;
}

/**
 * Delete the screenings matching `where` together with their stored files: each photo and its overlay PNGs
 * are removed from storage first (missing files are ignored), then the rows (images / results cascade).
 * Returns the number of screenings removed.
 */
export async function deleteScreeningsWithFiles(
  prisma: PrismaClient,
  storage: Storage,
  where: Prisma.ScreeningWhereInput,
): Promise<number> {
  const rows = await prisma.screening.findMany({
    where,
    select: { id: true, images: { select: { path: true, result: { select: { evidence: true } } } } },
  });
  for (const s of rows) {
    for (const im of s.images) {
      const keys = [im.path, ...Object.values(overlayKeys(im.result?.evidence))];
      for (const key of keys) if (key) await storage.delete(key).catch(() => undefined);
    }
  }
  if (rows.length) await prisma.screening.deleteMany({ where: { id: { in: rows.map((s) => s.id) } } });
  return rows.length;
}

/** Delete the patients matching `where`, their screenings and every stored file. Returns the removed baby codes. */
export async function deletePatientsWithFiles(
  prisma: PrismaClient,
  storage: Storage,
  where: Prisma.PatientWhereInput,
): Promise<{ babyCodes: string[]; screenings: number }> {
  const patients = await prisma.patient.findMany({ where, select: { id: true, babyCode: true } });
  if (!patients.length) return { babyCodes: [], screenings: 0 };
  const ids = patients.map((p) => p.id);
  const screenings = await deleteScreeningsWithFiles(prisma, storage, { patientId: { in: ids } });
  await prisma.patient.deleteMany({ where: { id: { in: ids } } });
  return { babyCodes: patients.map((p) => p.babyCode), screenings };
}

export interface SeedOptions {
  prisma: PrismaClient;
  ml: MlService;
  storage: Storage;
  logger: Logger;
  demoImagesPath: string;
  /** Shown in messages only. */
  mlUrl: string;
  /** Root that demo image paths are resolved against (default: the repository root). */
  repoRoot?: string;
  log?: (msg: string) => void;
  now?: Date;
}

export type SeedSkipReason = 'no_demo_file' | 'empty_demo_file' | 'invalid_demo_file' | 'ml_unreachable';

export interface SeedSummary {
  users: string[];
  patients: string[];
  screeningsCreated: number;
  imagesSkippedExisting: number;
  skipped?: SeedSkipReason;
}

async function seedUsers(prisma: PrismaClient): Promise<Map<RoleCode, string>> {
  const passwordHash = await hashPassword(DEMO_PASSWORD);
  const ids = new Map<RoleCode, string>();
  for (const u of DEMO_USERS) {
    const user = await prisma.user.upsert({
      where: { email: u.email },
      update: { name: u.name, role: u.role, passwordHash },
      create: { email: u.email, name: u.name, role: u.role, passwordHash },
    });
    ids.set(u.role, user.id);
  }
  return ids;
}

async function seedPatients(prisma: PrismaClient, entries: DemoEntry[], creatorId: string): Promise<Map<string, string>> {
  const babies = new Map<string, { gaWeeks: number | null; bwGrams: number | null }>();
  for (const e of entries) {
    const prev = babies.get(e.babyCode);
    babies.set(e.babyCode, { gaWeeks: prev?.gaWeeks ?? e.gaWeeks ?? null, bwGrams: prev?.bwGrams ?? e.bwGrams ?? null });
  }
  if (babies.size === 0) for (const code of PLACEHOLDER_BABIES) babies.set(code, { gaWeeks: null, bwGrams: null });
  const ids = new Map<string, string>();
  for (const [babyCode, info] of babies) {
    const p = await prisma.patient.upsert({
      where: { babyCode },
      // demo_images.json is the source of truth for demo babies: fill in values it provides.
      update: {
        ...(info.gaWeeks !== null ? { gaWeeks: info.gaWeeks } : {}),
        ...(info.bwGrams !== null ? { bwGrams: info.bwGrams } : {}),
      },
      create: { babyCode, gaWeeks: info.gaWeeks, bwGrams: info.bwGrams, createdBy: creatorId },
    });
    ids.set(babyCode, p.id);
  }
  return ids;
}

interface LoadedEntry {
  entry: DemoEntry;
  image: NewImage;
  md5: string;
}

async function loadEntry(e: DemoEntry, root: string, log: (m: string) => void): Promise<LoadedEntry | null> {
  const full = resolveRepoPath(e.path, root);
  if (!full) {
    log(`skipping ${e.path}: path is outside the repository`);
    return null;
  }
  let buffer: Buffer;
  try {
    buffer = await fs.readFile(full);
  } catch {
    log(`skipping ${e.path}: file not found`);
    return null;
  }
  if (buffer.length > MAX_UPLOAD_BYTES) {
    log(`skipping ${e.path}: larger than 10 MB`);
    return null;
  }
  const mime = sniffImageMime(buffer);
  if (!mime) {
    log(`skipping ${e.path}: not a JPEG/PNG file`);
    return null;
  }
  const eye: EyeCode = normaliseEye(e.eye ?? undefined) ?? 'UNKNOWN';
  return { entry: e, md5: md5Hex(buffer), image: { buffer, mime, eye, originalName: path.basename(full) } };
}

/** Seed users, patients and (when possible) demo screenings. Idempotent. */
export async function runSeed(opts: SeedOptions): Promise<SeedSummary> {
  const { prisma, ml, storage, logger } = opts;
  const log = opts.log ?? ((msg: string) => console.log(`[seed] ${msg}`));
  const root = opts.repoRoot ?? REPO_ROOT;

  const userIds = await seedUsers(prisma);
  const workerId = userIds.get('WORKER')!;
  log(`demo users ready: ${DEMO_USERS.map((u) => u.email).join(', ')} (password "${DEMO_PASSWORD}", demo only)`);

  let entries: DemoEntry[] | null = null;
  let invalid = false;
  try {
    entries = await readDemoEntries(opts.demoImagesPath);
  } catch (err) {
    invalid = true;
    log(`WARNING: ${err instanceof Error ? err.message : String(err)}; no demo screenings will be created.`);
  }
  const patientIds = await seedPatients(prisma, entries ?? [], workerId);
  const summary: SeedSummary = {
    users: DEMO_USERS.map((u) => u.email),
    patients: [...patientIds.keys()],
    screeningsCreated: 0,
    imagesSkippedExisting: 0,
  };
  log(`demo patients ready: ${summary.patients.join(', ')}`);
  if (entries && entries.length > 0) {
    // demo_images.json now lists the demo babies: drop placeholder babies created by an earlier run without it,
    // but only those that have no screenings (never delete clinical history).
    const leftover = PLACEHOLDER_BABIES.filter((code) => !patientIds.has(code));
    const { count } = await prisma.patient.deleteMany({ where: { babyCode: { in: leftover }, screenings: { none: {} } } });
    if (count) log(`removed ${count} placeholder demo baby/babies (${leftover.join(', ')}) without screenings.`);
  }

  if (invalid) return { ...summary, skipped: 'invalid_demo_file' };
  if (!entries || entries.length === 0) {
    log(
      `no demo screenings created: ${opts.demoImagesPath} ${entries ? 'is empty' : 'was not found'}. ` +
        'Generate it with "python scripts/seed_demo_images.py" (external-test images only), then re-run "npm run db:seed".',
    );
    return { ...summary, skipped: entries ? 'empty_demo_file' : 'no_demo_file' };
  }

  const health = await ml.health();
  if (!health.reachable) {
    log(
      `no demo screenings created: the ML service at ${opts.mlUrl} is not reachable (${health.error ?? 'unknown error'}). ` +
        'Start it (python scripts/run.py serve, or uvicorn ropnet.serve.app:app --port 8000) and re-run "npm run db:seed".',
    );
    return { ...summary, skipped: 'ml_unreachable' };
  }
  log(`ML service reachable: mode=${health.mode ?? 'unknown'}, model_version=${health.model_version ?? 'unknown'}`);
  if (process.env.SEED_RESET_DEMO === '1') {
    // Regenerate every demo screening (e.g. after a new model release): remove the demo babies' screenings and
    // their stored photos / overlays. Only patients created by this seed (demo baby codes) are touched.
    const removed = await deleteScreeningsWithFiles(prisma, storage, {
      patient: { babyCode: { in: [...patientIds.keys()] } },
    });
    log(`SEED_RESET_DEMO=1: removed ${removed} demo screening(s) and their stored files.`);
  }
  if (health.mode === 'stub' || health.model_version === STUB_MODEL_VERSION) {
    log('NOTE: the ML service runs in STUB mode; seeded results will be labelled "Demo mode — not trained".');
  } else {
    // Real models are available: demo screenings seeded earlier with STUB output are replaced by real outputs.
    // Their stored photos / overlays are deleted too, so no orphaned files are left behind.
    const stale = await deleteScreeningsWithFiles(prisma, storage, {
      patient: { babyCode: { in: [...patientIds.keys()] } },
      images: { some: { result: { modelVersion: STUB_MODEL_VERSION } } },
    });
    if (stale) log(`removed ${stale} demo screening(s) seeded earlier with STUB output (and their files); re-seeding with real models.`);
  }

  const loaded: LoadedEntry[] = [];
  for (const e of entries) {
    const item = await loadEntry(e, root, log);
    if (!item) continue;
    const existing = await prisma.image.findFirst({
      where: { md5: item.md5, screening: { patient: { babyCode: e.babyCode } } },
      select: { id: true },
    });
    if (existing) {
      summary.imagesSkippedExisting += 1;
      continue;
    }
    loaded.push(item);
  }
  if (summary.imagesSkippedExisting) log(`${summary.imagesSkippedExisting} image(s) already seeded; skipped.`);

  const maxPmaByBaby = new Map<string, number>();
  for (const it of loaded) {
    const pma = it.entry.pmaWeeks;
    if (typeof pma === 'number') maxPmaByBaby.set(it.entry.babyCode, Math.max(pma, maxPmaByBaby.get(it.entry.babyCode) ?? pma));
  }

  for (const group of groupVisits(loaded)) {
    const first = group[0]!.entry;
    const patientId = patientIds.get(first.babyCode);
    if (!patientId) continue;
    try {
      const screening = await createScreening(
        { prisma, storage, ml, logger },
        {
          patientId,
          pmaWeeks: first.pmaWeeks ?? null,
          camera: first.camera ?? null,
          operatorId: workerId,
          date: visitDate(first, maxPmaByBaby.get(first.babyCode) ?? null, opts.now),
        },
        group.map((g) => g.image),
      );
      await writeAudit(prisma, logger, {
        userId: workerId,
        action: 'seed.screening',
        entity: 'Screening',
        entityId: screening.id,
        meta: { babyCode: first.babyCode, sources: group.map((g) => g.entry.source ?? null), paths: group.map((g) => g.entry.path) },
      });
      summary.screeningsCreated += 1;
      log(`screening for ${first.babyCode} (${group.length} photo(s)): ${screening.summaryDecision}`);
    } catch (err) {
      const msg = err instanceof MlError ? `${err.code}: ${err.message}` : err instanceof Error ? err.message : String(err);
      log(`could not create a screening for ${first.babyCode}: ${msg}`);
    }
  }
  log(`done: ${summary.screeningsCreated} demo screening(s) created from ${opts.demoImagesPath}.`);
  return summary;
}

async function main(): Promise<void> {
  loadDotEnv();
  const config = loadConfig();
  const logger = createLogger(config.logLevel === 'info' ? 'warn' : config.logLevel);
  const prisma = createPrisma(config.databaseUrl);
  try {
    await prisma.$connect();
    await runSeed({
      prisma,
      ml: new HttpMlClient(config.mlUrl, config.mlTimeoutMs),
      storage: new LocalStorage(config.storageDir),
      logger,
      demoImagesPath: config.demoImagesPath,
      mlUrl: config.mlUrl,
    });
  } finally {
    await prisma.$disconnect();
  }
}

if (require.main === module) {
  main().catch((err: unknown) => {
    const msg = err instanceof Error ? err.message : String(err);
    console.error(`[seed] failed: ${msg}`);
    if (/Can't reach database|ECONNREFUSED|P1001/.test(msg)) {
      console.error('[seed] Is PostgreSQL running? Start it with "npm run db:start" and run "npm run db:migrate" first.');
    }
    process.exit(1);
  });
}
