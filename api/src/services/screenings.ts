/**
 * Screening workflow: analyse each photo with the ML service, store originals and overlay PNGs via the
 * storage interface, and persist Screening + Image + Result rows atomically.
 *
 * Guarantees "no partial garbage": all ML calls happen before anything is written; files are written
 * before the single DB transaction and removed again if the transaction fails.
 */
import crypto from 'node:crypto';
import type { Eye, Prisma, PrismaClient } from '@prisma/client';
import {
  MAX_IMAGES_PER_SCREENING,
  MIN_IMAGES_PER_SCREENING,
  OVERLAY_KINDS,
  type AllowedImageMime,
  type EyeCode,
  type OverlayKind,
} from '../constants';
import { HttpError, notFound } from '../errors';
import type { Logger } from '../logger';
import type { Storage } from '../storage';
import { summaryDecision } from './decision';
import { extensionFor, sniffImageMime } from './mime';
import type { AnalyzeFields, MlAnalyzeResponse, MlService } from './ml';
import { screeningInclude, type ScreeningFull } from './serialize';

export interface ScreeningDeps {
  prisma: PrismaClient;
  storage: Storage;
  ml: MlService;
  logger: Logger;
}

export interface NewImage {
  buffer: Buffer;
  originalName: string;
  mime: AllowedImageMime;
  eye: EyeCode;
}

export interface NewScreening {
  patientId: string;
  pmaWeeks?: number | null;
  camera?: string | null;
  operatorId: string;
  date?: Date;
}

interface PreparedImage {
  id: string;
  slot: number;
  eye: EyeCode;
  buffer: Buffer;
  originalName: string;
  mime: AllowedImageMime;
  md5: string;
  originalKey: string;
  overlays: Record<OverlayKind, { key: string; data: Buffer; mime: AllowedImageMime } | null>;
  analysis: MlAnalyzeResponse;
}

const toJson = (v: unknown): Prisma.InputJsonValue => JSON.parse(JSON.stringify(v ?? null)) as Prisma.InputJsonValue;

export function md5Hex(buf: Buffer): string {
  return crypto.createHash('md5').update(buf).digest('hex');
}

/** Decode a base64 overlay (optionally a data: URL). Returns null for empty or non-image payloads. */
export function decodeOverlay(b64: string | null | undefined): { data: Buffer; mime: AllowedImageMime } | null {
  if (typeof b64 !== 'string') return null;
  const clean = b64.replace(/^data:image\/[a-z]+;base64,/i, '').trim();
  if (!clean) return null;
  const data = Buffer.from(clean, 'base64');
  const mime = sniffImageMime(data);
  return mime ? { data, mime } : null;
}

/** Safe display name for an uploaded file (no paths, bounded length). */
export function safeOriginalName(name: string | undefined, fallback: string): string {
  const base = (name ?? '').split(/[\\/]/).pop() ?? '';
  // eslint-disable-next-line no-control-regex
  const cleaned = base.replace(/[\u0000-\u001f\u007f]/g, '').trim().slice(0, 200);
  return cleaned || fallback;
}

function prepareImage(screeningId: string, slot: number, img: NewImage, analysis: MlAnalyzeResponse): PreparedImage {
  const id = crypto.randomUUID();
  const dir = `screenings/${screeningId}/${id}`;
  const overlays = {} as PreparedImage['overlays'];
  const src = analysis.evidence.overlays as Record<string, unknown>;
  for (const kind of OVERLAY_KINDS) {
    const decoded = decodeOverlay(src[`${kind}_png`] as string | null | undefined);
    overlays[kind] = decoded
      ? { key: `${dir}/overlay-${kind}.${extensionFor(decoded.mime)}`, data: decoded.data, mime: decoded.mime }
      : null;
  }
  return {
    id,
    slot,
    eye: img.eye,
    buffer: img.buffer,
    originalName: img.originalName,
    mime: img.mime,
    md5: md5Hex(img.buffer),
    originalKey: `${dir}/original.${extensionFor(img.mime)}`,
    overlays,
    analysis,
  };
}

/** Write originals and overlays; on failure remove whatever was written and rethrow. */
async function writeFiles(storage: Storage, prepared: PreparedImage[]): Promise<string[]> {
  const written: string[] = [];
  try {
    for (const p of prepared) {
      await storage.put(p.originalKey, p.buffer, p.mime);
      written.push(p.originalKey);
      for (const kind of OVERLAY_KINDS) {
        const o = p.overlays[kind];
        if (!o) continue;
        await storage.put(o.key, o.data, o.mime);
        written.push(o.key);
      }
    }
    return written;
  } catch (err) {
    await removeFiles(storage, written);
    throw err;
  }
}

async function removeFiles(storage: Storage, keys: string[]): Promise<void> {
  await Promise.allSettled(keys.map((k) => storage.delete(k)));
}

/** Result row data: overlay base64 replaced by storage keys everywhere (evidence and rawResponse). */
function resultData(p: PreparedImage): Prisma.ResultCreateWithoutImageInput {
  const a = p.analysis;
  const overlayKeys = {} as Record<OverlayKind, string | null>;
  const rawOverlays: Record<string, string | null> = {};
  for (const kind of OVERLAY_KINDS) {
    overlayKeys[kind] = p.overlays[kind]?.key ?? null;
    rawOverlays[`${kind}_png`] = p.overlays[kind] ? `storage:${p.overlays[kind]!.key}` : null;
  }
  const { overlays: _omit, ...evidenceRest } = a.evidence;
  const raw = { ...a, evidence: { ...a.evidence, overlays: rawOverlays } };
  return {
    vsi: typeof a.severity.vsi === 'number' && Number.isFinite(a.severity.vsi) ? a.severity.vsi : null,
    probs: toJson(a.severity.probs),
    decision: a.decision.code,
    reasons: toJson(a.decision.reasons),
    evidence: toJson({ ...evidenceRest, overlays: overlayKeys }),
    quality: toJson(a.quality),
    ood: toJson(a.ood),
    bleeding: toJson(a.bleeding),
    severity: toJson(a.severity),
    modelVersion: a.model_version,
    rawResponse: toJson(raw),
  };
}

function imageCreateData(p: PreparedImage): Prisma.ImageCreateWithoutScreeningInput {
  return {
    id: p.id,
    slot: p.slot,
    eye: p.eye as Eye,
    path: p.originalKey,
    originalName: p.originalName,
    mime: p.mime,
    sizeBytes: p.buffer.length,
    md5: p.md5,
    result: { create: resultData(p) },
  };
}

/** Analyse images one after another (keeps GPU memory predictable); the first failure aborts. */
export async function analyzeImages(ml: MlService, images: NewImage[], fields: AnalyzeFields): Promise<MlAnalyzeResponse[]> {
  const out: MlAnalyzeResponse[] = [];
  for (const img of images) {
    out.push(await ml.analyze({ buffer: img.buffer, filename: img.originalName, mime: img.mime }, fields));
  }
  return out;
}

export async function loadScreening(prisma: PrismaClient, id: string): Promise<ScreeningFull | null> {
  return prisma.screening.findUnique({ where: { id }, include: screeningInclude });
}

function validateImages(images: NewImage[]): void {
  if (images.length < MIN_IMAGES_PER_SCREENING || images.length > MAX_IMAGES_PER_SCREENING) {
    throw new HttpError(400, 'IMAGE_COUNT', 'Upload between 1 and 4 images per screening.');
  }
  for (const img of images) {
    if (sniffImageMime(img.buffer) !== img.mime) {
      throw new HttpError(415, 'UNSUPPORTED_MEDIA_TYPE', 'Only JPEG and PNG photos are accepted.');
    }
  }
}

export async function createScreening(deps: ScreeningDeps, input: NewScreening, images: NewImage[]): Promise<ScreeningFull> {
  validateImages(images);
  const patient = await deps.prisma.patient.findUnique({ where: { id: input.patientId } });
  if (!patient) throw notFound('Patient');

  const fields: AnalyzeFields = {
    ga_weeks: patient.gaWeeks,
    bw_grams: patient.bwGrams,
    pma_weeks: input.pmaWeeks ?? null,
    camera: input.camera ?? null,
  };
  const analyses = await analyzeImages(deps.ml, images, fields);

  const screeningId = crypto.randomUUID();
  const prepared = images.map((img, i) => prepareImage(screeningId, i, img, analyses[i]!));
  const written = await writeFiles(deps.storage, prepared);
  try {
    return await deps.prisma.screening.create({
      data: {
        id: screeningId,
        patientId: patient.id,
        pmaWeeks: input.pmaWeeks ?? null,
        camera: input.camera ?? null,
        operatorId: input.operatorId,
        date: input.date ?? new Date(),
        summaryDecision: summaryDecision(analyses.map((a) => a.decision.code)),
        images: { create: prepared.map(imageCreateData) },
      },
      include: screeningInclude,
    });
  } catch (err) {
    await removeFiles(deps.storage, written);
    throw err;
  }
}

export interface RetakeOutcome {
  screening: ScreeningFull;
  replacedImageId: string;
  newImageId: string;
}

/** Replace one photo of a screening (one-tap retake), re-analyse it and recompute the summary decision. */
export async function retakeImage(
  deps: ScreeningDeps,
  screeningId: string,
  imageId: string,
  img: Omit<NewImage, 'eye'> & { eye?: EyeCode },
): Promise<RetakeOutcome> {
  const screening = await deps.prisma.screening.findUnique({
    where: { id: screeningId },
    include: { patient: true, images: true },
  });
  if (!screening) throw notFound('Screening');
  const old = screening.images.find((i) => i.id === imageId);
  if (!old) throw notFound('Image');
  if (old.replacedAt) throw new HttpError(409, 'IMAGE_REPLACED', 'This photo has already been replaced by a retake.');

  const image: NewImage = { ...img, eye: img.eye ?? (old.eye as EyeCode) };
  validateImages([image]);
  const [analysis] = await analyzeImages(deps.ml, [image], {
    ga_weeks: screening.patient.gaWeeks,
    bw_grams: screening.patient.bwGrams,
    pma_weeks: screening.pmaWeeks,
    camera: screening.camera,
  });
  const prepared = prepareImage(screening.id, old.slot, image, analysis!);
  const written = await writeFiles(deps.storage, [prepared]);
  try {
    await deps.prisma.$transaction(async (tx) => {
      const upd = await tx.image.updateMany({ where: { id: old.id, replacedAt: null }, data: { replacedAt: new Date() } });
      if (upd.count !== 1) throw new HttpError(409, 'IMAGE_REPLACED', 'This photo has already been replaced by a retake.');
      await tx.image.create({ data: { ...imageCreateData(prepared), screening: { connect: { id: screening.id } } } });
      const current = await tx.image.findMany({
        where: { screeningId: screening.id, replacedAt: null },
        select: { result: { select: { decision: true } } },
      });
      await tx.screening.update({
        where: { id: screening.id },
        data: { summaryDecision: summaryDecision(current.map((c) => c.result?.decision ?? 'NOT_SURE')) },
      });
    });
  } catch (err) {
    await removeFiles(deps.storage, written);
    throw err;
  }
  const updated = await loadScreening(deps.prisma, screening.id);
  if (!updated) throw notFound('Screening');
  return { screening: updated, replacedImageId: old.id, newImageId: prepared.id };
}
