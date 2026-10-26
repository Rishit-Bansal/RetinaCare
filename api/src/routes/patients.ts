/**
 * Patients (babies): GET /api/patients?query=&limit=, POST /api/patients, GET /api/patients/:id.
 * Responses that carry results include the disclaimer and model version (resultEnvelope).
 */
import type { Prisma } from '@prisma/client';
import { Router } from 'express';
import { z } from 'zod';
import { currentUser } from '../auth';
import type { AppDeps } from '../deps';
import { HttpError, notFound } from '../errors';
import { clientIp, writeAudit } from '../services/audit';
import {
  resultEnvelope,
  screeningInclude,
  screeningModelVersions,
  serializePatient,
  serializeScreening,
  vsiTrend,
  type ScreeningFull,
} from '../services/serialize';
import { idParam, limitQuery, optionalNumber } from '../validation';

const CreatePatientBody = z.object({
  babyCode: z
    .string({ error: 'babyCode is required' })
    .trim()
    .min(1, 'babyCode is required')
    .max(64, 'babyCode must be at most 64 characters')
    .regex(/^[A-Za-z0-9][A-Za-z0-9 ._/-]*$/, 'babyCode may contain letters, digits, spaces and . _ / -'),
  gaWeeks: optionalNumber(20, 45, 'gaWeeks'),
  bwGrams: optionalNumber(200, 7000, 'bwGrams'),
});

const ListQuery = z.object({
  query: z.string().trim().max(64).optional(),
  limit: limitQuery(50, 200),
});

const latestScreeningArgs = {
  orderBy: [{ date: 'desc' }, { createdAt: 'desc' }],
  take: 1,
  include: screeningInclude,
} satisfies Prisma.Patient$screeningsArgs;

export function patientsRouter(deps: AppDeps): Router {
  const { prisma, logger } = deps;
  const router = Router();

  router.get('/', async (req, res) => {
    const q = ListQuery.parse(req.query);
    const where: Prisma.PatientWhereInput = q.query ? { babyCode: { contains: q.query, mode: 'insensitive' } } : {};
    const patients = await prisma.patient.findMany({
      where,
      orderBy: [{ createdAt: 'desc' }],
      take: q.limit,
      include: { screenings: latestScreeningArgs },
    });
    // Most recently screened first; babies never screened keep their registration order at the end.
    const latestTime = (p: (typeof patients)[number]) => p.screenings[0]?.date.getTime() ?? -Infinity;
    const sorted = [...patients].sort((a, b) => latestTime(b) - latestTime(a));
    const versions = sorted.flatMap((p) => (p.screenings[0] ? screeningModelVersions(p.screenings[0]) : []));
    res.json({
      patients: sorted.map((p) => ({
        ...serializePatient(p),
        latestScreening: p.screenings[0] ? serializeScreening(p.screenings[0] as ScreeningFull) : null,
      })),
      ...resultEnvelope(versions),
    });
  });

  router.post('/', async (req, res) => {
    const user = currentUser(res);
    const body = CreatePatientBody.parse(req.body ?? {});
    const existing = await prisma.patient.findUnique({ where: { babyCode: body.babyCode } });
    if (existing) throw new HttpError(409, 'BABY_CODE_EXISTS', `A baby with code "${body.babyCode}" is already registered.`);
    const patient = await prisma.patient.create({
      data: { babyCode: body.babyCode, gaWeeks: body.gaWeeks ?? null, bwGrams: body.bwGrams ?? null, createdBy: user.id },
    });
    await writeAudit(prisma, logger, {
      userId: user.id,
      action: 'patient.create',
      entity: 'Patient',
      entityId: patient.id,
      meta: { babyCode: patient.babyCode },
      ip: clientIp(req),
    });
    res.status(201).json({ patient: { ...serializePatient(patient), latestScreening: null } });
  });

  router.get('/:id', async (req, res) => {
    const id = idParam.parse(req.params.id);
    const patient = await prisma.patient.findUnique({
      where: { id },
      include: { screenings: { orderBy: [{ date: 'desc' }, { createdAt: 'desc' }], include: screeningInclude } },
    });
    if (!patient) throw notFound('Patient');
    const screenings = patient.screenings as ScreeningFull[];
    const versions = screenings.flatMap(screeningModelVersions);
    res.json({
      patient: {
        ...serializePatient(patient),
        latestScreening: screenings[0] ? serializeScreening(screenings[0]) : null,
      },
      screenings: screenings.map(serializeScreening),
      vsiTrend: vsiTrend(screenings),
      ...resultEnvelope(versions),
    });
  });

  return router;
}
