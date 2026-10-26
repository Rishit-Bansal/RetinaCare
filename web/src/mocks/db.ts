/**
 * In-memory mock database for the MSW API mock (dev `--mode mock`, unit tests, e2e:mock).
 * Mirrors the API's serialised shapes (api/src/services/serialize.ts) closely enough for the client normalisers.
 */
import type { RawResult } from '../api/types';
import { fundusSvg, MOCK_USER, stubResult } from './fixtures';

export interface MockPatient {
  id: string;
  babyCode: string;
  gaWeeks: number | null;
  bwGrams: number | null;
  createdAt: string;
}

export interface MockImage {
  id: string;
  screeningId: string;
  slot: number;
  eye: 'OD' | 'OS' | 'UNKNOWN';
  originalName: string;
  mime: string;
  /** Uploaded bytes, or an SVG placeholder for seeded images. */
  blob: Blob | null;
  svg: string | null;
  replacedAt: string | null;
  result: RawResult;
}

export interface MockScreening {
  id: string;
  patientId: string;
  pmaWeeks: number | null;
  camera: string | null;
  date: string;
  createdAt: string;
  images: MockImage[];
}

const PRIORITY = ['REFER_URGENT', 'REFER_REVIEW', 'NOT_SURE', 'RETAKE', 'NO_REFERRAL'];

function decisionOf(r: RawResult): string {
  return typeof r.decision === 'string' ? r.decision : (r.decision?.code ?? 'NOT_SURE');
}

export class MockDb {
  patients: MockPatient[] = [];
  screenings: MockScreening[] = [];
  /** Every image ever stored (replaced ones stay retrievable). */
  images = new Map<string, MockImage>();
  private seq = 100;

  nextId(prefix: string): string {
    this.seq += 1;
    return `${prefix}-${this.seq}`;
  }

  addPatient(p: Omit<MockPatient, 'id' | 'createdAt'> & { id?: string; createdAt?: string }): MockPatient {
    const patient: MockPatient = {
      id: p.id ?? this.nextId('p'),
      babyCode: p.babyCode,
      gaWeeks: p.gaWeeks,
      bwGrams: p.bwGrams,
      createdAt: p.createdAt ?? new Date().toISOString(),
    };
    this.patients.push(patient);
    return patient;
  }

  addImage(img: MockImage): MockImage {
    this.images.set(img.id, img);
    return img;
  }

  findScreening(id: string): MockScreening | undefined {
    return this.screenings.find((s) => s.id === id);
  }

  findPatient(id: string): MockPatient | undefined {
    return this.patients.find((p) => p.id === id);
  }

  summaryDecision(s: MockScreening): string | null {
    const codes = new Set(s.images.map((im) => decisionOf(im.result)));
    return PRIORITY.find((c) => codes.has(c)) ?? null;
  }

  serializeImage(im: MockImage) {
    return {
      id: im.id,
      slot: im.slot,
      eye: im.eye,
      originalName: im.originalName,
      mime: im.mime,
      url: `/api/images/${encodeURIComponent(im.id)}`,
      result: im.result,
    };
  }

  serializeScreening(s: MockScreening) {
    const p = this.findPatient(s.patientId);
    return {
      id: s.id,
      patientId: s.patientId,
      patient: p ? { id: p.id, babyCode: p.babyCode, gaWeeks: p.gaWeeks, bwGrams: p.bwGrams } : null,
      pmaWeeks: s.pmaWeeks,
      camera: s.camera,
      date: s.date,
      createdAt: s.createdAt,
      operator: { id: MOCK_USER.id, name: MOCK_USER.name, email: MOCK_USER.email, role: MOCK_USER.role },
      summaryDecision: this.summaryDecision(s),
      modelVersion: 'STUB',
      demoMode: true,
      images: s.images.map((im) => this.serializeImage(im)),
      reportUrl: `/api/screenings/${encodeURIComponent(s.id)}/report.pdf`,
    };
  }

  screeningsOf(patientId: string): MockScreening[] {
    return this.screenings
      .filter((s) => s.patientId === patientId)
      .sort((a, b) => Date.parse(b.date) - Date.parse(a.date));
  }

  /** Same rule as the API: highest VSI per screening among readable, non-flagged images; oldest first. */
  vsiTrend(patientId: string) {
    return this.screeningsOf(patientId)
      .slice()
      .reverse()
      .flatMap((s) => {
        const usable = s.images.filter((im) => decisionOf(im.result) !== 'RETAKE' && im.result.ood?.flag !== true && typeof im.result.vsi === 'number');
        if (usable.length === 0) return [];
        const best = usable.reduce((a, b) => ((b.result.vsi as number) > (a.result.vsi as number) ? b : a));
        return [{ screeningId: s.id, date: s.date, pmaWeeks: s.pmaWeeks, vsi: best.result.vsi as number, eye: best.eye }];
      });
  }
}

/** Deterministic seed: three babies, one with three visits (for the VSI trend). */
export function seedMockDb(db: MockDb = new MockDb()): MockDb {
  const b1 = db.addPatient({ id: 'p-1', babyCode: 'BABY-001', gaWeeks: 27, bwGrams: 900, createdAt: '2026-08-20T08:00:00.000Z' });
  const b2 = db.addPatient({ id: 'p-2', babyCode: 'BABY-002', gaWeeks: 29, bwGrams: 1150, createdAt: '2026-09-02T08:00:00.000Z' });
  db.addPatient({ id: 'p-3', babyCode: 'BABY-003', gaWeeks: 31, bwGrams: 1400, createdAt: '2026-09-20T08:00:00.000Z' });

  const visits: Array<{ id: string; patientId: string; pma: number; date: string; camera: string; eyes: Array<'OD' | 'OS'> }> = [
    { id: 's-1', patientId: b1.id, pma: 31, date: '2026-09-01T09:00:00.000Z', camera: 'retcam3', eyes: ['OD', 'OS'] },
    { id: 's-2', patientId: b1.id, pma: 33, date: '2026-09-15T09:00:00.000Z', camera: 'retcam3', eyes: ['OD', 'OS'] },
    { id: 's-3', patientId: b1.id, pma: 35, date: '2026-09-29T09:00:00.000Z', camera: 'neo', eyes: ['OD', 'OS'] },
    { id: 's-4', patientId: b2.id, pma: 32, date: '2026-10-06T09:00:00.000Z', camera: 'retcam_shuttle', eyes: ['OD'] },
  ];
  for (const v of visits) {
    const images = v.eyes.map((eye, slot) => {
      const id = `${v.id}-i${slot + 1}`;
      return db.addImage({
        id,
        screeningId: v.id,
        slot,
        eye,
        originalName: `${id}.svg`,
        mime: 'image/svg+xml',
        blob: null,
        svg: fundusSvg(id),
        replacedAt: null,
        result: stubResult(`seed:${id}`, { imageId: id }),
      });
    });
    db.screenings.push({
      id: v.id,
      patientId: v.patientId,
      pmaWeeks: v.pma,
      camera: v.camera,
      date: v.date,
      createdAt: v.date,
      images,
    });
  }
  return db;
}
