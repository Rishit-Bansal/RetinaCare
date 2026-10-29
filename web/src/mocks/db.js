/**
 * In-memory mock database for the mock API (dev `--mode mock`, unit tests, e2e:mock).
 * Mirrors the API's serialised shapes (api/src/services/serialize) closely enough for the client normalisers.
 *
 * Shapes:
 *   patient   { id, babyCode, gaWeeks, bwGrams, createdAt }
 *   image     { id, screeningId, slot, eye: 'OD'|'OS'|'UNKNOWN', originalName, mime, blob, svg, replacedAt, result }
 *             (`blob` = uploaded bytes, or `svg` = placeholder for seeded images)
 *   screening { id, patientId, pmaWeeks, camera, date, createdAt, images: image[] }
 */
import { fundusSvg, MOCK_USER, overlaySvg, stubResult, svgDataUri } from './fixtures';

const PRIORITY = ['REFER_URGENT', 'REFER_REVIEW', 'NOT_SURE', 'RETAKE', 'NO_REFERRAL'];
const OVERLAY_URL_RE = /^\/api\/images\/[^/]+\/overlays\/([a-z]+)$/;

function decisionOf(r) {
  return typeof r.decision === 'string' ? r.decision : (r.decision?.code ?? 'NOT_SURE');
}

/*
 * The mock runs inside the page, so the browser cannot load `/api/images/...` from it. Image links are therefore
 * handed out as data: URLs (seeded placeholders and overlays) or blob: URLs (uploaded photos).
 */
const objectUrls = new WeakMap();
function blobUrl(blob) {
  let url = objectUrls.get(blob);
  if (!url) {
    url = URL.createObjectURL(blob);
    objectUrls.set(blob, url);
  }
  return url;
}

export function imageSrc(im) {
  return im.blob ? blobUrl(im.blob) : svgDataUri(im.svg ?? '');
}

function withLoadableOverlays(result) {
  const overlays = result?.evidence?.overlays;
  if (!overlays) return result;
  const mapped = {};
  for (const [kind, value] of Object.entries(overlays)) {
    const m = typeof value === 'string' ? OVERLAY_URL_RE.exec(value) : null;
    mapped[kind] = m ? svgDataUri(overlaySvg(m[1])) : value;
  }
  return { ...result, evidence: { ...result.evidence, overlays: mapped } };
}

export class MockDb {
  patients = [];
  screenings = [];
  /** Every image ever stored (replaced ones stay retrievable). */
  images = new Map();
  seq = 100;

  nextId(prefix) {
    this.seq += 1;
    return `${prefix}-${this.seq}`;
  }

  addPatient({ id, babyCode, gaWeeks, bwGrams, createdAt }) {
    const patient = { id: id ?? this.nextId('p'), babyCode, gaWeeks, bwGrams, createdAt: createdAt ?? new Date().toISOString() };
    this.patients.push(patient);
    return patient;
  }

  addImage(img) {
    this.images.set(img.id, img);
    return img;
  }

  findScreening(id) {
    return this.screenings.find((s) => s.id === id);
  }

  findPatient(id) {
    return this.patients.find((p) => p.id === id);
  }

  summaryDecision(s) {
    const codes = new Set(s.images.map((im) => decisionOf(im.result)));
    return PRIORITY.find((c) => codes.has(c)) ?? null;
  }

  serializeImage(im) {
    return {
      id: im.id,
      slot: im.slot,
      eye: im.eye,
      originalName: im.originalName,
      mime: im.mime,
      url: imageSrc(im),
      result: withLoadableOverlays(im.result),
    };
  }

  serializeScreening(s) {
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

  /** Screenings and current photos of one baby (registry columns). */
  countsOf(patientId) {
    const list = this.screeningsOf(patientId);
    return { screeningCount: list.length, imageCount: list.reduce((n, s) => n + s.images.length, 0) };
  }

  screeningsOf(patientId) {
    return this.screenings.filter((s) => s.patientId === patientId).sort((a, b) => Date.parse(b.date) - Date.parse(a.date));
  }

  /** Same rule as the API: highest VSI per screening among readable, non-flagged images; oldest first. */
  vsiTrend(patientId) {
    return this.screeningsOf(patientId)
      .slice()
      .reverse()
      .flatMap((s) => {
        const usable = s.images.filter((im) => decisionOf(im.result) !== 'RETAKE' && im.result.ood?.flag !== true && typeof im.result.vsi === 'number');
        if (usable.length === 0) return [];
        const best = usable.reduce((a, b) => (b.result.vsi > a.result.vsi ? b : a));
        return [{ screeningId: s.id, date: s.date, pmaWeeks: s.pmaWeeks, vsi: best.result.vsi, eye: best.eye }];
      });
  }
}

/** Deterministic seed: three babies, one with three visits (for the VSI trend). */
export function seedMockDb(db = new MockDb()) {
  const b1 = db.addPatient({ id: 'p-1', babyCode: 'BABY-001', gaWeeks: 27, bwGrams: 900, createdAt: '2026-08-20T08:00:00.000Z' });
  const b2 = db.addPatient({ id: 'p-2', babyCode: 'BABY-002', gaWeeks: 29, bwGrams: 1150, createdAt: '2026-09-02T08:00:00.000Z' });
  db.addPatient({ id: 'p-3', babyCode: 'BABY-003', gaWeeks: 31, bwGrams: 1400, createdAt: '2026-09-20T08:00:00.000Z' });

  const visits = [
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
    db.screenings.push({ id: v.id, patientId: v.patientId, pmaWeeks: v.pma, camera: v.camera, date: v.date, createdAt: v.date, images });
  }
  return db;
}
