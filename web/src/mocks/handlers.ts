/**
 * MSW v2 request handlers implementing the API contract (docs/INTERFACES.md §7) against an in-memory MockDb.
 * Used by the browser worker (`--mode mock`), Vitest (msw/node) and the e2e:mock Playwright project.
 *
 * Deterministic behaviour for tests: an uploaded file whose name contains "blurry" (or "retake") fails the quality
 * check (decision RETAKE); any other file passes and gets a STUB result seeded by its name and size.
 */
import { delay, http, HttpResponse, type HttpHandler } from 'msw';
import { MockDb, seedMockDb, type MockImage } from './db';
import { minimalPdf, MOCK_DISCLAIMER, MOCK_PASSWORD, MOCK_USER, overlaySvg, stubResult } from './fixtures';

export interface MockSession {
  isSignedIn(): boolean;
  setSignedIn(v: boolean): void;
}

export function memorySession(initial = false): MockSession {
  let signedIn = initial;
  return {
    isSignedIn: () => signedIn,
    setSignedIn: (v) => {
      signedIn = v;
    },
  };
}

/** Session kept in sessionStorage so a page reload stays signed in (browser mock only). */
export function storageSession(key = 'rop.mock.session'): MockSession {
  const mem = memorySession(false);
  return {
    isSignedIn: () => {
      try {
        return window.sessionStorage.getItem(key) === '1' || mem.isSignedIn();
      } catch {
        return mem.isSignedIn();
      }
    },
    setSignedIn: (v) => {
      mem.setSignedIn(v);
      try {
        if (v) window.sessionStorage.setItem(key, '1');
        else window.sessionStorage.removeItem(key);
      } catch {
        /* storage blocked: memory only */
      }
    },
  };
}

export interface MockOptions {
  db?: MockDb;
  session?: MockSession;
  /** Artificial analysis latency in ms (browser: makes the stepped progress visible; tests: 0). */
  analyzeDelayMs?: number;
  /** Model card to serve (default: untrained). */
  modelCard?: Record<string, unknown>;
}

const ENVELOPE = { disclaimer: MOCK_DISCLAIMER, modelVersion: 'STUB', demoMode: true } as const;
const ALLOWED = ['image/jpeg', 'image/png'];
const MAX_BYTES = 10 * 1024 * 1024;

function apiError(status: number, code: string, message: string) {
  return HttpResponse.json({ error: { code, message } }, { status });
}

function normalizeEye(v: unknown): 'OD' | 'OS' | 'UNKNOWN' {
  const s = typeof v === 'string' ? v.toUpperCase() : '';
  return s === 'OD' || s === 'OS' ? s : 'UNKNOWN';
}

function numField(v: FormDataEntryValue | null): number | null {
  if (typeof v !== 'string' || v.trim() === '') return null;
  const n = Number(v);
  return Number.isFinite(n) ? n : null;
}

function isFileLike(v: FormDataEntryValue): v is File {
  return typeof v !== 'string';
}

function analyse(file: File, imageId: string) {
  const fail = /blurry|retake/i.test(file.name);
  return stubResult(`${file.name}:${file.size}`, { imageId, qualityFail: fail });
}

export function createHandlers(opts: MockOptions = {}): HttpHandler[] {
  const db = opts.db ?? seedMockDb();
  const session = opts.session ?? memorySession(false);
  const analyzeDelay = opts.analyzeDelayMs ?? 0;
  const modelCard = opts.modelCard ?? { trained: false, message: 'not trained yet' };

  const requireAuth = () => (session.isSignedIn() ? null : apiError(401, 'UNAUTHENTICATED', 'Please sign in to continue.'));

  return [
    http.get('*/api/health', () =>
      HttpResponse.json({ status: 'ok', mode: 'stub', modelVersion: 'STUB', demoMode: true, mock: true }),
    ),

    http.post('*/api/auth/login', async ({ request }) => {
      const body = (await request.json().catch(() => ({}))) as { email?: string; password?: string };
      if (body.email?.trim().toLowerCase() !== MOCK_USER.email || body.password !== MOCK_PASSWORD) {
        return apiError(401, 'INVALID_CREDENTIALS', 'Email or password is not correct.');
      }
      session.setSignedIn(true);
      return HttpResponse.json({ user: MOCK_USER });
    }),

    http.post('*/api/auth/logout', () => {
      session.setSignedIn(false);
      return new HttpResponse(null, { status: 204 });
    }),

    http.get('*/api/me', () => requireAuth() ?? HttpResponse.json({ user: MOCK_USER })),

    http.get('*/api/model-card', () => requireAuth() ?? HttpResponse.json(modelCard)),

    http.get('*/api/patients', ({ request }) => {
      const denied = requireAuth();
      if (denied) return denied;
      const q = (new URL(request.url).searchParams.get('query') ?? '').trim().toLowerCase();
      const patients = db.patients
        .filter((p) => !q || p.babyCode.toLowerCase().includes(q))
        .map((p) => {
          const latest = db.screeningsOf(p.id)[0];
          return { ...p, latestScreening: latest ? db.serializeScreening(latest) : null };
        });
      return HttpResponse.json({ patients, ...ENVELOPE });
    }),

    http.post('*/api/patients', async ({ request }) => {
      const denied = requireAuth();
      if (denied) return denied;
      const body = (await request.json().catch(() => ({}))) as { babyCode?: string; gaWeeks?: number; bwGrams?: number };
      const code = body.babyCode?.trim();
      if (!code) return apiError(400, 'VALIDATION', 'Baby code is required.');
      if (db.patients.some((p) => p.babyCode.toLowerCase() === code.toLowerCase())) {
        return apiError(409, 'DUPLICATE', 'A baby with this code already exists. Search for it instead.');
      }
      const patient = db.addPatient({ babyCode: code, gaWeeks: body.gaWeeks ?? null, bwGrams: body.bwGrams ?? null });
      return HttpResponse.json({ patient }, { status: 201 });
    }),

    http.get('*/api/patients/:id', ({ params }) => {
      const denied = requireAuth();
      if (denied) return denied;
      const p = db.findPatient(String(params.id));
      if (!p) return apiError(404, 'NOT_FOUND', 'Patient not found.');
      return HttpResponse.json({
        patient: p,
        screenings: db.screeningsOf(p.id).map((s) => db.serializeScreening(s)),
        vsiTrend: db.vsiTrend(p.id),
        ...ENVELOPE,
      });
    }),

    http.get('*/api/screenings', ({ request }) => {
      const denied = requireAuth();
      if (denied) return denied;
      const limit = Math.min(50, Math.max(1, Number(new URL(request.url).searchParams.get('limit') ?? 10) || 10));
      const list = db.screenings
        .slice()
        .sort((a, b) => Date.parse(b.createdAt) - Date.parse(a.createdAt))
        .slice(0, limit)
        .map((s) => db.serializeScreening(s));
      return HttpResponse.json({ screenings: list, ...ENVELOPE });
    }),

    http.post('*/api/screenings', async ({ request }) => {
      const denied = requireAuth();
      if (denied) return denied;
      const form = await request.formData();
      const patientId = String(form.get('patientId') ?? '');
      if (!db.findPatient(patientId)) return apiError(404, 'NOT_FOUND', 'Patient not found.');
      const files = form.getAll('images').filter(isFileLike);
      if (files.length < 1 || files.length > 4) return apiError(400, 'VALIDATION', 'Upload between 1 and 4 images.');
      for (const f of files) {
        if (!ALLOWED.includes(f.type)) return apiError(415, 'UNSUPPORTED_MEDIA', 'Only JPEG or PNG photos can be used.');
        if (f.size > MAX_BYTES) return apiError(413, 'TOO_LARGE', 'A photo is too large (10 MB maximum).');
      }
      let eyes: unknown[] = [];
      try {
        const parsed: unknown = JSON.parse(String(form.get('eyes') ?? '[]'));
        eyes = Array.isArray(parsed) ? parsed : [];
      } catch {
        return apiError(400, 'VALIDATION', 'eyes must be a JSON array.');
      }
      if (analyzeDelay) await delay(analyzeDelay);
      const now = new Date().toISOString();
      const dateField = String(form.get('date') ?? '');
      const date = /^\d{4}-\d{2}-\d{2}$/.test(dateField) ? `${dateField}T${now.slice(11)}` : now;
      const id = db.nextId('s');
      const images: MockImage[] = files.map((file, slot) => {
        const imageId = db.nextId('i');
        return db.addImage({
          id: imageId,
          screeningId: id,
          slot,
          eye: normalizeEye(eyes[slot]),
          originalName: file.name,
          mime: file.type,
          blob: file,
          svg: null,
          replacedAt: null,
          result: analyse(file, imageId),
        });
      });
      const screening = {
        id,
        patientId,
        pmaWeeks: numField(form.get('pmaWeeks')),
        camera: typeof form.get('camera') === 'string' ? String(form.get('camera')) : null,
        date,
        createdAt: now,
        images,
      };
      db.screenings.push(screening);
      return HttpResponse.json({ screening: db.serializeScreening(screening), ...ENVELOPE }, { status: 201 });
    }),

    http.post('*/api/screenings/:id/images/:imageId/retake', async ({ request, params }) => {
      const denied = requireAuth();
      if (denied) return denied;
      const s = db.findScreening(String(params.id));
      if (!s) return apiError(404, 'NOT_FOUND', 'Screening not found.');
      const idx = s.images.findIndex((im) => im.id === String(params.imageId));
      const old = s.images[idx];
      if (!old) return apiError(404, 'NOT_FOUND', 'Image not found.');
      const form = await request.formData();
      const file = form.get('image');
      if (!file || typeof file === 'string') return apiError(400, 'VALIDATION', 'An image file is required.');
      if (!ALLOWED.includes(file.type)) return apiError(415, 'UNSUPPORTED_MEDIA', 'Only JPEG or PNG photos can be used.');
      if (analyzeDelay) await delay(analyzeDelay);
      const newId = db.nextId('i');
      old.replacedAt = new Date().toISOString();
      const replacement = db.addImage({
        ...old,
        id: newId,
        originalName: file.name,
        mime: file.type,
        blob: file,
        svg: null,
        replacedAt: null,
        result: analyse(file, newId),
      });
      s.images = s.images.map((im, i) => (i === idx ? replacement : im));
      return HttpResponse.json({
        screening: db.serializeScreening(s),
        replacedImageId: old.id,
        newImageId: newId,
        ...ENVELOPE,
      });
    }),

    http.get('*/api/screenings/:id/report.pdf', ({ params }) => {
      const denied = requireAuth();
      if (denied) return denied;
      const s = db.findScreening(String(params.id));
      if (!s) return apiError(404, 'NOT_FOUND', 'Screening not found.');
      const p = db.findPatient(s.patientId);
      const pdf = minimalPdf([
        'ROP screening support report (DEMO - models not trained)',
        MOCK_DISCLAIMER,
        `Baby: ${p?.babyCode ?? '-'}   Visit: ${s.date.slice(0, 10)}   PMA: ${s.pmaWeeks ?? '-'} weeks`,
        `Overall suggestion: ${db.summaryDecision(s) ?? '-'}`,
        'Model version: STUB (mock API)',
      ]);
      return new HttpResponse(pdf, {
        headers: {
          'Content-Type': 'application/pdf',
          'Content-Disposition': `attachment; filename="report-${s.id}.pdf"`,
        },
      });
    }),

    http.get('*/api/screenings/:id', ({ params }) => {
      const denied = requireAuth();
      if (denied) return denied;
      const s = db.findScreening(String(params.id));
      if (!s) return apiError(404, 'NOT_FOUND', 'Screening not found.');
      return HttpResponse.json({ screening: db.serializeScreening(s), ...ENVELOPE });
    }),

    http.get('*/api/images/:id/overlays/:kind', ({ params }) => {
      const denied = requireAuth();
      if (denied) return denied;
      if (!db.images.has(String(params.id))) return apiError(404, 'NOT_FOUND', 'Image not found.');
      return new HttpResponse(overlaySvg(String(params.kind)), { headers: { 'Content-Type': 'image/svg+xml' } });
    }),

    http.get('*/api/images/:id', ({ params }) => {
      const denied = requireAuth();
      if (denied) return denied;
      const im = db.images.get(String(params.id));
      if (!im) return apiError(404, 'NOT_FOUND', 'Image not found.');
      if (im.blob) return new HttpResponse(im.blob, { headers: { 'Content-Type': im.mime } });
      return new HttpResponse(im.svg ?? '', { headers: { 'Content-Type': 'image/svg+xml' } });
    }),
  ];
}
