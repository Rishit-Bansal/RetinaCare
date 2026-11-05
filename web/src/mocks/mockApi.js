/**
 * In-memory mock of the Node API (docs/API.md, INTERFACES §7) for mock builds, unit tests and the e2e:mock run.
 *
 * `createMockApi()` returns an object with a `fetch(url, init)` function that has the same signature as the
 * browser's fetch: the API client is pointed at it with `setFetch(api.fetch)` (src/mocks/browser.js in mock builds,
 * src/test/mockApi.js in unit tests). Requests never leave the page and every visitor gets their own data.
 *
 * Deterministic behaviour for tests: an uploaded file whose name contains "blurry" (or "retake") fails the quality
 * check (decision RETAKE); any other file passes and gets a STUB result seeded by its name and size.
 */
import { seedMockDb } from './db';
import { minimalPdf, MOCK_DISCLAIMER, MOCK_PASSWORD, MOCK_USER, overlaySvg, stubResult } from './fixtures';

/**
 * Session flag kept in memory (unit tests). `setSignedIn(true, userId)` also remembers who signed in, so a new mock
 * API on the same session (a page reload in the browser mock) answers /api/me with that user; signing out forgets it.
 */
export function memorySession(initial = false) {
  let signedIn = initial;
  let user = null;
  return {
    isSignedIn: () => signedIn,
    userId: () => user,
    setSignedIn: (v, userId = null) => {
      signedIn = v;
      user = v ? userId : null;
    },
  };
}

/** Session kept in sessionStorage so a page reload stays signed in, as the same user (browser mock only). */
export function storageSession(key = 'rop.mock.session') {
  const mem = memorySession(false);
  const stored = () => {
    try {
      return window.sessionStorage.getItem(key);
    } catch {
      return null;
    }
  };
  return {
    isSignedIn: () => stored() !== null || mem.isSignedIn(),
    // '1' (from ?mock-session=1 or an older build) means signed in without a remembered user: the demo worker.
    userId: () => (stored() !== null && stored() !== '1' ? stored() : mem.userId()),
    setSignedIn: (v, userId = null) => {
      mem.setSignedIn(v, userId);
      try {
        if (v) window.sessionStorage.setItem(key, userId || '1');
        else window.sessionStorage.removeItem(key);
      } catch {
        /* storage blocked: memory only */
      }
    },
  };
}

const ENVELOPE = { disclaimer: MOCK_DISCLAIMER, modelVersion: 'STUB', demoMode: true };
const ALLOWED = ['image/jpeg', 'image/png'];
const MAX_BYTES = 10 * 1024 * 1024;
const MAX_SESSION_IMAGES = 12;
const PRIORITY_CODES = ['REFER_URGENT', 'REFER_REVIEW', 'NOT_SURE', 'RETAKE', 'NO_REFERRAL'];

/** A JSON reply with the API's disclaimer header. */
export function jsonResponse(body, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json', 'X-Disclaimer': MOCK_DISCLAIMER },
  });
}

/** The API's error body: `{ error: { code, message }, disclaimer }`. */
export function apiError(status, code, message) {
  return jsonResponse({ error: { code, message }, disclaimer: MOCK_DISCLAIMER }, status);
}

function fileResponse(body, contentType, extraHeaders = {}) {
  return new Response(body, { status: 200, headers: { 'Content-Type': contentType, 'X-Disclaimer': MOCK_DISCLAIMER, ...extraHeaders } });
}

function normalizeEye(v) {
  const s = typeof v === 'string' ? v.toUpperCase() : '';
  return s === 'OD' || s === 'OS' ? s : 'UNKNOWN';
}

function numField(v) {
  if (typeof v !== 'string' || v.trim() === '') return null;
  const n = Number(v);
  return Number.isFinite(n) ? n : null;
}

const isFile = (v) => v !== null && typeof v === 'object' && typeof v.name === 'string' && typeof v.size === 'number';
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function analyse(file, imageId) {
  const fail = /blurry|retake/i.test(file.name);
  return stubResult(`${file.name}:${file.size}`, { imageId, qualityFail: fail });
}

/** Turn '/api/patients/:id' into a matcher returning the params ({ id }) or null. */
function compile(pattern) {
  const names = [];
  const re = new RegExp(
    `^${pattern.replace(/:([a-zA-Z]+)/g, (_, name) => {
      names.push(name);
      return '([^/]+)';
    })}$`,
  );
  return (path) => {
    const m = re.exec(path);
    if (!m) return null;
    return Object.fromEntries(names.map((n, i) => [n, decodeURIComponent(m[i + 1])]));
  };
}

/** Read the request body the client sent: JSON text or FormData. */
function readJson(init) {
  try {
    return typeof init?.body === 'string' ? JSON.parse(init.body) : {};
  } catch {
    return {};
  }
}

function readForm(init) {
  const body = init?.body;
  return body && typeof body.get === 'function' && typeof body.getAll === 'function' ? body : null;
}

/**
 * options: { db (default: seeded), session (default: signed out, in memory),
 *            analyzeDelayMs (artificial analysis time; browser 2200 so the stepped progress shows, tests 0),
 *            modelCard (default: untrained) }
 */
export function createMockApi({ db = seedMockDb(), session = memorySession(false), analyzeDelayMs = 0, modelCard } = {}) {
  const card = modelCard ?? { trained: false, message: 'not trained yet' };
  const routes = [];
  const overrides = [];
  const route = (method, pattern, handler, list = routes) => list.push({ method, match: compile(pattern), handler });
  const authed = (handler) => (ctx) => (session.isSignedIn() ? handler(ctx) : apiError(401, 'UNAUTHENTICATED', 'Please sign in to continue.'));

  route('GET', '/api/health', () => jsonResponse({ status: 'ok', mode: 'stub', modelVersion: 'STUB', demoMode: true, mock: true, signupEnabled: true, guestEnabled: true, disclaimer: MOCK_DISCLAIMER }));

  // Accounts created with "Create account" in this page (the seed worker is always there).
  const accounts = new Map([[MOCK_USER.email, { user: MOCK_USER, password: MOCK_PASSWORD }]]);
  // "Continue as guest": the shared guest account (same shape as the API's).
  const guest = { id: 'u-guest', email: 'guest@retinacare', name: 'Guest', role: 'WORKER', createdAt: '2026-11-06T00:00:00.000Z' };
  // Who is signed in after a reload (the session remembers the user id); otherwise the demo worker.
  let currentUser = session.userId?.() === guest.id ? guest : MOCK_USER;

  route('POST', '/api/auth/login', ({ init }) => {
    const body = readJson(init);
    const account = accounts.get(String(body.email ?? '').trim().toLowerCase());
    if (!account || body.password !== account.password) {
      return apiError(401, 'INVALID_CREDENTIALS', 'Email or password is not correct.');
    }
    currentUser = account.user;
    session.setSignedIn(true, currentUser.id);
    return jsonResponse({ user: currentUser, disclaimer: MOCK_DISCLAIMER });
  });

  route('POST', '/api/auth/register', ({ init }) => {
    const body = readJson(init);
    const name = String(body.name ?? '').trim();
    const email = String(body.email ?? '').trim().toLowerCase();
    const password = typeof body.password === 'string' ? body.password : '';
    const details = [];
    if (!name) details.push({ path: 'name', message: 'Enter your name' });
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/.test(email)) details.push({ path: 'email', message: 'Enter a valid e-mail address' });
    if (password.length < 8) details.push({ path: 'password', message: 'Use at least 8 characters' });
    if (details.length) {
      return jsonResponse({ error: { code: 'VALIDATION_ERROR', message: 'Some details were not accepted.', details }, disclaimer: MOCK_DISCLAIMER }, 400);
    }
    if (accounts.has(email)) return apiError(409, 'EMAIL_TAKEN', 'An account with this e-mail already exists. Sign in instead.');
    const user = { id: `u-${accounts.size + 1}`, email, name, role: 'WORKER', createdAt: new Date().toISOString() };
    accounts.set(email, { user, password });
    currentUser = user;
    session.setSignedIn(true, user.id);
    return jsonResponse({ user, disclaimer: MOCK_DISCLAIMER }, 201);
  });

  route('POST', '/api/auth/guest', () => {
    currentUser = guest;
    session.setSignedIn(true, guest.id);
    return jsonResponse({ user: guest, disclaimer: MOCK_DISCLAIMER });
  });

  route('POST', '/api/auth/logout', () => {
    session.setSignedIn(false);
    return new Response(null, { status: 204 });
  });

  route('GET', '/api/me', authed(() => jsonResponse({ user: currentUser, disclaimer: MOCK_DISCLAIMER })));

  route('GET', '/api/model-card', authed(() => jsonResponse({ ...card, disclaimer: MOCK_DISCLAIMER })));

  route(
    'GET',
    '/api/patients',
    authed(({ url }) => {
      const q = (url.searchParams.get('query') ?? '').trim().toLowerCase();
      const limit = Math.min(200, Math.max(1, Number(url.searchParams.get('limit') ?? 50) || 50));
      const offset = Math.max(0, Number(url.searchParams.get('offset') ?? 0) || 0);
      const all = db.patients
        .filter((p) => !q || p.babyCode.toLowerCase().includes(q))
        .map((p) => {
          const all = db.screeningsOf(p.id);
          return { ...p, latestScreening: all[0] ? db.serializeScreening(all[0]) : null, ...db.countsOf(p.id) };
        })
        // Same order as the API: most recently screened first, never-screened babies last (newest registration first).
        .sort((a, b) => {
          const t = (p) => (p.latestScreening ? Date.parse(p.latestScreening.date) : -Infinity);
          return t(b) - t(a) || Date.parse(b.createdAt) - Date.parse(a.createdAt);
        });
      return jsonResponse({ patients: all.slice(offset, offset + limit), total: all.length, offset, ...ENVELOPE });
    }),
  );

  route(
    'POST',
    '/api/patients',
    authed(({ init }) => {
      const body = readJson(init);
      const code = typeof body.babyCode === 'string' ? body.babyCode.trim() : '';
      if (!code) return apiError(400, 'VALIDATION', 'Baby code is required.');
      if (db.patients.some((p) => p.babyCode.toLowerCase() === code.toLowerCase())) {
        return apiError(409, 'DUPLICATE', 'A baby with this code already exists. Search for it instead.');
      }
      const patient = db.addPatient({ babyCode: code, gaWeeks: body.gaWeeks ?? null, bwGrams: body.bwGrams ?? null });
      return jsonResponse({ patient: { ...patient, latestScreening: null, screeningCount: 0, imageCount: 0 }, disclaimer: MOCK_DISCLAIMER }, 201);
    }),
  );

  route(
    'GET',
    '/api/patients/:id',
    authed(({ params }) => {
      const p = db.findPatient(params.id);
      if (!p) return apiError(404, 'NOT_FOUND', 'Patient not found.');
      const all = db.screeningsOf(p.id);
      return jsonResponse({
        patient: { ...p, latestScreening: all[0] ? db.serializeScreening(all[0]) : null, ...db.countsOf(p.id) },
        screenings: all.map((s) => db.serializeScreening(s)),
        vsiTrend: db.vsiTrend(p.id),
        ...ENVELOPE,
      });
    }),
  );

  route(
    'GET',
    '/api/screenings',
    authed(({ url }) => {
      const sp = url.searchParams;
      const limit = Math.min(100, Math.max(1, Number(sp.get('limit') ?? 20) || 20));
      const offset = Math.max(0, Number(sp.get('offset') ?? 0) || 0);
      const query = (sp.get('query') ?? '').trim().toLowerCase();
      const decision = sp.get('decision') ?? '';
      const from = sp.get('from') ?? '';
      const to = sp.get('to') ?? '';
      const patientId = sp.get('patientId') ?? '';
      if (decision && !PRIORITY_CODES.includes(decision)) return apiError(400, 'VALIDATION_ERROR', 'Unknown decision.');
      const matches = db.screenings
        .filter((s) => !patientId || s.patientId === patientId)
        .filter((s) => !query || (db.findPatient(s.patientId)?.babyCode ?? '').toLowerCase().includes(query))
        .filter((s) => !decision || db.summaryDecision(s) === decision)
        // Same rule as the API: a yyyy-mm-dd day is a UTC day (inclusive); an ISO instant is exact (`to` exclusive).
        .filter((s) => !from || (from.length === 10 ? s.date.slice(0, 10) >= from : Date.parse(s.date) >= Date.parse(from)))
        .filter((s) => !to || (to.length === 10 ? s.date.slice(0, 10) <= to : Date.parse(s.date) < Date.parse(to)))
        .sort((a, b) => Date.parse(b.date) - Date.parse(a.date) || Date.parse(b.createdAt) - Date.parse(a.createdAt));
      const list = matches.slice(offset, offset + limit).map((s) => db.serializeScreening(s));
      return jsonResponse({ screenings: list, total: matches.length, offset, ...ENVELOPE });
    }),
  );

  route(
    'POST',
    '/api/screenings',
    authed(async ({ init }) => {
      const form = readForm(init);
      if (!form) return apiError(400, 'VALIDATION', 'Send the photos as multipart form data.');
      const patientId = String(form.get('patientId') ?? '');
      if (!db.findPatient(patientId)) return apiError(404, 'NOT_FOUND', 'Patient not found.');
      const files = form.getAll('images').filter(isFile);
      if (files.length < 1 || files.length > 4) return apiError(400, 'VALIDATION', 'Upload between 1 and 4 images.');
      for (const f of files) {
        if (!ALLOWED.includes(f.type)) return apiError(415, 'UNSUPPORTED_MEDIA', 'Only JPEG or PNG photos can be used.');
        if (f.size > MAX_BYTES) return apiError(413, 'TOO_LARGE', 'A photo is too large (10 MB maximum).');
      }
      let eyes = [];
      try {
        const parsed = JSON.parse(String(form.get('eyes') ?? '[]'));
        eyes = Array.isArray(parsed) ? parsed : [];
      } catch {
        return apiError(400, 'VALIDATION', 'eyes must be a JSON array.');
      }
      if (analyzeDelayMs) await sleep(analyzeDelayMs);
      const now = new Date().toISOString();
      const dateField = String(form.get('date') ?? '');
      // Same as the API: a date-only visit is stored at 12:00 UTC.
      const date = /^\d{4}-\d{2}-\d{2}$/.test(dateField) ? `${dateField}T12:00:00.000Z` : now;
      const id = db.nextId('s');
      const images = files.map((file, slot) => {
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
      const camera = form.get('camera');
      const screening = {
        id,
        patientId,
        pmaWeeks: numField(form.get('pmaWeeks')),
        camera: typeof camera === 'string' ? camera : null,
        date,
        createdAt: now,
        images,
      };
      db.screenings.push(screening);
      return jsonResponse({ screening: db.serializeScreening(screening), ...ENVELOPE }, 201);
    }),
  );

  route(
    'POST',
    '/api/screenings/:id/images',
    authed(async ({ params, init }) => {
      const s = db.findScreening(params.id);
      if (!s) return apiError(404, 'NOT_FOUND', 'Screening not found.');
      const form = readForm(init);
      const file = form?.get('image');
      if (!isFile(file)) return apiError(400, 'IMAGE_REQUIRED', 'Attach the photo in the "image" field.');
      if (!ALLOWED.includes(file.type)) return apiError(415, 'UNSUPPORTED_MEDIA', 'Only JPEG or PNG photos can be used.');
      if (file.size > MAX_BYTES) return apiError(413, 'TOO_LARGE', 'A photo is too large (10 MB maximum).');
      if (s.images.length >= MAX_SESSION_IMAGES) {
        return apiError(409, 'SESSION_FULL', `A screening session holds at most ${MAX_SESSION_IMAGES} photos. Start a new screening.`);
      }
      if (analyzeDelayMs) await sleep(analyzeDelayMs);
      const imageId = db.nextId('i');
      const slot = s.images.reduce((m, im) => Math.max(m, im.slot), -1) + 1;
      const image = db.addImage({
        id: imageId,
        screeningId: s.id,
        slot,
        eye: normalizeEye(form.get('eye')),
        originalName: file.name,
        mime: file.type,
        blob: file,
        svg: null,
        replacedAt: null,
        result: analyse(file, imageId),
      });
      s.images = [...s.images, image];
      return jsonResponse({ screening: db.serializeScreening(s), newImageId: imageId, ...ENVELOPE }, 201);
    }),
  );

  route(
    'GET',
    '/api/stats',
    authed(() => {
      const byDecision = Object.fromEntries(PRIORITY_CODES.map((c) => [c, 0]));
      for (const s of db.screenings) {
        const code = db.summaryDecision(s);
        if (code) byDecision[code] += 1;
      }
      const since = Date.now() - 7 * 24 * 3600 * 1000;
      const dates = db.screenings.map((s) => s.date).sort();
      return jsonResponse({
        patients: db.patients.length,
        screenings: db.screenings.length,
        images: db.screenings.reduce((n, s) => n + s.images.length, 0),
        screeningsLast7Days: db.screenings.filter((s) => Date.parse(s.date) >= since).length,
        byDecision,
        lastScreeningAt: dates.at(-1) ?? null,
        disclaimer: MOCK_DISCLAIMER,
      });
    }),
  );

  route(
    'POST',
    '/api/screenings/:id/images/:imageId/retake',
    authed(async ({ params, init }) => {
      const s = db.findScreening(params.id);
      if (!s) return apiError(404, 'NOT_FOUND', 'Screening not found.');
      const idx = s.images.findIndex((im) => im.id === params.imageId);
      const old = s.images[idx];
      if (!old) return apiError(404, 'NOT_FOUND', 'Image not found.');
      const file = readForm(init)?.get('image');
      if (!isFile(file)) return apiError(400, 'VALIDATION', 'An image file is required.');
      if (!ALLOWED.includes(file.type)) return apiError(415, 'UNSUPPORTED_MEDIA', 'Only JPEG or PNG photos can be used.');
      if (analyzeDelayMs) await sleep(analyzeDelayMs);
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
      return jsonResponse({ screening: db.serializeScreening(s), replacedImageId: old.id, newImageId: newId, ...ENVELOPE });
    }),
  );

  route(
    'GET',
    '/api/screenings/:id/report.pdf',
    authed(({ params }) => {
      const s = db.findScreening(params.id);
      if (!s) return apiError(404, 'NOT_FOUND', 'Screening not found.');
      const p = db.findPatient(s.patientId);
      const pdf = minimalPdf([
        'ROP screening support report (DEMO - models not trained)',
        MOCK_DISCLAIMER,
        `Baby: ${p?.babyCode ?? '-'}   Visit: ${s.date.slice(0, 10)}   PMA: ${s.pmaWeeks ?? '-'} weeks`,
        `Overall suggestion: ${db.summaryDecision(s) ?? '-'}`,
        'Model version: STUB (mock API)',
      ]);
      return fileResponse(pdf, 'application/pdf', {
        'Content-Disposition': `attachment; filename="report-${s.id}.pdf"`,
        'X-Model-Version': 'STUB',
        'X-Demo-Mode': 'true',
      });
    }),
  );

  route(
    'GET',
    '/api/screenings/:id',
    authed(({ params }) => {
      const s = db.findScreening(params.id);
      if (!s) return apiError(404, 'NOT_FOUND', 'Screening not found.');
      return jsonResponse({ screening: db.serializeScreening(s), ...ENVELOPE });
    }),
  );

  route(
    'GET',
    '/api/images/:id/overlays/:kind',
    authed(({ params }) => {
      if (!db.images.has(params.id)) return apiError(404, 'NOT_FOUND', 'Image not found.');
      return fileResponse(overlaySvg(params.kind), 'image/svg+xml');
    }),
  );

  route(
    'GET',
    '/api/images/:id',
    authed(({ params }) => {
      const im = db.images.get(params.id);
      if (!im) return apiError(404, 'NOT_FOUND', 'Image not found.');
      return im.blob ? fileResponse(im.blob, im.mime) : fileResponse(im.svg ?? '', 'image/svg+xml');
    }),
  );

  return {
    db,
    session,
    /** Same signature as window.fetch; answers /api/* from memory. */
    async fetch(input, init = {}) {
      const url = new URL(typeof input === 'string' ? input : input.url, 'http://localhost');
      const method = (init.method ?? 'GET').toUpperCase();
      for (const r of [...overrides, ...routes]) {
        if (r.method !== method) continue;
        const params = r.match(url.pathname);
        if (params) return r.handler({ url, init, params, method });
      }
      return apiError(404, 'NOT_FOUND', `No mock route for ${method} ${url.pathname}`);
    },
    /** Tests: answer one route differently (checked before the built-in routes). */
    use(method, pattern, handler) {
      route(method, pattern, handler, overrides);
    },
  };
}
