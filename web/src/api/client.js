/**
 * Small fetch client for the Node API (docs/INTERFACES.md §7). Base path `/api`, cookie auth (`rop_token`, httpOnly,
 * sent automatically with `credentials: 'same-origin'`), JSON errors `{ "error": { "code", "message" } }`.
 * Every response passes through ./normalize so screens only see the normalised objects described in ./constants.
 *
 * In mock mode (`vite --mode mock`) and in unit tests, `setFetch()` swaps the network for the in-memory mock API
 * (src/mocks/mockApi.js); nothing else changes.
 */
import {
  isRecord,
  normalizeHealth,
  normalizeModelCard,
  normalizePatient,
  normalizePatientDetail,
  normalizePatientList,
  normalizePatientPage,
  normalizeScreening,
  normalizeScreeningList,
  normalizeScreeningPage,
  normalizeStats,
  normalizeUser,
  unwrap,
} from './normalize';
import { reportDemoSignal } from '../lib/demoStore';

export const API_BASE = import.meta.env.VITE_API_BASE ?? '/api';
export const MOCK_API = import.meta.env.VITE_MOCK_API === 'true';

export class ApiError extends Error {
  /** `details`: per-field problems from a 400 VALIDATION_ERROR reply (`[{ path, message }]`), else []. */
  constructor(status, code, message, details = []) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

export function isApiError(e) {
  return e instanceof ApiError;
}

/* The function used for every request: the browser's fetch, or the mock API's fetch in mock mode and tests. */
const networkFetch = (url, init) => window.fetch(url, init);
let fetchImpl = networkFetch;
export function setFetch(fn) {
  fetchImpl = fn ?? networkFetch;
}

/* Requests wait for this promise (the mock API set-up in mock builds); resolved immediately otherwise. */
let ready = Promise.resolve();
export function setApiReady(p) {
  ready = p.catch(() => undefined);
}

export function apiUrl(path) {
  const p = path.startsWith('/') ? path : `/${path}`;
  const origin = typeof window !== 'undefined' ? window.location.origin : 'http://localhost';
  return new URL(`${API_BASE}${p}`, origin).toString();
}

const FRIENDLY = {
  400: 'Some details were not accepted. Please check and try again.',
  401: 'Please sign in to continue.',
  403: 'Your account cannot do this.',
  404: 'We could not find that record.',
  413: 'A photo is too large (10 MB maximum).',
  415: 'Only JPEG or PNG photos can be used.',
  429: 'Too many attempts. Please wait a moment and try again.',
};

async function toApiError(res) {
  let body = null;
  try {
    body = await res.json();
  } catch {
    body = null;
  }
  const code = body?.error?.code ?? `HTTP_${res.status}`;
  const message =
    body?.error?.message ??
    body?.message ??
    FRIENDLY[res.status] ??
    (res.status >= 500 ? 'The service is not responding. Please try again shortly.' : 'Something went wrong.');
  const details = Array.isArray(body?.error?.details) ? body.error.details.filter((d) => d && typeof d.path === 'string') : [];
  return new ApiError(res.status, code, message, details);
}

/** Sends a request and returns the raw Response; throws ApiError for network failures and non-2xx replies. */
export async function requestRaw(path, { method, json, form } = {}) {
  await ready;
  const headers = { Accept: 'application/json' };
  let body;
  if (json !== undefined) {
    headers['Content-Type'] = 'application/json';
    body = JSON.stringify(json);
  } else if (form) {
    body = form;
  }
  let res;
  try {
    res = await fetchImpl(apiUrl(path), {
      method: method ?? (body ? 'POST' : 'GET'),
      credentials: 'same-origin',
      headers,
      body,
    });
  } catch {
    throw new ApiError(0, 'NETWORK', 'We could not reach the server. Check the connection and try again.');
  }
  if (!res.ok) throw await toApiError(res);
  return res;
}

/** Sends a request and returns the parsed JSON body (undefined for empty replies). */
export async function request(path, opts = {}) {
  const res = await requestRaw(path, opts);
  if (res.status === 204) return undefined;
  const text = await res.text();
  if (!text) return undefined;
  let json;
  try {
    json = JSON.parse(text);
  } catch {
    throw new ApiError(res.status, 'BAD_JSON', 'The server sent an unexpected reply.');
  }
  reportDemoSignal(json);
  return json;
}

/* ------------------------------------------------------------------ endpoints */

export async function login({ email, password }) {
  const user = normalizeUser(await request('/auth/login', { method: 'POST', json: { email, password } }));
  if (!user) throw new ApiError(500, 'BAD_USER', 'The server sent an unexpected reply.');
  return user;
}

/** Create an account (health-worker role) and sign in with it. */
export async function register({ name, email, password }) {
  const user = normalizeUser(await request('/auth/register', { method: 'POST', json: { name, email, password } }));
  if (!user) throw new ApiError(500, 'BAD_USER', 'The server sent an unexpected reply.');
  return user;
}

/** "Continue as guest": sign in with the API's shared guest account (health-worker role). */
export async function loginAsGuest() {
  // A JSON body is required (the API refuses other content types, so cross-site forms cannot use the endpoint).
  const user = normalizeUser(await request('/auth/guest', { method: 'POST', json: {} }));
  if (!user) throw new ApiError(500, 'BAD_USER', 'The server sent an unexpected reply.');
  return user;
}

export async function logout() {
  await request('/auth/logout', { method: 'POST' });
}

/** Current user, or null when not signed in (401). */
export async function getMe() {
  try {
    return normalizeUser(await request('/me'));
  } catch (e) {
    if (isApiError(e) && e.status === 401) return null;
    throw e;
  }
}

export async function getHealth() {
  return normalizeHealth(await request('/health'), MOCK_API);
}

export async function listPatients(query) {
  const q = query.trim();
  return normalizePatientList(await request(`/patients${q ? `?query=${encodeURIComponent(q)}` : ''}`));
}

/** Registry page: `{ query, limit, offset }` → `{ patients, total }`, most recently screened first (sorted by the API). */
export async function searchPatients({ query = '', limit = 25, offset = 0 } = {}) {
  const params = new URLSearchParams({ limit: String(limit), offset: String(offset) });
  if (query.trim()) params.set('query', query.trim());
  return normalizePatientPage(await request(`/patients?${params}`));
}

/**
 * A history day filter as the viewer sees it: the local midnight that starts `day` (yyyy-mm-dd), or with `after` the
 * local midnight that ends it, as an ISO instant. The API compares instants exactly (`to` exclusive), so the filter
 * matches the dates the app shows in local time.
 */
export function localDayBoundary(day, after = false) {
  const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(day ?? '');
  if (!m) return day;
  const d = new Date(Number(m[1]), Number(m[2]) - 1, Number(m[3]) + (after ? 1 : 0));
  return d.toISOString();
}

export async function createPatient({ babyCode, gaWeeks, bwGrams }) {
  const raw = await request('/patients', { method: 'POST', json: { babyCode, gaWeeks, bwGrams } });
  return normalizePatient(unwrap(raw, 'patient'));
}

export async function getPatient(id) {
  return normalizePatientDetail(await request(`/patients/${encodeURIComponent(id)}`));
}

export async function listScreenings(limit = 10) {
  return normalizeScreeningList(await request(`/screenings?limit=${limit}`));
}

/**
 * Screening history with filters: `{ limit, offset, query (part of a baby code), decision (summary decision code),
 * from, to (yyyy-mm-dd, inclusive), patientId }`. Returns `{ screenings, total }`.
 */
export async function searchScreenings(filters = {}) {
  const params = new URLSearchParams();
  const local = { ...filters, from: localDayBoundary(filters.from), to: localDayBoundary(filters.to, true) };
  for (const [k, v] of Object.entries(local)) {
    if (v !== undefined && v !== null && String(v).trim() !== '') params.set(k, String(v).trim());
  }
  const qs = params.toString();
  return normalizeScreeningPage(await request(`/screenings${qs ? `?${qs}` : ''}`));
}

/** Dashboard counts (GET /stats), computed by the API from the database. */
export async function getStats() {
  return normalizeStats(await request('/stats'));
}

export async function getScreening(id) {
  return normalizeScreening(await request(`/screenings/${encodeURIComponent(id)}`));
}

/**
 * Multipart body for POST /screenings: patientId, pmaWeeks?, camera?, date? (yyyy-mm-dd), eyes (JSON array aligned
 * with the files) and images (1-4 files). `photos` is a list of `{ file, eye: 'OD' | 'OS' }`.
 */
export function buildScreeningForm({ patientId, pmaWeeks, camera, date, photos }) {
  const form = new FormData();
  form.append('patientId', patientId);
  if (pmaWeeks !== undefined) form.append('pmaWeeks', String(pmaWeeks));
  if (camera) form.append('camera', camera);
  if (date) form.append('date', date);
  form.append('eyes', JSON.stringify(photos.map((p) => p.eye)));
  for (const p of photos) form.append('images', p.file, p.file.name);
  return form;
}

export async function createScreening(input) {
  if (input.photos.length < 1 || input.photos.length > 4) {
    throw new ApiError(400, 'PHOTO_COUNT', 'Add between 1 and 4 photos.');
  }
  return normalizeScreening(await request('/screenings', { method: 'POST', form: buildScreeningForm(input) }));
}

/** One-tap retake: replaces the image and re-analyses it. Returns the updated screening when the API sends it. */
export async function retakeImage(screeningId, imageId, file) {
  const form = new FormData();
  form.append('image', file, file.name);
  const raw = await request(
    `/screenings/${encodeURIComponent(screeningId)}/images/${encodeURIComponent(imageId)}/retake`,
    { method: 'POST', form },
  );
  const s = unwrap(raw, 'screening');
  return isRecord(s) && Array.isArray(s.images) ? normalizeScreening(raw) : null;
}

/** Most photos one screening session can hold (API constant MAX_IMAGES_PER_SESSION). */
export const MAX_SESSION_PHOTOS = 12;

/**
 * Add one photo to an existing screening session (POST /screenings/:id/images, multipart `image` + `eye`).
 * The API analyses it and returns the updated screening and the new photo's id: `{ screening, newImageId }`.
 */
export async function addScreeningImage(screeningId, file, eye) {
  const form = new FormData();
  form.append('image', file, file.name);
  if (eye) form.append('eye', eye);
  const raw = await request(`/screenings/${encodeURIComponent(screeningId)}/images`, { method: 'POST', form });
  const newImageId = isRecord(raw) && typeof raw.newImageId === 'string' ? raw.newImageId : null;
  return { screening: normalizeScreening(raw), newImageId };
}

export function reportPdfPath(screeningId) {
  return `${API_BASE}/screenings/${encodeURIComponent(screeningId)}/report.pdf`;
}

/** Downloads the PDF report as a Blob (sent with the auth cookie). */
export async function fetchReportPdf(screeningId) {
  const res = await requestRaw(`/screenings/${encodeURIComponent(screeningId)}/report.pdf`);
  return res.blob();
}

export async function getModelCard() {
  return normalizeModelCard(await request('/model-card'));
}
