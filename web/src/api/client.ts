/**
 * Typed client for the Node API (docs/INTERFACES.md §7). Base path `/api`, cookie auth (`rop_token`, httpOnly),
 * JSON errors `{ "error": { "code", "message" } }`. All responses pass through ./normalize so screens only see
 * the normalised types from ./types.
 */
import {
  normalizeHealth,
  normalizeModelCard,
  normalizePatient,
  normalizePatientDetail,
  normalizePatientList,
  normalizeScreening,
  normalizeScreeningList,
  normalizeUser,
  isRecord,
  unwrap,
} from './normalize';
import type {
  CreatePatientInput,
  CreateScreeningInput,
  Health,
  LoginInput,
  ModelCard,
  Patient,
  PatientDetail,
  RawErrorBody,
  Screening,
  User,
} from './types';
import { reportDemoSignal } from '../lib/demoStore';

export const API_BASE: string = (import.meta.env.VITE_API_BASE as string | undefined) ?? '/api';
export const MOCK_API: boolean = import.meta.env.VITE_MOCK_API === 'true';

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;

  constructor(status: number, code: string, message: string) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.code = code;
  }
}

export function isApiError(e: unknown): e is ApiError {
  return e instanceof ApiError;
}

/* Requests wait for this promise (the MSW worker in mock builds); resolved immediately otherwise. */
let ready: Promise<unknown> = Promise.resolve();
export function setApiReady(p: Promise<unknown>): void {
  ready = p.catch(() => undefined);
}

export function apiUrl(path: string): string {
  const p = path.startsWith('/') ? path : `/${path}`;
  const origin = typeof window !== 'undefined' ? window.location.origin : 'http://localhost';
  return new URL(`${API_BASE}${p}`, origin).toString();
}

const FRIENDLY: Record<number, string> = {
  400: 'Some details were not accepted. Please check and try again.',
  401: 'Please sign in to continue.',
  403: 'Your account cannot do this.',
  404: 'We could not find that record.',
  413: 'A photo is too large (10 MB maximum).',
  415: 'Only JPEG or PNG photos can be used.',
  429: 'Too many attempts. Please wait a moment and try again.',
};

async function toApiError(res: Response): Promise<ApiError> {
  let body: RawErrorBody | null = null;
  try {
    body = (await res.json()) as RawErrorBody;
  } catch {
    body = null;
  }
  const code = body?.error?.code ?? `HTTP_${res.status}`;
  const message =
    body?.error?.message ??
    body?.message ??
    FRIENDLY[res.status] ??
    (res.status >= 500 ? 'The service is not responding. Please try again shortly.' : 'Something went wrong.');
  return new ApiError(res.status, code, message);
}

interface RequestOptions {
  method?: 'GET' | 'POST' | 'PUT' | 'PATCH' | 'DELETE';
  json?: unknown;
  form?: FormData;
  signal?: AbortSignal;
}

export async function requestRaw(path: string, opts: RequestOptions = {}): Promise<Response> {
  await ready;
  const headers: Record<string, string> = { Accept: 'application/json' };
  let body: BodyInit | undefined;
  if (opts.json !== undefined) {
    headers['Content-Type'] = 'application/json';
    body = JSON.stringify(opts.json);
  } else if (opts.form) {
    body = opts.form;
  }
  let res: Response;
  try {
    res = await fetch(apiUrl(path), {
      method: opts.method ?? (body ? 'POST' : 'GET'),
      credentials: 'same-origin',
      headers,
      body,
      signal: opts.signal,
    });
  } catch (e) {
    if (e instanceof DOMException && e.name === 'AbortError') throw e;
    throw new ApiError(0, 'NETWORK', 'We could not reach the server. Check the connection and try again.');
  }
  if (!res.ok) throw await toApiError(res);
  return res;
}

export async function request<T = unknown>(path: string, opts: RequestOptions = {}): Promise<T> {
  const res = await requestRaw(path, opts);
  if (res.status === 204) return undefined as T;
  const text = await res.text();
  if (!text) return undefined as T;
  let json: unknown;
  try {
    json = JSON.parse(text);
  } catch {
    throw new ApiError(res.status, 'BAD_JSON', 'The server sent an unexpected reply.');
  }
  reportDemoSignal(json);
  return json as T;
}

/* ------------------------------------------------------------------ endpoints */

export async function login(input: LoginInput): Promise<User> {
  const raw = await request('/auth/login', { method: 'POST', json: input });
  const user = normalizeUser(raw);
  if (!user) throw new ApiError(500, 'BAD_USER', 'The server sent an unexpected reply.');
  return user;
}

export async function logout(): Promise<void> {
  await request('/auth/logout', { method: 'POST' });
}

/** Current user, or null when not signed in (401). */
export async function getMe(signal?: AbortSignal): Promise<User | null> {
  try {
    return normalizeUser(await request('/me', { signal }));
  } catch (e) {
    if (isApiError(e) && e.status === 401) return null;
    throw e;
  }
}

export async function getHealth(signal?: AbortSignal): Promise<Health> {
  return normalizeHealth(await request('/health', { signal }), MOCK_API);
}

export async function listPatients(query: string, signal?: AbortSignal): Promise<Patient[]> {
  const q = query.trim();
  return normalizePatientList(await request(`/patients${q ? `?query=${encodeURIComponent(q)}` : ''}`, { signal }));
}

export async function createPatient(input: CreatePatientInput): Promise<Patient> {
  const raw = await request('/patients', { method: 'POST', json: input });
  return normalizePatient(unwrap(raw, 'patient'));
}

export async function getPatient(id: string, signal?: AbortSignal): Promise<PatientDetail> {
  return normalizePatientDetail(await request(`/patients/${encodeURIComponent(id)}`, { signal }));
}

export async function listScreenings(limit = 10, signal?: AbortSignal): Promise<Screening[]> {
  return normalizeScreeningList(await request(`/screenings?limit=${limit}`, { signal }));
}

export async function getScreening(id: string, signal?: AbortSignal): Promise<Screening> {
  return normalizeScreening(await request(`/screenings/${encodeURIComponent(id)}`, { signal }));
}

/** Multipart: patientId, pmaWeeks?, camera?, date?, eyes (JSON array aligned with files), images (1-4). */
export function buildScreeningForm(input: CreateScreeningInput): FormData {
  const form = new FormData();
  form.append('patientId', input.patientId);
  if (input.pmaWeeks !== undefined) form.append('pmaWeeks', String(input.pmaWeeks));
  if (input.camera) form.append('camera', input.camera);
  if (input.date) form.append('date', input.date);
  form.append('eyes', JSON.stringify(input.photos.map((p) => p.eye)));
  for (const p of input.photos) form.append('images', p.file, p.file.name);
  return form;
}

export async function createScreening(input: CreateScreeningInput): Promise<Screening> {
  if (input.photos.length < 1 || input.photos.length > 4) {
    throw new ApiError(400, 'PHOTO_COUNT', 'Add between 1 and 4 photos.');
  }
  return normalizeScreening(await request('/screenings', { method: 'POST', form: buildScreeningForm(input) }));
}

/** One-tap retake: replaces the image and re-analyses it. Returns the updated screening when the API sends it. */
export async function retakeImage(screeningId: string, imageId: string, file: File): Promise<Screening | null> {
  const form = new FormData();
  form.append('image', file, file.name);
  const raw = await request(
    `/screenings/${encodeURIComponent(screeningId)}/images/${encodeURIComponent(imageId)}/retake`,
    { method: 'POST', form },
  );
  const s = unwrap(raw, 'screening');
  return isRecord(s) && Array.isArray(s.images) ? normalizeScreening(raw) : null;
}

export function reportPdfPath(screeningId: string): string {
  return `${API_BASE}/screenings/${encodeURIComponent(screeningId)}/report.pdf`;
}

/** Downloads the PDF report as a Blob (sent with the auth cookie). */
export async function fetchReportPdf(screeningId: string): Promise<Blob> {
  const res = await requestRaw(`/screenings/${encodeURIComponent(screeningId)}/report.pdf`);
  return res.blob();
}

export async function getModelCard(signal?: AbortSignal): Promise<ModelCard> {
  return normalizeModelCard(await request('/model-card', { signal }));
}
