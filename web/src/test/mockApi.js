/**
 * The in-memory mock API for Vitest: the same mock as the browser mock build, plugged into the API client with
 * setFetch(). Each test starts with a freshly seeded database and a signed-out session (see setup.js).
 */
import { setFetch } from '../api/client';
import { seedMockDb } from '../mocks/db';
import { createMockApi, jsonResponse, memorySession } from '../mocks/mockApi';

export const session = memorySession(false);
let api = createMockApi({ db: seedMockDb(), session });

/** Install the mock as the client's fetch (requests are resolved against the current `api`). */
export function installMockApi() {
  setFetch((url, init) => api.fetch(url, init));
}

/** Fresh seeded database and signed-out session; options as createMockApi (db, modelCard, analyzeDelayMs). */
export function resetMockApi(opts = {}) {
  session.setSignedIn(false);
  api = createMockApi({ db: seedMockDb(), session, ...opts });
}

/** Answer one route differently for the current test, e.g. useRoute('GET', '/api/me', () => new Response('x', { status: 503 })). */
export function useRoute(method, pattern, handler) {
  api.use(method, pattern, handler);
}

export { jsonResponse };
