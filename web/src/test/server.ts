/** MSW node server for Vitest, using the same handlers as the browser mock. */
import { setupServer } from 'msw/node';
import { createHandlers, memorySession, type MockOptions } from '../mocks/handlers';
import { seedMockDb } from '../mocks/db';

export const session = memorySession(false);
let handlers = createHandlers({ db: seedMockDb(), session });

export const server = setupServer(...handlers);

/** Fresh seeded database and signed-out session for each test. */
export function resetMockApi(opts: Omit<MockOptions, 'session'> = {}): void {
  session.setSignedIn(false);
  handlers = createHandlers({ db: seedMockDb(), session, ...opts });
  server.resetHandlers(...handlers);
}
