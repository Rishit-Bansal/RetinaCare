/**
 * Browser mock API (MSW service worker). Loaded only when VITE_MOCK_API === "true" (`vite --mode mock`,
 * `npm run build:mock`), via a dynamic import in main.tsx, so it never ships in normal builds.
 *
 * `?mock-session=1` on any URL starts the mock session signed in (as the demo worker). Lighthouse uses it to audit the
 * signed-in screens: it opens every page in a fresh tab with cleared storage, so it cannot sign in through the form
 * first. Mock builds only; there is no real backend or account behind it.
 */
import { setupWorker } from 'msw/browser';
import { createHandlers, storageSession } from './handlers';

export const MOCK_SESSION_PARAM = 'mock-session';

export async function startMockWorker(): Promise<void> {
  const session = storageSession();
  if (new URLSearchParams(window.location.search).get(MOCK_SESSION_PARAM) === '1') session.setSignedIn(true);
  const worker = setupWorker(...createHandlers({ session, analyzeDelayMs: 2200 }));
  await worker.start({
    onUnhandledRequest: 'bypass',
    quiet: true,
    serviceWorker: { url: '/mockServiceWorker.js' },
  });
}
