/**
 * Vitest setup: jest-dom matchers, the in-memory mock API, and the browser APIs jsdom lacks
 * (matchMedia, ResizeObserver, URL.createObjectURL, scrollIntoView).
 */
import '@testing-library/jest-dom/vitest';
import { afterEach, beforeAll, vi } from 'vitest';
import { cleanup, configure } from '@testing-library/react';
import { installMockApi, resetMockApi } from './mockApi';
import { resetDemoSignal } from '../lib/demoStore';

// Screens are lazy route chunks: under CPU load (e.g. a training job) the first transform of a chunk can take longer
// than Testing Library's 1 s default for findBy*/waitFor. Still well under the test timeout.
configure({ asyncUtilTimeout: 5000 });

if (typeof window !== 'undefined') {
  if (!window.matchMedia) {
    Object.defineProperty(window, 'matchMedia', {
      writable: true,
      value: (query) => ({
        matches: false,
        media: query,
        onchange: null,
        addListener: () => undefined,
        removeListener: () => undefined,
        addEventListener: () => undefined,
        removeEventListener: () => undefined,
        dispatchEvent: () => false,
      }),
    });
  }
  if (!('ResizeObserver' in window)) {
    class ResizeObserverStub {
      observe() {}
      unobserve() {}
      disconnect() {}
    }
    Object.defineProperty(window, 'ResizeObserver', { writable: true, value: ResizeObserverStub });
    Object.defineProperty(globalThis, 'ResizeObserver', { writable: true, value: ResizeObserverStub });
  }
  if (!URL.createObjectURL) {
    Object.defineProperty(URL, 'createObjectURL', { writable: true, value: vi.fn(() => 'blob:mock') });
    Object.defineProperty(URL, 'revokeObjectURL', { writable: true, value: vi.fn() });
  }
  if (!Element.prototype.scrollIntoView) Element.prototype.scrollIntoView = () => undefined;
}

beforeAll(() => installMockApi());

afterEach(() => {
  cleanup();
  resetMockApi();
  resetDemoSignal();
  try {
    window.localStorage.clear();
  } catch {
    /* ignore */
  }
});
