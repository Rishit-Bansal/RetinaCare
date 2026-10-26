import '@fontsource-variable/inter/wght.css';
import './styles/index.css';
import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { App } from './App';
import { setApiReady } from './api/client';

/**
 * In `--mode mock` builds (VITE_MOCK_API=true) the MSW worker answers /api in the browser. It is imported
 * dynamically so the mock layer is a separate chunk and is dropped entirely from normal builds.
 * API requests wait for the worker; the UI renders immediately.
 */
async function startMocks(): Promise<void> {
  if (import.meta.env.VITE_MOCK_API !== 'true') return;
  const { startMockWorker } = await import('./mocks/browser');
  await startMockWorker();
}

setApiReady(startMocks());

const container = document.getElementById('root');
if (!container) throw new Error('Root element #root is missing');

createRoot(container).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
