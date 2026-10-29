import './styles/index.css';
import './styles/shell.css';
import './styles/components.css';
import './styles/result.css';
import './styles/forms.css';
import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { App } from './App';
import { setApiReady } from './api/client';

/**
 * In `--mode mock` builds (VITE_MOCK_API=true) an in-memory mock API answers /api inside the page. It is imported
 * dynamically so the mock code is a separate chunk and is dropped entirely from normal builds.
 * API requests wait for it; the UI renders immediately.
 */
async function startMocks() {
  if (import.meta.env.VITE_MOCK_API !== 'true') return;
  const { startMockApi } = await import('./mocks/browser');
  startMockApi();
}

setApiReady(startMocks());

const container = document.getElementById('root');
if (!container) throw new Error('Root element #root is missing');

createRoot(container).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
