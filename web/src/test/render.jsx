/** Render helpers: the real providers and routes in a MemoryRouter, with a fresh data cache per render. */
import { render } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { AppProviders, AppRoutes, createAppStore, ROUTER_FUTURE } from '../App';

/** No automatic retries in tests: a failing request shows its error state at once. */
const testStore = () => createAppStore({ retries: 0 });

export function renderApp(path = '/') {
  const store = testStore();
  return {
    store,
    ...render(
      <AppProviders store={store}>
        <MemoryRouter initialEntries={[path]} future={ROUTER_FUTURE}>
          <AppRoutes />
        </MemoryRouter>
      </AppProviders>,
    ),
  };
}

export function renderWithProviders(ui) {
  return render(
    <AppProviders store={testStore()}>
      <MemoryRouter future={ROUTER_FUTURE}>{ui}</MemoryRouter>
    </AppProviders>,
  );
}
