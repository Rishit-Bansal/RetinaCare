/** Render helpers: the real providers and routes in a MemoryRouter. */
import type { ReactElement } from 'react';
import { render } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { AppProviders, AppRoutes } from '../App';
import { ROUTER_FUTURE } from '../app/routerFuture';
import { createQueryClient } from '../app/queryClient';

export function renderApp(path = '/') {
  const client = createQueryClient();
  client.setDefaultOptions({ queries: { retry: false, refetchOnWindowFocus: false }, mutations: { retry: false } });
  return {
    client,
    ...render(
      <AppProviders client={client}>
        <MemoryRouter initialEntries={[path]} future={ROUTER_FUTURE}>
          <AppRoutes />
        </MemoryRouter>
      </AppProviders>,
    ),
  };
}

export function renderWithProviders(ui: ReactElement) {
  const client = createQueryClient();
  return render(
    <AppProviders client={client}>
      <MemoryRouter future={ROUTER_FUTURE}>{ui}</MemoryRouter>
    </AppProviders>,
  );
}
