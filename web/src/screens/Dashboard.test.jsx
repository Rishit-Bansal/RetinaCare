import { describe, expect, it } from 'vitest';
import { render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { jsonResponse, session, useRoute } from '../test/mockApi';
import { getStats, searchScreenings } from '../api/client';
import { signOutOnUnauthorized } from '../api/hooks';
import { createQueryStore, QueryStoreProvider } from '../api/store';
import { SettingsProvider } from '../app/settings-context';
import { ToastProvider } from '../components/Toast';
import Dashboard from './Dashboard';
import History from './History';

/*
 * The app's real providers around the dashboard and history routes, with a fresh cache and no retries. (renderApp
 * from test/render.jsx imports App.jsx, which lazy-imports every screen; these screens are rendered directly so the
 * tests do not depend on the other screens' modules.)
 */
function renderApp(path) {
  const store = createQueryStore({ retries: 0, onError: signOutOnUnauthorized });
  return render(
    <QueryStoreProvider store={store}>
      <SettingsProvider>
        <ToastProvider>
          <MemoryRouter initialEntries={[path]} future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
            <Routes>
              <Route index element={<Dashboard />} />
              <Route path="/history" element={<History />} />
            </Routes>
          </MemoryRouter>
        </ToastProvider>
      </SettingsProvider>
    </QueryStoreProvider>,
  );
}

const stat = (testId) => screen.getByTestId(testId).querySelector('.stat-value').textContent;

describe('dashboard', () => {
  it('shows the metrics from GET /stats (seed: 3 babies, 4 sessions, 7 photos)', async () => {
    session.setSignedIn(true);
    const expected = await getStats();
    renderApp('/');
    expect(await screen.findByRole('heading', { level: 1, name: 'Dashboard' })).toBeInTheDocument();
    expect(screen.getAllByRole('heading', { level: 1 })).toHaveLength(1);
    await screen.findByTestId('stat-patients');

    expect(stat('stat-patients')).toBe(String(expected.patients));
    expect(stat('stat-screenings')).toBe(String(expected.screenings));
    expect(stat('stat-images')).toBe(String(expected.images));
    const referred = expected.byDecision.REFER_URGENT + expected.byDecision.REFER_REVIEW + expected.byDecision.NOT_SURE;
    expect(stat('stat-referred')).toBe(String(referred));
    expect(screen.getByTestId('stat-screenings')).toHaveTextContent(`${expected.screeningsLast7Days} in the last 7 days`);
    // The seed the task describes.
    expect([expected.patients, expected.screenings, expected.images]).toEqual([3, 4, 7]);

    // Results by decision lists every code with its real session count.
    const list = await screen.findByTestId('results-by-decision');
    for (const [code, n] of Object.entries(expected.byDecision)) {
      expect(within(list.querySelector(`[data-decision="${code}"]`)).getByText(String(n))).toBeInTheDocument();
    }
    expect(screen.getByTestId('disclaimer')).toHaveTextContent('Screening support only. Not a diagnosis.');
  });

  it('lists recent sessions with links to the baby record and the results', async () => {
    session.setSignedIn(true);
    const { screenings } = await searchScreenings({ limit: 8 });
    renderApp('/');
    const table = await screen.findByTestId('recent-sessions');
    const rows = within(table).getAllByRole('row').slice(1);
    expect(rows).toHaveLength(screenings.length);
    screenings.forEach((s, i) => {
      expect(within(rows[i]).getByRole('link', { name: s.patient.babyCode })).toHaveAttribute('href', `/patients/${s.patientId}`);
      expect(within(rows[i]).getByRole('link', { name: /^View results/ })).toHaveAttribute('href', `/screenings/${s.id}`);
      expect(rows[i].querySelector(`[data-decision="${s.summaryDecision}"]`)).not.toBeNull();
    });
    expect(screen.getByRole('link', { name: 'View all screening history' })).toHaveAttribute('href', '/history');
  });

  it('offers the quick actions and the recently screened babies', async () => {
    session.setSignedIn(true);
    const user = userEvent.setup();
    renderApp('/');
    await screen.findByRole('heading', { level: 1, name: 'Dashboard' });
    expect(screen.getByRole('link', { name: 'Start new screening' })).toHaveAttribute('href', '/screenings/new');
    expect(screen.getByRole('link', { name: 'Open baby registry' })).toHaveAttribute('href', '/patients');
    expect(screen.getByRole('link', { name: 'View screening history' })).toHaveAttribute('href', '/history');

    const babies = await screen.findByTestId('recent-babies');
    // Seed: BABY-001 and BABY-002 have screenings, BABY-003 has none.
    expect(within(babies).getByRole('link', { name: 'BABY-001' })).toHaveAttribute('href', '/patients/p-1');
    expect(within(babies).getByRole('link', { name: 'BABY-002' })).toBeInTheDocument();
    expect(within(babies).queryByRole('link', { name: 'BABY-003' })).not.toBeInTheDocument();

    await user.click(screen.getByRole('link', { name: 'View screening history' }));
    expect(await screen.findByRole('heading', { level: 1, name: 'Screening history' })).toBeInTheDocument();
  });

  it('shows one first-run step when no baby is registered', async () => {
    session.setSignedIn(true);
    useRoute('GET', '/api/stats', () =>
      jsonResponse({ patients: 0, screenings: 0, images: 0, screeningsLast7Days: 0, byDecision: {}, lastScreeningAt: null }),
    );
    renderApp('/');
    expect(await screen.findByText('No babies registered yet')).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'Register a baby and start a screening' })).toHaveAttribute('href', '/screenings/new');
    expect(screen.queryByTestId('recent-sessions')).not.toBeInTheDocument();
    expect(screen.queryByRole('heading', { name: 'Quick actions' })).not.toBeInTheDocument();
  });

  it('shows an error with retry when the stats cannot be loaded', async () => {
    session.setSignedIn(true);
    let fail = true;
    const user = userEvent.setup();
    useRoute('GET', '/api/stats', () =>
      fail
        ? jsonResponse({ error: { code: 'INTERNAL', message: 'Stats unavailable.' } }, 500)
        : jsonResponse({ patients: 3, screenings: 4, images: 7, screeningsLast7Days: 1, byDecision: {}, lastScreeningAt: null }),
    );
    renderApp('/');
    const alert = await screen.findByRole('alert');
    expect(alert).toHaveTextContent('Could not load the summary figures');
    fail = false;
    await user.click(within(alert).getByRole('button', { name: 'Try again' }));
    expect(await screen.findByTestId('stat-patients')).toHaveTextContent('3');
  });
});
