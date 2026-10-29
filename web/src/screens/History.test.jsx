import { beforeEach, describe, expect, it } from 'vitest';
import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { jsonResponse, session, useRoute } from '../test/mockApi';
import { getStats, searchScreenings } from '../api/client';
import { signOutOnUnauthorized } from '../api/hooks';
import { createQueryStore, QueryStoreProvider } from '../api/store';
import { SettingsProvider } from '../app/settings-context';
import { ToastProvider } from '../components/Toast';
import { DECISION_META } from '../lib/decision';
import History from './History';

/*
 * The app's real providers around the history route, with a fresh cache and no retries. (renderApp from
 * test/render.jsx imports App.jsx, which lazy-imports every screen; this screen is rendered directly so the tests do
 * not depend on the other screens' modules.)
 */
function renderHistory() {
  const store = createQueryStore({ retries: 0, onError: signOutOnUnauthorized });
  return render(
    <QueryStoreProvider store={store}>
      <SettingsProvider>
        <ToastProvider>
          <MemoryRouter initialEntries={['/history']} future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
            <Routes>
              <Route path="/history" element={<History />} />
            </Routes>
          </MemoryRouter>
        </ToastProvider>
      </SettingsProvider>
    </QueryStoreProvider>,
  );
}

const bodyRows = () => within(screen.getByTestId('history-table')).getAllByRole('row').slice(1);

async function openHistory() {
  const user = userEvent.setup();
  renderHistory();
  expect(await screen.findByRole('heading', { level: 1, name: 'Screening history' })).toBeInTheDocument();
  await screen.findByTestId('history-table');
  return user;
}

describe('screening history', () => {
  // Signed in before each test so it can read the expected values straight from the mock API.
  beforeEach(() => session.setSignedIn(true));

  it('lists the saved sessions, most recent first, with links to record, session and report', async () => {
    const { screenings, total } = await searchScreenings({ limit: 20 });
    await openHistory();
    const rows = bodyRows();
    expect(rows).toHaveLength(screenings.length);
    screenings.forEach((s, i) => {
      expect(within(rows[i]).getByRole('link', { name: s.patient.babyCode })).toHaveAttribute('href', `/patients/${s.patientId}`);
      expect(within(rows[i]).getByRole('link', { name: /^Open session/ })).toHaveAttribute('href', `/screenings/${s.id}`);
      expect(within(rows[i]).getByRole('link', { name: /^Report for/ })).toHaveAttribute('href', `/screenings/${s.id}/report`);
      expect(rows[i].querySelector(`[data-decision="${s.summaryDecision}"]`)).not.toBeNull();
    });
    expect(screen.getByTestId('history-range')).toHaveTextContent(`Showing 1–${screenings.length} of ${total}`);
    expect(screen.getByRole('button', { name: 'Previous' })).toBeDisabled();
    expect(screen.getByRole('button', { name: 'Next' })).toBeDisabled();
    expect(screen.queryByRole('button', { name: 'Clear filters' })).not.toBeInTheDocument();
    expect(screen.getByTestId('disclaimer')).toBeInTheDocument();
  });

  it('narrows the list by result and offers Clear filters', async () => {
    const stats = await getStats();
    const code = Object.keys(stats.byDecision).find((c) => stats.byDecision[c] > 0);
    const expected = await searchScreenings({ limit: 20, decision: code });
    const user = await openHistory();

    await user.selectOptions(screen.getByLabelText('Result'), DECISION_META[code].title);
    await waitFor(() => expect(bodyRows()).toHaveLength(expected.total));
    for (const row of bodyRows()) expect(row.querySelector(`[data-decision="${code}"]`)).not.toBeNull();

    await user.click(screen.getByRole('button', { name: 'Clear filters' }));
    expect(screen.getByLabelText('Result')).toHaveValue('');
    await waitFor(() => expect(bodyRows()).toHaveLength(stats.screenings));
    expect(screen.queryByRole('button', { name: 'Clear filters' })).not.toBeInTheDocument();
  });

  it('searches by baby code (debounced) and explains when nothing matches', async () => {
    const expected = await searchScreenings({ limit: 20, query: 'BABY-002' });
    const user = await openHistory();

    await user.type(screen.getByLabelText('Baby code'), 'BABY-002');
    await waitFor(() => expect(bodyRows()).toHaveLength(expected.total));
    for (const row of bodyRows()) expect(within(row).getByRole('link', { name: 'BABY-002' })).toBeInTheDocument();

    await user.clear(screen.getByLabelText('Baby code'));
    await user.type(screen.getByLabelText('Baby code'), 'NO-SUCH-BABY');
    expect(await screen.findByText('No sessions match these filters')).toBeInTheDocument();
    const empty = screen.getByText('No sessions match these filters').closest('.empty-state');
    await user.click(within(empty).getByRole('button', { name: 'Clear filters' }));
    expect(screen.getByLabelText('Baby code')).toHaveValue('');
    expect(await screen.findByTestId('history-table')).toBeInTheDocument();
  });

  it('filters by date and rejects a From date after the To date', async () => {
    const { screenings } = await searchScreenings({ limit: 20 });
    const newest = screenings[0].date.slice(0, 10);
    const user = await openHistory();

    await user.type(screen.getByLabelText('From'), newest);
    await waitFor(() => expect(bodyRows()).toHaveLength(screenings.filter((s) => s.date.slice(0, 10) >= newest).length));

    await user.type(screen.getByLabelText('To'), '2026-01-01');
    expect(screen.getByRole('alert')).toHaveTextContent('“To” must be the same as or after “From”');
    expect(screen.getByLabelText('To')).toHaveAttribute('aria-invalid', 'true');
  });

  it('pages through 20 sessions at a time', async () => {
    const { screenings } = await searchScreenings({ limit: 1 });
    const offsets = [];
    useRoute('GET', '/api/screenings', ({ url }) => {
      const offset = Number(url.searchParams.get('offset') ?? 0);
      offsets.push(offset);
      const count = offset === 0 ? 20 : 5;
      const page = Array.from({ length: count }, (_, i) => ({ ...screenings[0], id: `s-page-${offset + i}` }));
      return jsonResponse({ screenings: page, total: 25, offset });
    });
    const user = await openHistory();
    expect(bodyRows()).toHaveLength(20);
    expect(screen.getByTestId('history-range')).toHaveTextContent('Showing 1–20 of 25');

    await user.click(screen.getByRole('button', { name: 'Next' }));
    await waitFor(() => expect(screen.getByTestId('history-range')).toHaveTextContent('Showing 21–25 of 25'));
    expect(bodyRows()).toHaveLength(5);
    expect(offsets).toContain(20);
    expect(screen.getByRole('button', { name: 'Next' })).toBeDisabled();

    await user.click(screen.getByRole('button', { name: 'Previous' }));
    await waitFor(() => expect(screen.getByTestId('history-range')).toHaveTextContent('Showing 1–20 of 25'));
  });

  it('shows an empty state when no screening is saved', async () => {
    useRoute('GET', '/api/screenings', () => jsonResponse({ screenings: [], total: 0, offset: 0 }));
    renderHistory();
    expect(await screen.findByText('No screenings saved yet')).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'Start new screening' })).toHaveAttribute('href', '/screenings/new');
  });

  it('shows an error with retry', async () => {
    let fail = true;
    useRoute('GET', '/api/screenings', () =>
      fail
        ? jsonResponse({ error: { code: 'INTERNAL', message: 'History unavailable.' } }, 500)
        : jsonResponse({ screenings: [], total: 0, offset: 0 }),
    );
    const user = userEvent.setup();
    renderHistory();
    const alert = await screen.findByRole('alert');
    expect(alert).toHaveTextContent('Could not load screening history');
    fail = false;
    await user.click(within(alert).getByRole('button', { name: 'Try again' }));
    expect(await screen.findByText('No screenings saved yet')).toBeInTheDocument();
  });
});
