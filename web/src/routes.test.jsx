/**
 * Route rendering against the in-memory mock API (the same mock as the browser mock build): real providers, real routes.
 */
import { describe, expect, it } from 'vitest';
import { screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { renderApp } from './test/render';
import { resetMockApi, session } from './test/mockApi';
import { DISCLAIMER } from './api/constants';
import { SETTINGS_KEY } from './lib/settings';

function signIn() {
  session.setSignedIn(true);
}

describe('routing and screens (mock API)', () => {
  it('redirects to sign in when there is no session; shell shows disclaimer and demo banner', async () => {
    renderApp('/');
    expect(await screen.findByRole('heading', { level: 1, name: 'Sign in' })).toBeInTheDocument();
    expect(screen.getByTestId('footer-disclaimer')).toHaveTextContent(DISCLAIMER);
    expect(await screen.findByTestId('demo-banner')).toHaveTextContent('Demo mode — not trained');
    expect(screen.getByRole('link', { name: /skip to main content/i })).toHaveAttribute('href', '#main');
    expect(screen.getByRole('main')).toHaveAttribute('id', 'main');
  });

  it('signs in (errors are announced) and lands on the dashboard inside the RetinaCare shell', async () => {
    const user = userEvent.setup();
    renderApp('/signin');
    await screen.findByRole('heading', { name: 'Sign in' });
    await user.type(screen.getByLabelText('Email'), 'worker@demo.local');
    await user.type(screen.getByLabelText('Password'), 'wrong');
    await user.click(screen.getByRole('button', { name: 'Sign in' }));
    expect(await screen.findByText('Email or password is not correct.')).toBeInTheDocument();

    await user.clear(screen.getByLabelText('Password'));
    await user.type(screen.getByLabelText('Password'), 'Demo#2026');
    await user.click(screen.getByRole('button', { name: 'Sign in' }));
    expect(await screen.findByRole('heading', { level: 1, name: 'Dashboard' })).toBeInTheDocument();
    await waitFor(() => expect(document.title).toBe('Dashboard · RetinaCare'));
    // Sidebar with the six primary destinations; the current one is marked.
    const nav = screen.getByRole('navigation', { name: 'Main' });
    const links = within(nav).getAllByRole('link');
    expect(links.map((l) => l.textContent)).toEqual(['Dashboard', 'Babies', 'New screening', 'Screening history', 'Models', 'Settings']);
    expect(within(nav).getByRole('link', { name: 'Dashboard' })).toHaveAttribute('aria-current', 'page');
    expect(within(nav).getByRole('link', { name: 'New screening' })).toHaveAttribute('href', '/screenings/new');
    expect(screen.getAllByText('RetinaCare').length).toBeGreaterThan(0);
    expect(screen.getByRole('button', { name: /sign out/i })).toBeInTheDocument();
  });

  it('a saved session opens in the workspace with its stored results (nothing is re-analysed)', async () => {
    signIn();
    const user = userEvent.setup();
    renderApp('/screenings/s-3');
    expect(await screen.findByRole('heading', { level: 1, name: 'Screening · BABY-001' })).toBeInTheDocument();
    expect(screen.getAllByTestId('queue-item')).toHaveLength(2);
    const panel = screen.getByTestId('saved-photo');
    const meter = within(panel).getByRole('meter');
    const now = Number(meter.getAttribute('aria-valuenow'));
    expect(now).toBeGreaterThanOrEqual(1);
    expect(now).toBeLessThanOrEqual(9);
    expect(within(panel).getByTestId('decision-badge')).toBeInTheDocument();
    expect(within(panel).getByTestId('disclaimer')).toHaveTextContent(DISCLAIMER);
    expect(screen.getByText('Demo result — models not trained')).toBeInTheDocument();
    expect(within(panel).getByRole('radio', { name: /ridge/i })).toBeDisabled();

    await user.click(within(panel).getByRole('button', { name: 'Why this result?' }));
    const table = await within(panel).findByTestId('vessel-table');
    expect(within(table).getByText('Tortuosity, 10 most twisted branches')).toBeInTheDocument();
    expect(within(panel).getByTestId('probability-table')).toBeInTheDocument();
    expect(within(panel).getByTestId('rop-signs')).toHaveTextContent('Review threshold for ROP signs');
    expect(within(panel).getByTestId('rop-measure')).toHaveTextContent('ROP signs (stage evidence)');
    expect(screen.getByRole('link', { name: 'View report' })).toHaveAttribute('href', '/screenings/s-3/report');
    // Opened from history: the sidebar marks "Screening history".
    expect(within(screen.getByRole('navigation', { name: 'Main' })).getByRole('link', { name: 'Screening history' })).toHaveAttribute('aria-current', 'page');
  });

  it('old links still work: /screenings/:id/quality opens the workspace, /babies/:id the baby record, /about the models page', async () => {
    signIn();
    const first = renderApp('/screenings/s-4/quality');
    expect(await screen.findByRole('heading', { level: 1, name: 'Screening · BABY-002' })).toBeInTheDocument();
    first.unmount();
    const second = renderApp('/babies/p-1');
    expect(await screen.findByRole('heading', { level: 1, name: 'BABY-001' })).toBeInTheDocument();
    expect(screen.getByTestId('screening-list').querySelectorAll(':scope > li')).toHaveLength(3);
    expect(within(screen.getByRole('main')).getByRole('link', { name: /New screening/ })).toHaveAttribute('href', '/patients/p-1/screen');
    second.unmount();
    renderApp('/about');
    expect(await screen.findByRole('heading', { level: 1, name: 'Models' })).toBeInTheDocument();
  });

  it('new screening: choosing a baby opens the workspace for that baby with no visit questionnaire first', async () => {
    signIn();
    const user = userEvent.setup();
    renderApp('/screenings/new');
    expect(await screen.findByRole('heading', { level: 1, name: 'New screening' })).toBeInTheDocument();
    const row = (await screen.findByText('BABY-002')).closest('li');
    await user.click(within(row).getByRole('link', { name: /Screen this baby/ }));
    expect(await screen.findByRole('heading', { level: 1, name: 'Screening · BABY-002' })).toBeInTheDocument();
    expect(screen.getByTestId('photo-dropzone')).toBeInTheDocument();
    expect(screen.getByLabelText('Add photos (JPEG or PNG)')).toBeInTheDocument();
    // Visit details are optional and collapsed.
    expect(screen.getByRole('button', { name: 'Visit details (optional)' })).toHaveAttribute('aria-expanded', 'false');
  });

  it('report preview shows the disclaimer and a PDF link', async () => {
    signIn();
    renderApp('/screenings/s-1/report');
    expect(await screen.findByRole('heading', { level: 1, name: 'Report preview' })).toBeInTheDocument();
    expect(screen.getByTestId('report-preview')).toHaveTextContent(DISCLAIMER);
    expect(screen.getByTestId('download-pdf')).toHaveAttribute('href', '/api/screenings/s-1/report.pdf');
  });

  it('models: shows "not trained yet" for an untrained model card', async () => {
    signIn();
    renderApp('/models');
    expect(await screen.findByText('Not trained yet')).toBeInTheDocument();
    expect(screen.queryByTestId('model-card')).not.toBeInTheDocument();
  });

  it('models: renders only what the model card contains (metrics with CIs, gaps, limitations)', async () => {
    // Synthetic card for this test only — clearly fake values, never shipped.
    resetMockApi({
      modelCard: {
        model_version: 'severity-effb3-2026.01.01',
        intended_use: 'Screening support for test purposes.',
        metrics: { auc_plus: { value: 0.123, ci_low: 0.1, ci_high: 0.15, n: 7 } },
        limitations: ['Synthetic test limitation'],
        research_gaps: { G1: 'Gap one text' },
      },
    });
    signIn();
    renderApp('/models');
    const card = await screen.findByTestId('model-card');
    expect(within(card).getByRole('heading', { name: 'Intended use' })).toBeInTheDocument();
    expect(within(card).getByText('0.123 (95% CI 0.1–0.15; n = 7)')).toBeInTheDocument();
    expect(within(card).getByText('Synthetic test limitation')).toBeInTheDocument();
    expect(within(card).getByText('Gap one text')).toBeInTheDocument();
    expect(screen.queryByText('Not trained yet')).not.toBeInTheDocument();
  });

  it('settings: theme, vibration and text size are applied and persisted', async () => {
    signIn();
    const user = userEvent.setup();
    renderApp('/settings');
    await screen.findByRole('heading', { level: 1, name: 'Settings' });
    await user.click(screen.getByRole('radio', { name: 'Dark' }));
    await user.click(screen.getByRole('radio', { name: 'Extra large' }));
    await user.click(screen.getByRole('switch', { name: 'Vibrate on tap' }));
    await waitFor(() => expect(document.documentElement.dataset.theme).toBe('dark'));
    expect(document.documentElement.dataset.textSize).toBe('x-large');
    expect(JSON.parse(window.localStorage.getItem(SETTINGS_KEY) || '{}')).toEqual({
      theme: 'dark',
      vibration: true,
      textSize: 'x-large',
    });
    expect(screen.getByRole('switch', { name: 'Vibrate on tap' })).toBeChecked();
  });

  it('unknown routes show a not-found page', async () => {
    signIn();
    renderApp('/nope');
    expect(await screen.findByRole('heading', { level: 1, name: 'Page not found' })).toBeInTheDocument();
  });
});
