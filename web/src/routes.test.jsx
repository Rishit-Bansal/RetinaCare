/**
 * Route rendering against the in-memory mock API (the same mock as the browser mock build): real providers, real routes.
 */
import { describe, expect, it } from 'vitest';
import { screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { renderApp } from './test/render';
import { resetMockApi, session } from './test/mockApi';
import { seedMockDb } from './mocks/db';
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

  it('signs in (errors are announced) and lands on Home with recent screenings', async () => {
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
    expect(await screen.findByRole('heading', { level: 1, name: 'Hello, Asha' })).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'New screening' })).toHaveAttribute('href', '/screenings/new');
    const list = await screen.findByTestId('screening-list');
    expect(within(list).getAllByRole('link').length).toBe(4);
    // Every row carries a decision badge (icon + words).
    expect(list.querySelectorAll('[data-decision]').length).toBe(4);
  });

  it('result screen: meter, per-photo tabs, decision badge, disclaimer and "Why this result?"', async () => {
    signIn();
    const user = userEvent.setup();
    renderApp('/screenings/s-3');
    expect(await screen.findByRole('heading', { level: 1, name: 'Result for BABY-001' })).toBeInTheDocument();
    expect(screen.getAllByRole('tab')).toHaveLength(2);
    const meter = screen.getByRole('meter');
    const now = Number(meter.getAttribute('aria-valuenow'));
    expect(now).toBeGreaterThanOrEqual(1);
    expect(now).toBeLessThanOrEqual(9);
    expect(screen.getAllByTestId('decision-badge').length).toBeGreaterThanOrEqual(2);
    expect(screen.getByTestId('disclaimer')).toHaveTextContent(DISCLAIMER);
    expect(screen.getByText('Demo result — models not trained')).toBeInTheDocument();
    expect(screen.getByRole('radio', { name: /ridge/i })).toBeDisabled();

    const panel = screen.getByRole('tabpanel');
    await user.click(within(panel).getByRole('button', { name: 'Why this result?' }));
    const table = await within(panel).findByTestId('vessel-table');
    expect(within(table).getByText('Tortuosity, 10 most twisted branches')).toBeInTheDocument();
    expect(within(panel).getByTestId('probability-table')).toBeInTheDocument();
    expect(within(panel).getByTestId('rop-signs')).toHaveTextContent('Chance of ROP signs');
    expect(within(panel).getByText(/Unusual image: not flagged/)).toBeInTheDocument();
    expect(within(panel).getByText(/no separate check is available/)).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'View report' })).toHaveAttribute('href', '/screenings/s-3/report');
  });

  it('quality feedback lists unreadable photos with reasons and a one-tap retake', async () => {
    const db = seedMockDb();
    const s = db.findScreening('s-4');
    const img = s?.images[0];
    if (!img) throw new Error('seed changed');
    img.result = { ...img.result, decision: { code: 'RETAKE', reasons: ['image is blurry'] }, quality: { ok: false, reasons: ['image is blurry'] } };
    resetMockApi({ db });
    signIn();
    renderApp('/screenings/s-4/quality');
    expect(await screen.findByRole('heading', { level: 1, name: '1 photo needs a retake' })).toBeInTheDocument();
    const card = screen.getByTestId('retake-card');
    expect(within(card).getByText('Image is blurry')).toBeInTheDocument();
    expect(within(card).getByRole('button', { name: 'Retake photo' })).toBeInTheDocument();
    const input = screen.getByTestId('retake-input-0');
    expect(input).toHaveAttribute('capture', 'environment');
    expect(input).toHaveAttribute('accept', 'image/jpeg,image/png');
  });

  it('new screening wizard: baby → visit → photos', async () => {
    signIn();
    const user = userEvent.setup();
    renderApp('/screenings/new');
    expect(await screen.findByRole('heading', { name: 'Which baby?' })).toBeInTheDocument();
    const continueBtn = screen.getByRole('button', { name: 'Continue' });
    expect(continueBtn).toBeDisabled();
    await user.click(await screen.findByRole('radio', { name: /BABY-002/ }));
    await user.click(continueBtn);

    expect(await screen.findByRole('heading', { name: 'About this visit' })).toBeInTheDocument();
    // Camera and PMA are optional: the camera starts as "Not known" and Continue works without them.
    expect(screen.getByLabelText(/Camera/)).toHaveDisplayValue('Not known');
    await user.click(screen.getByRole('button', { name: 'Continue' }));
    expect(await screen.findByRole('heading', { name: 'Add photos' })).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Back' }));
    expect(await screen.findByRole('heading', { name: 'About this visit' })).toBeInTheDocument();
    await user.selectOptions(screen.getByLabelText(/Camera/), 'neo');
    await user.type(screen.getByLabelText(/Post-menstrual age/), '34');
    await user.click(screen.getByRole('button', { name: 'Continue' }));

    expect(await screen.findByRole('heading', { name: 'Add photos' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Analyse photos' })).toBeDisabled();
    expect(screen.getByLabelText('Add photos (JPEG or PNG)')).toBeInTheDocument();
    const steps = screen.getByRole('list', { name: 'Screening steps' });
    expect(within(steps).getByText('Photos').closest('li')).toHaveAttribute('aria-current', 'step');
  });

  it('baby history shows the VSI trend table and screenings', async () => {
    signIn();
    renderApp('/babies/p-1');
    expect(await screen.findByRole('heading', { level: 1, name: 'BABY-001' })).toBeInTheDocument();
    const table = screen.getByTestId('trend-table');
    expect(within(table).getAllByRole('row')).toHaveLength(4); // header + 3 visits
    expect(screen.getByTestId('screening-list').querySelectorAll('li')).toHaveLength(3);
    expect(screen.getByRole('link', { name: 'New screening for BABY-001' })).toHaveAttribute('href', '/screenings/new?patient=p-1');
  });

  it('report preview shows the disclaimer and a PDF link', async () => {
    signIn();
    renderApp('/screenings/s-1/report');
    expect(await screen.findByRole('heading', { level: 1, name: 'Report preview' })).toBeInTheDocument();
    expect(screen.getByTestId('report-preview')).toHaveTextContent(DISCLAIMER);
    expect(screen.getByTestId('download-pdf')).toHaveAttribute('href', '/api/screenings/s-1/report.pdf');
  });

  it('about: shows "not trained yet" for an untrained model card', async () => {
    signIn();
    renderApp('/about');
    expect(await screen.findByText('Not trained yet')).toBeInTheDocument();
    expect(screen.queryByTestId('model-card')).not.toBeInTheDocument();
  });

  it('about: renders only what the model card contains (metrics with CIs, gaps, limitations)', async () => {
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
    renderApp('/about');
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
