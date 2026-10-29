import { describe, expect, it } from 'vitest';
import { screen, within } from '@testing-library/react';
import { renderApp } from '../test/render';
import { jsonResponse, resetMockApi, session, useRoute } from '../test/mockApi';

function signIn() {
  session.setSignedIn(true);
}

describe('Models page', () => {
  it('shows the one analysis model from the health check and "Not trained yet" for an untrained card', async () => {
    signIn();
    renderApp('/models');
    expect(await screen.findByRole('heading', { level: 1, name: 'Models' })).toBeInTheDocument();
    expect(screen.getByText('The analysis model in use and its evaluation, read from the model card')).toBeInTheDocument();
    const inUse = await screen.findByTestId('model-in-use');
    expect(within(inUse).getByText('STUB')).toBeInTheDocument();
    expect(within(inUse).getByText('Demo — placeholder (stub) models, not trained')).toBeInTheDocument();
    expect(await screen.findByText('Not trained yet')).toBeInTheDocument();
    expect(screen.queryByTestId('model-card')).not.toBeInTheDocument();
    // The mock health check reports no components, so none are listed; and there is never a model picker.
    expect(screen.queryByTestId('model-components')).not.toBeInTheDocument();
    expect(screen.queryByRole('combobox')).not.toBeInTheDocument();
    expect(screen.queryByRole('radio')).not.toBeInTheDocument();
    expect(screen.getByRole('heading', { level: 2, name: 'Task, input and outputs' })).toBeInTheDocument();
    expect(screen.getByTestId('disclaimer')).toBeInTheDocument();
  });

  it('lists only the components the health check reports, marking placeholders in words', async () => {
    useRoute('GET', '/api/health', () =>
      jsonResponse({
        status: 'ok',
        mode: 'real',
        modelVersion: 'severity-effb3-2026.10.26',
        ml: { reachable: true, components: { severity: true, vessel: true, ridge: false } },
      }),
    );
    signIn();
    renderApp('/models');
    const list = await screen.findByTestId('model-components');
    expect(within(list).getAllByRole('listitem')).toHaveLength(3);
    expect(within(list).getByText('Severity model (plus-disease score): released model loaded')).toBeInTheDocument();
    expect(within(list).getByText('Ridge detector (stage evidence): placeholder, no released model')).toBeInTheDocument();
    expect(within(list).queryByText(/Bleeding probe/)).not.toBeInTheDocument();
    const inUse = screen.getByTestId('model-in-use');
    expect(within(inUse).getByText('severity-effb3-2026.10.26')).toBeInTheDocument();
    expect(within(inUse).getByText('Real models')).toBeInTheDocument();
    expect(within(inUse).getByText('Reachable')).toBeInTheDocument();
  });

  it('renders only what the model card contains (metrics with CIs, lists, subsections)', async () => {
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
    expect(within(card).getByRole('heading', { level: 3, name: 'Intended use' })).toBeInTheDocument();
    expect(within(card).getByText('0.123 (95% CI 0.1–0.15; n = 7)')).toBeInTheDocument();
    expect(within(card).getByText('Synthetic test limitation')).toBeInTheDocument();
    expect(within(card).getByText('Gap one text')).toBeInTheDocument();
    expect(screen.queryByText('Not trained yet')).not.toBeInTheDocument();
  });

  it('shows an error with a retry when the model card cannot be loaded', async () => {
    useRoute('GET', '/api/model-card', () => jsonResponse({ error: { code: 'ML_DOWN', message: 'Service unavailable' } }, 503));
    signIn();
    renderApp('/models');
    expect(await screen.findByText('Could not load the model card')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Try again' })).toBeInTheDocument();
  });

  it('the old /about address opens the Models page', async () => {
    signIn();
    renderApp('/about');
    expect(await screen.findByRole('heading', { level: 1, name: 'Models' })).toBeInTheDocument();
  });
});
