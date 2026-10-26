import { describe, expect, it, vi } from 'vitest';
import { screen, within } from '@testing-library/react';
import { http, HttpResponse } from 'msw';
import type { VsiPoint } from '../api/types';
import { renderApp } from '../test/render';
import { server, session } from '../test/server';

// Recharts draws nothing in jsdom (no layout); record which points the history screen hands to the chart instead.
vi.mock('../components/charts/VsiTrendChart', () => ({
  default: ({ points }: { points: VsiPoint[] }) => (
    <div data-testid="vsi-trend-chart" data-points={points.map((p) => p.screeningId).join(',')} />
  ),
}));

function result(modelVersion: string, vsi: number) {
  return {
    id: `r-${modelVersion}-${vsi}`,
    modelVersion,
    demoMode: modelVersion === 'STUB',
    vsi,
    probs: { normal: 0.2, preplus: 0.5, plus: 0.3 },
    decision: { code: 'REFER_REVIEW', reasons: [] },
    quality: { ok: true, reasons: [], scores: {} },
    ood: { flag: false },
    bleeding: { prob: null, available: false },
    evidence: {},
  };
}

const MIXED = {
  patient: { id: 'p-mix', babyCode: 'MIX-1', gaWeeks: 30, bwGrams: 1200 },
  screenings: [
    {
      id: 's-real',
      date: '2026-09-01T00:00:00Z',
      pmaWeeks: 33,
      summaryDecision: 'REFER_REVIEW',
      images: [{ id: 'i1', eye: 'OD', result: result('severity-effb3-2026.10.01', 4.2) }],
    },
    {
      id: 's-stub',
      date: '2026-09-15T00:00:00Z',
      pmaWeeks: 35,
      summaryDecision: 'REFER_REVIEW',
      images: [{ id: 'i2', eye: 'OD', result: result('STUB', 6.1) }],
    },
  ],
  vsiTrend: [
    { screeningId: 's-real', date: '2026-09-01T00:00:00Z', pmaWeeks: 33, vsi: 4.2 },
    { screeningId: 's-stub', date: '2026-09-15T00:00:00Z', pmaWeeks: 35, vsi: 6.1 },
  ],
};

describe('baby history: demo (STUB) results', () => {
  it('tags demo visits in the list and table and leaves them out of the VSI chart', async () => {
    session.setSignedIn(true);
    server.use(http.get('*/api/patients/:id', () => HttpResponse.json(MIXED)));
    renderApp('/babies/p-mix');
    expect(await screen.findByRole('heading', { level: 1, name: 'MIX-1' })).toBeInTheDocument();
    expect(await screen.findByTestId('vsi-trend-chart')).toHaveAttribute('data-points', 's-real');
    expect(screen.getByTestId('trend-demo-note')).toHaveTextContent('1 visit has demo results');

    const rows = within(screen.getByTestId('trend-table')).getAllByRole('row').slice(1);
    expect(within(rows[0]!).queryByTestId('demo-tag')).not.toBeInTheDocument();
    expect(within(rows[1]!).getByTestId('demo-tag')).toHaveTextContent('Demo — not trained');

    const items = within(screen.getByTestId('screening-list')).getAllByRole('listitem');
    // Newest first: the STUB visit (15 Sep) is tagged, the real one is not.
    expect(within(items[0]!).getByTestId('demo-tag')).toBeInTheDocument();
    expect(within(items[1]!).queryByTestId('demo-tag')).not.toBeInTheDocument();
  });

  it('shows no chart when every visit is a demo result (the mock API data is all STUB)', async () => {
    session.setSignedIn(true);
    renderApp('/babies/p-1');
    expect(await screen.findByRole('heading', { level: 1, name: 'BABY-001' })).toBeInTheDocument();
    expect(screen.getByTestId('trend-demo-note')).toHaveTextContent('3 visits have demo results');
    expect(screen.queryByTestId('vsi-trend-chart')).not.toBeInTheDocument();
    expect(within(screen.getByTestId('trend-table')).getAllByTestId('demo-tag')).toHaveLength(3);
  });
});
