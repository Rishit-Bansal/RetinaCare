import { describe, expect, it, vi } from 'vitest';
import { render, screen, within } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { AppProviders, createAppStore, ROUTER_FUTURE } from '../App';
import { jsonResponse, session, useRoute } from '../test/mockApi';
import PatientRecord from './PatientRecord';

// Record which points the record hands to the chart (the SVG geometry has its own tests in lib/trend).
vi.mock('../components/charts/VsiTrendChart', () => ({
  default: ({ points }) => <div data-testid="vsi-trend-chart" data-points={points.map((p) => p.screeningId).join(',')} />,
}));

function renderRecord(id) {
  session.setSignedIn(true);
  return render(
    <AppProviders store={createAppStore({ retries: 0 })}>
      <MemoryRouter initialEntries={[`/patients/${id}`]} future={ROUTER_FUTURE}>
        <Routes>
          <Route path="/patients/:id" element={<PatientRecord />} />
        </Routes>
      </MemoryRouter>
    </AppProviders>,
  );
}

function result(modelVersion, vsi, code = 'REFER_REVIEW') {
  return {
    id: `r-${modelVersion}-${vsi}`,
    modelVersion,
    demoMode: modelVersion === 'STUB',
    vsi,
    probs: { normal: 0.2, preplus: 0.5, plus: 0.3 },
    decision: { code, reasons: [] },
    quality: { ok: true, reasons: [], scores: {} },
    ood: { flag: false },
    bleeding: { prob: null, available: false },
    evidence: {},
  };
}

const MIXED = {
  patient: { id: 'p-mix', babyCode: 'MIX-1', gaWeeks: 30, bwGrams: 1200 },
  screenings: [
    { id: 's-real', date: '2026-09-01T00:00:00Z', pmaWeeks: 33, summaryDecision: 'REFER_REVIEW',
      images: [{ id: 'i1', eye: 'OD', result: result('severity-effb3-2026.10.01', 4.2) }] },
    { id: 's-stub', date: '2026-09-15T00:00:00Z', pmaWeeks: 35, summaryDecision: 'REFER_REVIEW',
      images: [{ id: 'i2', eye: 'OD', result: result('STUB', 6.1) }] },
  ],
  vsiTrend: [
    { screeningId: 's-real', date: '2026-09-01T00:00:00Z', pmaWeeks: 33, vsi: 4.2 },
    { screeningId: 's-stub', date: '2026-09-15T00:00:00Z', pmaWeeks: 35, vsi: 6.1 },
  ],
};

describe('baby record', () => {
  it('shows the baby details, the New screening action and the sessions newest first with per-photo results', async () => {
    renderRecord('p-1');
    expect(await screen.findByRole('heading', { level: 1, name: 'BABY-001' })).toBeInTheDocument();
    const crumbs = screen.getByRole('navigation', { name: 'Breadcrumb' });
    expect(within(crumbs).getByRole('link', { name: 'Babies' })).toHaveAttribute('href', '/patients');
    expect(within(crumbs).getByText('BABY-001')).toHaveAttribute('aria-current', 'page');

    const meta = screen.getByTestId('record-meta');
    expect(meta).toHaveTextContent('GA at birth27 weeks');
    expect(meta).toHaveTextContent('Birth weight900 g');
    expect(meta).toHaveTextContent('Registered20 Aug 2026');
    expect(meta).toHaveTextContent('Screenings3');
    expect(meta).toHaveTextContent('Photos6');
    expect(screen.getByRole('link', { name: 'New screening' })).toHaveAttribute('href', '/patients/p-1/screen');

    const items = within(screen.getByTestId('screening-list')).getAllByRole('listitem');
    expect(items).toHaveLength(3);
    expect(items.map((li) => within(li).getByRole('heading', { level: 3 }).textContent)).toEqual([
      expect.stringContaining('29 Sep 2026'),
      expect.stringContaining('15 Sep 2026'),
      expect.stringContaining('1 Sep 2026'),
    ]);

    const newest = items[0];
    expect(newest).toHaveTextContent('PMA35 weeks');
    expect(newest).toHaveTextContent('Session result');
    // The session badge and one chip per photo, each with its own decision from the API.
    expect(newest.querySelector('.badge[data-decision]')).not.toBeNull();
    expect(newest.querySelectorAll('.chip[data-decision]')).toHaveLength(2);
    expect(within(newest).getByRole('img', { name: 'Photo 1, Right eye (OD)' })).toBeInTheDocument();
    expect(within(newest).getByRole('img', { name: 'Photo 2, Left eye (OS)' })).toBeInTheDocument();
    expect(within(newest).getByRole('link', { name: /^Open screening/ })).toHaveAttribute('href', '/screenings/s-3');
    expect(within(newest).getByRole('link', { name: /^Report/ })).toHaveAttribute('href', '/screenings/s-3/report');
    expect(screen.getByTestId('disclaimer')).toBeInTheDocument();
  });

  it('BABY-003 has no screenings yet and offers to start the first one', async () => {
    renderRecord('p-3');
    expect(await screen.findByRole('heading', { level: 1, name: 'BABY-003' })).toBeInTheDocument();
    expect(screen.getByText('No screenings yet')).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'Start the first screening' })).toHaveAttribute('href', '/patients/p-3/screen');
    expect(screen.queryByTestId('screening-list')).not.toBeInTheDocument();
    expect(screen.queryByRole('heading', { name: 'Vascular severity index over time' })).not.toBeInTheDocument();
  });

  it('says when the baby does not exist', async () => {
    renderRecord('p-nope');
    expect(await screen.findByText('We could not find that baby')).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'Back to babies' })).toHaveAttribute('href', '/patients');
  });

  it('shows an error with a retry when the record cannot load', async () => {
    useRoute('GET', '/api/patients/:id', () => new Response('down', { status: 500 }));
    renderRecord('p-1');
    const alert = await screen.findByRole('alert');
    expect(alert).toHaveTextContent('Could not load this baby');
    expect(within(alert).getByRole('button', { name: 'Try again' })).toBeInTheDocument();
  });
});

describe('baby record: demo (STUB) results and model versions', () => {
  it('tags demo visits in the list and table and leaves them out of the VSI chart', async () => {
    useRoute('GET', '/api/patients/:id', () => jsonResponse(MIXED));
    renderRecord('p-mix');
    expect(await screen.findByRole('heading', { level: 1, name: 'MIX-1' })).toBeInTheDocument();
    expect(screen.getByRole('heading', { level: 2, name: 'Vascular severity index over time' })).toBeInTheDocument();
    expect(await screen.findByTestId('vsi-trend-chart')).toHaveAttribute('data-points', 's-real');
    expect(screen.getByTestId('trend-demo-note')).toHaveTextContent('1 visit has demo results');

    const rows = within(screen.getByTestId('trend-table')).getAllByRole('row').slice(1);
    expect(within(rows[0]).queryByTestId('demo-tag')).not.toBeInTheDocument();
    expect(within(rows[0]).getByText('severity-effb3-2026.10.01')).toBeInTheDocument();
    expect(within(rows[1]).getByTestId('demo-tag')).toHaveTextContent('Demo — not trained');

    const items = within(screen.getByTestId('screening-list')).getAllByRole('listitem');
    // Newest first: the STUB visit (15 Sep) is tagged, the real one is not.
    expect(within(items[0]).getByTestId('demo-tag')).toBeInTheDocument();
    expect(within(items[1]).queryByTestId('demo-tag')).not.toBeInTheDocument();
    expect(screen.queryByTestId('trend-version-note')).not.toBeInTheDocument();
  });

  it('shows no chart when every visit is a demo result (the mock API data is all STUB)', async () => {
    renderRecord('p-1');
    expect(await screen.findByRole('heading', { level: 1, name: 'BABY-001' })).toBeInTheDocument();
    expect(screen.getByTestId('trend-demo-note')).toHaveTextContent('3 visits have demo results');
    expect(screen.queryByTestId('vsi-trend-chart')).not.toBeInTheDocument();
    expect(within(screen.getByTestId('trend-table')).getAllByTestId('demo-tag')).toHaveLength(3);
  });

  it('plots real scores from different model versions together and says so', async () => {
    const twoVersions = {
      ...MIXED,
      screenings: [
        MIXED.screenings[0],
        { ...MIXED.screenings[1], images: [{ id: 'i2', eye: 'OS', result: result('severity-effb3-2026.10.26', 6.1) }] },
      ],
    };
    useRoute('GET', '/api/patients/:id', () => jsonResponse(twoVersions));
    renderRecord('p-mix');
    expect(await screen.findByTestId('vsi-trend-chart')).toHaveAttribute('data-points', 's-real,s-stub');
    expect(screen.getByTestId('trend-version-note')).toHaveTextContent('2 model versions');
    expect(screen.queryByTestId('trend-demo-note')).not.toBeInTheDocument();
  });
});
