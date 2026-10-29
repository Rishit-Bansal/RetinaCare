import { describe, expect, it } from 'vitest';
import { screen, within } from '@testing-library/react';
import { renderApp } from '../test/render';
import { jsonResponse, session, useRoute } from '../test/mockApi';
import { DISCLAIMER } from '../api/constants';

describe('Report preview', () => {
  it('has breadcrumbs, the disclaimer, a PDF link and a way back to the results', async () => {
    session.setSignedIn(true);
    renderApp('/screenings/s-1/report');
    expect(await screen.findByRole('heading', { level: 1, name: 'Report preview' })).toBeInTheDocument();
    const crumbs = screen.getByRole('navigation', { name: 'Breadcrumb' });
    expect(within(crumbs).getByRole('link', { name: 'Screening history' })).toHaveAttribute('href', '/history');
    expect(within(crumbs).getByText('Report')).toHaveAttribute('aria-current', 'page');
    expect(within(crumbs).getAllByRole('link')).toHaveLength(2);
    expect(screen.getByTestId('report-preview')).toHaveTextContent(DISCLAIMER);
    expect(screen.getByTestId('download-pdf')).toHaveAttribute('href', '/api/screenings/s-1/report.pdf');
    expect(screen.getByRole('link', { name: 'View results' })).toHaveAttribute('href', '/screenings/s-1');
    expect(screen.getByTestId('disclaimer')).toBeInTheDocument();
  });

  it('shows an error when the session cannot be loaded', async () => {
    useRoute('GET', '/api/screenings/:id', () => jsonResponse({ error: { code: 'NOT_FOUND', message: 'No such screening.' } }, 404));
    session.setSignedIn(true);
    renderApp('/screenings/nope/report');
    expect(await screen.findByText('Could not load this report')).toBeInTheDocument();
    expect(screen.getByRole('heading', { level: 1, name: 'Report preview' })).toBeInTheDocument();
  });
});
