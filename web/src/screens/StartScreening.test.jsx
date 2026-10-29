import { describe, expect, it } from 'vitest';
import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter, Route, Routes, useParams } from 'react-router-dom';
import { AppProviders, createAppStore, ROUTER_FUTURE } from '../App';
import { session } from '../test/mockApi';
import StartScreening from './StartScreening';

function WorkspaceStub() {
  const { patientId } = useParams();
  return <h1>{`Workspace ${patientId}`}</h1>;
}

/** The start page with a stub for the screening workspace it hands over to. */
function renderStart(path = '/screenings/new') {
  session.setSignedIn(true);
  return render(
    <AppProviders store={createAppStore({ retries: 0 })}>
      <MemoryRouter initialEntries={[path]} future={ROUTER_FUTURE}>
        <Routes>
          <Route path="/screenings/new" element={<StartScreening />} />
          <Route path="/patients/:patientId/screen" element={<WorkspaceStub />} />
        </Routes>
      </MemoryRouter>
    </AppProviders>,
  );
}

describe('new screening start page', () => {
  it('offers both options and lists babies most recently screened first', async () => {
    renderStart();
    expect(await screen.findByRole('heading', { level: 1, name: 'New screening' })).toBeInTheDocument();
    expect(screen.getByText('Choose the baby to screen. You can add as many photos as you need on the next page.')).toBeInTheDocument();
    expect(screen.getByRole('heading', { level: 2, name: 'Find a registered baby' })).toBeInTheDocument();
    expect(screen.getByRole('heading', { level: 2, name: 'Register a new baby' })).toBeInTheDocument();
    const list = await screen.findByTestId('baby-pick-list');
    const items = within(list).getAllByRole('listitem');
    expect(items.map((li) => li.querySelector('.strong').textContent)).toEqual(['BABY-002', 'BABY-001', 'BABY-003']);
    expect(items[2]).toHaveTextContent('Not screened yet');
  });

  it('search, then "Screen this baby" opens the workspace for that baby', async () => {
    const user = userEvent.setup();
    renderStart();
    await screen.findByTestId('baby-pick-list');
    await user.type(screen.getByLabelText('Search by baby code'), '001');
    await waitFor(() => expect(screen.queryByRole('link', { name: 'Screen this baby (BABY-002)' })).not.toBeInTheDocument());
    await user.click(screen.getByRole('link', { name: 'Screen this baby (BABY-001)' }));
    expect(await screen.findByRole('heading', { level: 1, name: 'Workspace p-1' })).toBeInTheDocument();
  });

  it('says when no baby matches the search', async () => {
    const user = userEvent.setup();
    renderStart();
    await screen.findByTestId('baby-pick-list');
    await user.type(screen.getByLabelText('Search by baby code'), 'QQQ');
    expect(await screen.findByText('No baby matches “QQQ”')).toBeInTheDocument();
  });

  it('registering a new baby goes straight to the workspace for that baby', async () => {
    const user = userEvent.setup();
    renderStart();
    await screen.findByTestId('baby-pick-list');
    await user.click(screen.getByRole('button', { name: 'Register and start screening' }));
    expect(screen.getByText('Enter a baby code.')).toBeInTheDocument();

    await user.type(screen.getByLabelText('Baby code'), 'NICU-200');
    await user.type(screen.getByLabelText(/Birth weight/), '1300');
    await user.click(screen.getByRole('button', { name: 'Register and start screening' }));
    expect(await screen.findByRole('heading', { level: 1, name: /^Workspace p-\d+$/ })).toBeInTheDocument();
  });

  it('shows a duplicate code next to the baby code field', async () => {
    const user = userEvent.setup();
    renderStart();
    await user.type(screen.getByLabelText('Baby code'), 'BABY-002');
    await user.click(screen.getByRole('button', { name: 'Register and start screening' }));
    expect(await screen.findByText(/already exists/)).toBeInTheDocument();
    expect(screen.getByLabelText('Baby code')).toHaveAttribute('aria-invalid', 'true');
  });

  it('old links with ?patient=<id> go straight to that baby’s workspace', async () => {
    renderStart('/screenings/new?patient=p-2');
    expect(await screen.findByRole('heading', { level: 1, name: 'Workspace p-2' })).toBeInTheDocument();
  });
});
