import { describe, expect, it } from 'vitest';
import { render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter, Route, Routes, useParams } from 'react-router-dom';
import { AppProviders, createAppStore, ROUTER_FUTURE } from '../App';
import { jsonResponse, session, useRoute } from '../test/mockApi';
import Patients from './Patients';

function Stub({ name }) {
  const params = useParams();
  return <h1>{`${name} ${Object.values(params).join(',')}`}</h1>;
}

/** The registry with stub pages for the places it links to (the real screens have their own tests). */
function renderRegistry() {
  session.setSignedIn(true);
  return render(
    <AppProviders store={createAppStore({ retries: 0 })}>
      <MemoryRouter initialEntries={['/patients']} future={ROUTER_FUTURE}>
        <Routes>
          <Route path="/patients" element={<Patients />} />
          <Route path="/patients/:id" element={<Stub name="Record" />} />
          <Route path="/patients/:patientId/screen" element={<Stub name="Workspace" />} />
        </Routes>
      </MemoryRouter>
    </AppProviders>,
  );
}

async function rows() {
  const table = await screen.findByRole('table');
  await within(table).findByRole('link', { name: 'BABY-001' });
  return within(table).getAllByRole('row').slice(1);
}

describe('babies registry', () => {
  it('lists the seeded babies, most recently screened first, with counts and the latest result', async () => {
    renderRegistry();
    expect(await screen.findByRole('heading', { level: 1, name: 'Babies' })).toBeInTheDocument();
    expect(document.title).toBe('Babies · RetinaCare');
    const [b2, b1, b3] = await rows();

    expect(within(b2).getByRole('link', { name: 'BABY-002' })).toHaveAttribute('href', '/patients/p-2');
    expect(within(b1).getByRole('link', { name: 'BABY-001' })).toHaveAttribute('href', '/patients/p-1');
    expect(within(b3).getByRole('link', { name: 'BABY-003' })).toHaveAttribute('href', '/patients/p-3');

    // BABY-001: 3 sessions, 6 photos, GA 27 weeks, 900 g, a decision badge (from the API) on the latest session.
    const cells = within(b1).getAllByRole('cell');
    expect(cells.map((c) => c.textContent)).toEqual(expect.arrayContaining(['27 weeks', '900 g', '3', '6', '29 Sep 2026']));
    expect(b1.querySelector('td [data-decision]')).not.toBeNull();
    expect(within(b1).getAllByTestId('demo-tag').length).toBeGreaterThan(0);

    // BABY-003 was never screened.
    expect(within(b3).getAllByText('Not screened yet').length).toBeGreaterThan(0);
    expect(within(b3).getByText('—')).toBeInTheDocument();
    expect(within(b3).getByRole('link', { name: 'New screening for BABY-003' })).toHaveAttribute('href', '/patients/p-3/screen');
    expect(within(b3).getByRole('link', { name: 'Open record of BABY-003' })).toHaveAttribute('href', '/patients/p-3');
    expect(screen.getByTestId('registry-count')).toHaveTextContent('3 babies');
    expect(screen.getByTestId('disclaimer')).toBeInTheDocument();
  });

  it('searches by baby code on the server and offers to clear a search with no match', async () => {
    const user = userEvent.setup();
    renderRegistry();
    await rows();
    await user.type(screen.getByLabelText('Search by baby code'), '003');
    expect(await screen.findByText('1 match')).toBeInTheDocument();
    const table = screen.getByRole('table');
    expect(within(table).getByRole('link', { name: 'BABY-003' })).toBeInTheDocument();
    expect(within(table).queryByRole('link', { name: 'BABY-001' })).not.toBeInTheDocument();

    await user.clear(screen.getByLabelText('Search by baby code'));
    await user.type(screen.getByLabelText('Search by baby code'), 'ZZZ');
    expect(await screen.findByText('No baby matches “ZZZ”')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Clear search' }));
    expect(screen.getByLabelText('Search by baby code')).toHaveValue('');
    expect(await screen.findByText('3 babies')).toBeInTheDocument();
  });

  it('says when no baby is registered yet and offers to register one', async () => {
    useRoute('GET', '/api/patients', () => jsonResponse({ patients: [] }));
    renderRegistry();
    expect(await screen.findByText('No babies registered yet')).toBeInTheDocument();
    expect(screen.getAllByRole('button', { name: 'Register baby' })).toHaveLength(2);
  });

  it('shows an error with a retry when the list cannot load', async () => {
    useRoute('GET', '/api/patients', () => new Response('nope', { status: 500 }));
    renderRegistry();
    const alert = await screen.findByRole('alert');
    expect(alert).toHaveTextContent('Could not load the babies');
    expect(within(alert).getByRole('button', { name: 'Try again' })).toBeInTheDocument();
  });

  it('register dialog: checks the form, then registers the baby and opens the new record', async () => {
    const user = userEvent.setup();
    renderRegistry();
    await rows();
    await user.click(screen.getByRole('button', { name: 'Register baby' }));
    const dialog = await screen.findByRole('dialog', { name: 'Register baby' });
    const code = within(dialog).getByLabelText('Baby code');
    expect(code).toHaveFocus();
    expect(code).toHaveAccessibleDescription('The code used on the NICU chart; no names');

    await user.type(within(dialog).getByLabelText(/Gestational age at birth/), '80');
    await user.click(within(dialog).getByRole('button', { name: 'Register baby' }));
    expect(code).toHaveAttribute('aria-invalid', 'true');
    expect(within(dialog).getByText('Enter a baby code.')).toBeInTheDocument();
    expect(within(dialog).getByText('Enter a value between 20 and 44 weeks.')).toBeInTheDocument();
    expect(code).toHaveFocus();

    await user.type(code, 'NICU-77');
    const ga = within(dialog).getByLabelText(/Gestational age at birth/);
    await user.clear(ga);
    await user.type(ga, '28.5');
    await user.type(within(dialog).getByLabelText(/Birth weight/), '1010');
    await user.click(within(dialog).getByRole('button', { name: 'Register baby' }));
    expect(await screen.findByRole('heading', { level: 1, name: /^Record p-/ })).toBeInTheDocument();
    expect(screen.getByText('NICU-77 registered')).toBeInTheDocument();
  });

  it('register dialog: a duplicate code is shown next to the field and the dialog stays open', async () => {
    const user = userEvent.setup();
    renderRegistry();
    await rows();
    await user.click(screen.getByRole('button', { name: 'Register baby' }));
    const dialog = await screen.findByRole('dialog', { name: 'Register baby' });
    await user.type(within(dialog).getByLabelText('Baby code'), 'baby-001');
    await user.click(within(dialog).getByRole('button', { name: 'Register baby' }));
    expect(await within(dialog).findByText(/already exists/)).toBeInTheDocument();
    expect(within(dialog).getByLabelText('Baby code')).toHaveAttribute('aria-invalid', 'true');
    expect(screen.getByRole('heading', { level: 1, name: 'Babies' })).toBeInTheDocument();

    await user.click(within(dialog).getByRole('button', { name: 'Cancel' }));
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
  });
});
