import { describe, expect, it, vi } from 'vitest';
import { act, fireEvent, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { renderApp } from '../test/render';
import { jsonResponse, session, useRoute } from '../test/mockApi';
import { seedMockDb } from '../mocks/db';
import { createMockApi, memorySession } from '../mocks/mockApi';

// jsdom has no canvas: send the chosen file unchanged.
vi.mock('../lib/resizeImage', async (importOriginal) => {
  const actual = await importOriginal();
  return { ...actual, resizeOrOriginal: vi.fn(async (file) => file) };
});

function jpeg(name, size = 2048) {
  return new File([new Uint8Array(size)], name, { type: 'image/jpeg' });
}

function chooseFiles(files) {
  fireEvent.change(screen.getByTestId('photo-input'), { target: { files } });
}

const queueItems = () => within(screen.getByTestId('image-queue')).getAllByTestId('queue-item');

async function openNewSession() {
  session.setSignedIn(true);
  renderApp('/patients/p-3/screen');
  expect(await screen.findByRole('heading', { level: 1, name: 'Screening · BABY-003' })).toBeInTheDocument();
}

async function runFirstPhoto(user, name = 'a.jpg') {
  chooseFiles([jpeg(name)]);
  await user.click(await screen.findByTestId('run-screening'));
  await screen.findByTestId('saved-photo');
}

describe('screening workspace: new session', () => {
  it('runs the first photo, saves it and marks the queue item Completed', async () => {
    const user = userEvent.setup();
    await openNewSession();
    expect(screen.getByTestId('photo-dropzone')).toBeInTheDocument();
    expect(screen.queryByTestId('saved-photo')).not.toBeInTheDocument();

    chooseFiles([jpeg('a.jpg')]);
    expect(queueItems()).toHaveLength(1);
    expect(queueItems()[0]).toHaveTextContent('Ready to run');
    expect(screen.getByTestId('photo-counter')).toHaveTextContent('1 of 12 photos');

    await user.click(screen.getByTestId('run-screening'));
    const saved = await screen.findByTestId('saved-photo');
    expect(within(saved).getByTestId('decision-badge')).toBeInTheDocument();
    expect(within(saved).getByTestId('selected-photo-name')).toHaveTextContent('a.jpg');
    expect(within(saved).getByTestId('disclaimer')).toBeInTheDocument();
    expect(queueItems()[0]).toHaveAttribute('data-state', 'completed');
    expect(queueItems()[0]).toHaveTextContent('Completed');
    // The session now exists on the server: report link and summary appear, the baby context stays.
    expect(screen.getByRole('link', { name: 'View report' }).getAttribute('href')).toMatch(/^\/screenings\/[^/]+\/report$/);
    expect(screen.getByTestId('session-summary')).toHaveTextContent('from 1 photo');
    expect(screen.getByRole('heading', { level: 1, name: 'Screening · BABY-003' })).toBeInTheDocument();
    expect(screen.getByTestId('workspace-announcer')).toHaveTextContent(/^Photo 1 analysed: /);
  });

  it('adds a second photo in the same session; each photo keeps its own result', async () => {
    const user = userEvent.setup();
    await openNewSession();
    await runFirstPhoto(user, 'a.jpg');

    await user.click(screen.getAllByTestId('add-another-image')[0]);
    chooseFiles([jpeg('b.jpg', 4096)]);
    expect(queueItems()).toHaveLength(2);
    expect(screen.getByTestId('selected-photo-name')).toHaveTextContent('b.jpg');
    await user.click(screen.getByTestId('run-screening'));
    await waitFor(() => expect(queueItems().every((li) => li.dataset.state === 'completed')).toBe(true));
    expect(screen.getByTestId('photo-counter')).toHaveTextContent('2 of 12 photos');
    expect(screen.getByTestId('session-summary')).toHaveTextContent('most urgent of 2 photos');

    const decisionOf = (li) => li.querySelector('[data-decision]')?.getAttribute('data-decision');
    for (const [i, name] of [
      [0, 'a.jpg'],
      [1, 'b.jpg'],
      [0, 'a.jpg'],
    ]) {
      const li = queueItems()[i];
      await user.click(within(li).getByRole('button'));
      expect(within(li).getByRole('button')).toHaveAttribute('aria-current', 'true');
      const saved = screen.getByTestId('saved-photo');
      expect(within(saved).getByTestId('selected-photo-name')).toHaveTextContent(name);
      expect(within(saved).getByTestId('image-result')).toHaveAttribute('aria-label', `Photo ${i + 1}, Eye not recorded`);
      expect(within(saved).getByTestId('decision-badge')).toHaveAttribute('data-decision', decisionOf(li));
    }
  });

  it('rejects files that are not JPEG or PNG with a message naming the file', async () => {
    await openNewSession();
    chooseFiles([new File(['hello'], 'notes.txt', { type: 'text/plain' }), jpeg('ok.jpg')]);
    expect(screen.getByTestId('file-messages')).toHaveTextContent('notes.txt: not added. Only JPEG or PNG photos can be used.');
    expect(queueItems()).toHaveLength(1);
    expect(queueItems()[0]).toHaveTextContent('ok.jpg');
  });

  it('sends one request even when Run screening is clicked twice', async () => {
    let creates = 0;
    const shadow = createMockApi({ db: seedMockDb(), session: memorySession(true) });
    useRoute('POST', '/api/screenings', ({ url, init }) => {
      creates += 1;
      return shadow.fetch(url.toString(), init);
    });
    await openNewSession();
    chooseFiles([jpeg('a.jpg')]);
    const run = screen.getByTestId('run-screening');
    act(() => {
      run.click();
      run.click();
    });
    await screen.findByTestId('saved-photo');
    expect(creates).toBe(1);
    expect(queueItems()).toHaveLength(1);
  });

  it('checks the optional visit details before the first photo is sent', async () => {
    const user = userEvent.setup();
    await openNewSession();
    chooseFiles([jpeg('a.jpg')]);
    await user.click(screen.getByRole('button', { name: /Visit details \(optional\)/ }));
    await user.type(screen.getByLabelText(/PMA today \(weeks\)/), '12');
    await user.click(screen.getByTestId('run-screening'));
    expect(await screen.findByText('Enter a value between 24 and 70 weeks.')).toBeInTheDocument();
    expect(queueItems()[0]).toHaveAttribute('data-state', 'pending');
    expect(screen.queryByTestId('saved-photo')).not.toBeInTheDocument();

    await user.clear(screen.getByLabelText(/PMA today \(weeks\)/));
    await user.type(screen.getByLabelText(/PMA today \(weeks\)/), '34');
    await user.click(screen.getByTestId('run-screening'));
    await screen.findByTestId('saved-photo');
    // Visit details now belong to the saved session and are shown read-only.
    expect(screen.queryByLabelText(/PMA today \(weeks\)/)).not.toBeInTheDocument();
    expect(screen.getByTestId('session-summary').closest('section')).toHaveTextContent('34 weeks');
  });

  it('Finish screening asks about unsaved photos, then returns to the baby with a toast', async () => {
    const user = userEvent.setup();
    await openNewSession();
    await runFirstPhoto(user, 'a.jpg');
    chooseFiles([jpeg('later.jpg')]);
    await user.click(screen.getAllByRole('button', { name: 'Finish screening' })[0]);
    const dialog = screen.getByRole('dialog', { hidden: true, name: 'Finish without the unsaved photos?' });
    expect(dialog).toHaveTextContent('1 photo on this device has not been run and will not be saved.');
    await user.click(within(dialog).getByRole('button', { name: 'Finish screening', hidden: true }));
    expect(await screen.findByText('Screening saved: 1 photo')).toBeInTheDocument();
    await waitFor(() => expect(screen.queryByTestId('image-queue')).not.toBeInTheDocument());
  });

  it('runs every waiting photo in order with Run all', async () => {
    const user = userEvent.setup();
    await openNewSession();
    chooseFiles([jpeg('one.jpg', 1000), jpeg('two.jpg', 2000), jpeg('three.jpg', 3000)]);
    await user.click(screen.getByRole('button', { name: 'Run all (3)' }));
    await waitFor(() => expect(queueItems().every((li) => li.dataset.state === 'completed')).toBe(true), { timeout: 8000 });
    expect(queueItems().map((li) => li.textContent)).toEqual([
      expect.stringContaining('1. one.jpg'),
      expect.stringContaining('2. two.jpg'),
      expect.stringContaining('3. three.jpg'),
    ]);
  });
});

describe('screening workspace: saved session', () => {
  it('shows the saved photos of /screenings/s-1 without sending any analysis request', async () => {
    const posts = [];
    const record = (label) => () => {
      posts.push(label);
      return jsonResponse({ error: { code: 'TEST', message: 'unexpected' } }, 500);
    };
    useRoute('POST', '/api/screenings', record('create'));
    useRoute('POST', '/api/screenings/:id/images', record('add'));
    session.setSignedIn(true);
    renderApp('/screenings/s-1');
    expect(await screen.findByRole('heading', { level: 1, name: 'Screening · BABY-001' })).toBeInTheDocument();
    expect(queueItems()).toHaveLength(2);
    queueItems().forEach((li) => expect(li).toHaveAttribute('data-state', 'completed'));
    expect(within(screen.getByTestId('saved-photo')).getByTestId('decision-badge')).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'View report' })).toHaveAttribute('href', '/screenings/s-1/report');
    expect(screen.getByRole('link', { name: 'Open record' })).toHaveAttribute('href', '/patients/p-1');
    expect(screen.getAllByTestId('disclaimer').length).toBeGreaterThan(0);
    expect(posts).toEqual([]);
  });

  it('keeps a failed photo with the API message and Retry saves it', async () => {
    const user = userEvent.setup();
    // The first add fails; the retry is answered by a second mock seeded with the same data (s-4 has one photo).
    const shadow = createMockApi({ db: seedMockDb(), session: memorySession(true) });
    let calls = 0;
    useRoute('POST', '/api/screenings/:id/images', ({ url, init }) => {
      calls += 1;
      if (calls === 1) {
        return jsonResponse({ error: { code: 'ML_UNAVAILABLE', message: 'The analysis service is not responding.' } }, 503);
      }
      return shadow.fetch(url.toString(), init);
    });
    session.setSignedIn(true);
    renderApp('/screenings/s-4');
    expect(await screen.findByRole('heading', { level: 1, name: 'Screening · BABY-002' })).toBeInTheDocument();
    expect(queueItems()).toHaveLength(1);

    chooseFiles([jpeg('second.jpg')]);
    await user.click(screen.getByTestId('run-screening'));
    expect(await screen.findByTestId('photo-error')).toHaveTextContent('The analysis service is not responding.');
    expect(queueItems()[1]).toHaveAttribute('data-state', 'failed');
    expect(queueItems()[1]).toHaveTextContent('Failed');
    // The saved photo is untouched and still selectable.
    expect(queueItems()[0]).toHaveAttribute('data-state', 'completed');

    await user.click(screen.getByRole('button', { name: 'Retry' }));
    const saved = await screen.findByTestId('saved-photo');
    expect(within(saved).getByTestId('selected-photo-name')).toHaveTextContent('second.jpg');
    expect(calls).toBe(2);
    expect(queueItems()).toHaveLength(2);
    queueItems().forEach((li) => expect(li).toHaveAttribute('data-state', 'completed'));
  });

  it('retakes an unreadable photo and shows the new one in the same slot', async () => {
    const user = userEvent.setup();
    await openNewSession();
    await runFirstPhoto(user, 'blurry.jpg');
    const saved = screen.getByTestId('saved-photo');
    expect(within(saved).getByTestId('decision-badge')).toHaveAttribute('data-decision', 'RETAKE');

    fireEvent.change(within(saved).getByTestId('retake-input'), { target: { files: [jpeg('clear.jpg')] } });
    await waitFor(() => expect(screen.getByTestId('selected-photo-name')).toHaveTextContent('clear.jpg'));
    expect(screen.getByTestId('decision-badge')).not.toHaveAttribute('data-decision', 'RETAKE');
    expect(queueItems()).toHaveLength(1);
    expect(queueItems()[0]).toHaveTextContent('clear.jpg');
  });
});

describe('screening workspace: leaving with unsaved photos', () => {
  it('asks before an in-app link drops photos that were not run; staying keeps them, leaving navigates', async () => {
    const user = userEvent.setup();
    await openNewSession();
    chooseFiles([jpeg('pending.jpg')]);
    expect(queueItems()).toHaveLength(1);

    const nav = screen.getByRole('navigation', { name: 'Main' });
    await user.click(within(nav).getByRole('link', { name: 'Dashboard' }));
    const dialog = screen.getByRole('dialog', { hidden: true, name: 'Leave without the unsaved photos?' });
    expect(dialog).toHaveAttribute('open');
    await user.click(within(dialog).getByRole('button', { name: 'Stay on this screening', hidden: true }));
    expect(screen.getByRole('heading', { level: 1, name: 'Screening · BABY-003' })).toBeInTheDocument();
    expect(queueItems()).toHaveLength(1);

    await user.click(within(nav).getByRole('link', { name: 'Dashboard' }));
    await user.click(within(dialog).getByRole('button', { name: 'Leave', hidden: true }));
    expect(await screen.findByRole('heading', { level: 1, name: 'Dashboard' })).toBeInTheDocument();
  });
});
