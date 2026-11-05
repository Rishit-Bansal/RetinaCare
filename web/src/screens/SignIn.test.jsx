import { describe, expect, it } from 'vitest';
import { screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { renderApp } from '../test/render';
import { jsonResponse, useRoute } from '../test/mockApi';
import { seedMockDb } from '../mocks/db';
import { createMockApi, memorySession } from '../mocks/mockApi';

describe('continue as guest', () => {
  it('signs in with the guest account and lands on the Dashboard', async () => {
    const user = userEvent.setup();
    renderApp('/signin');
    await user.click(await screen.findByRole('button', { name: 'Continue as guest' }));
    expect(await screen.findByRole('heading', { level: 1, name: 'Dashboard' })).toBeInTheDocument();
    expect(screen.getAllByText('Guest').length).toBeGreaterThan(0);
  });

  it('is hidden when the API does not offer it', async () => {
    useRoute('GET', '/api/health', () => jsonResponse({ status: 'ok', mode: 'stub', guestEnabled: false }));
    renderApp('/signin');
    await screen.findByRole('heading', { level: 1, name: 'Sign in' });
    expect(screen.queryByRole('button', { name: 'Continue as guest' })).not.toBeInTheDocument();
  });

  it('clears the "enter your email and password" message when continuing as guest', async () => {
    const user = userEvent.setup();
    renderApp('/signin');
    await user.click(await screen.findByRole('button', { name: 'Sign in' }));
    expect(screen.getByText('Enter your email and password.')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Continue as guest' }));
    expect(screen.queryByText('Enter your email and password.')).not.toBeInTheDocument();
    expect(await screen.findByRole('heading', { level: 1, name: 'Dashboard' })).toBeInTheDocument();
  });

  it('mock build: a reload after continuing as guest stays signed in as the guest', async () => {
    const session = memorySession(false);
    const first = createMockApi({ db: seedMockDb(), session });
    expect((await first.fetch('/api/auth/guest', { method: 'POST', body: '{}' })).status).toBe(200);
    const reloaded = createMockApi({ db: seedMockDb(), session }); // a page reload builds a new mock API
    const me = await (await reloaded.fetch('/api/me', { method: 'GET' })).json();
    expect(me.user.name).toBe('Guest');
    session.setSignedIn(false);
    expect(session.userId()).toBeNull();
  });

  it('shows why when guest access is refused', async () => {
    const user = userEvent.setup();
    useRoute('POST', '/api/auth/guest', () =>
      jsonResponse({ error: { code: 'GUEST_DISABLED', message: 'Guest access is turned off. Sign in with an account.' } }, 403),
    );
    renderApp('/signin');
    await user.click(await screen.findByRole('button', { name: 'Continue as guest' }));
    expect(await screen.findByText('Guest access is turned off. Sign in with an account.')).toBeInTheDocument();
    expect(screen.getByRole('heading', { level: 1, name: 'Sign in' })).toBeInTheDocument();
  });
});
