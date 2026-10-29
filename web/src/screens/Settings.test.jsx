import { describe, expect, it } from 'vitest';
import { screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { renderApp } from '../test/render';
import { session } from '../test/mockApi';

describe('Settings and not-found pages', () => {
  it('settings: theme, text size and vibration controls keep their names and apply at once', async () => {
    session.setSignedIn(true);
    const user = userEvent.setup();
    renderApp('/settings');
    expect(await screen.findByRole('heading', { level: 1, name: 'Settings' })).toBeInTheDocument();
    expect(screen.getByRole('group', { name: 'Theme' })).toBeInTheDocument();
    for (const name of ['Light', 'Dark', 'System', 'Normal', 'Large', 'Extra large']) {
      expect(screen.getByRole('radio', { name })).toBeInTheDocument();
    }
    await user.click(screen.getByRole('radio', { name: 'Dark' }));
    await waitFor(() => expect(document.documentElement.dataset.theme).toBe('dark'));
    await user.click(screen.getByRole('radio', { name: 'Large' }));
    expect(document.documentElement.dataset.textSize).toBe('large');
    await user.click(screen.getByRole('radio', { name: 'System' }));
    expect(screen.getByRole('radio', { name: 'System' })).toBeChecked();
    expect(screen.getByRole('switch', { name: 'Vibrate on tap' })).not.toBeChecked();
  });

  it('unknown addresses show "Page not found" with a link to the dashboard', async () => {
    session.setSignedIn(true);
    renderApp('/no-such-page');
    expect(await screen.findByRole('heading', { level: 1, name: 'Page not found' })).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'Go to the dashboard' })).toHaveAttribute('href', '/');
  });
});
