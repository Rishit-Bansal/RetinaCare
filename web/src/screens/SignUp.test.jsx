import { describe, expect, it } from 'vitest';
import { screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { renderApp } from '../test/render';
import { jsonResponse, useRoute } from '../test/mockApi';
import { signUpErrors } from './SignUp';

async function fill(user, { name = 'Rishit Bansal', email = 'rishit@example.org', password = 'longenough1', confirm = password } = {}) {
  await user.type(screen.getByLabelText('Name'), name);
  await user.type(screen.getByLabelText('Email'), email);
  await user.type(screen.getByLabelText('Password'), password);
  await user.type(screen.getByLabelText('Confirm password'), confirm);
}

describe('create account', () => {
  it('sign-in links to sign-up and back', async () => {
    const user = userEvent.setup();
    renderApp('/signin');
    await screen.findByRole('heading', { level: 1, name: 'Sign in' });
    await user.click(screen.getByRole('link', { name: 'Create an account' }));
    expect(await screen.findByRole('heading', { level: 1, name: 'Create account' })).toBeInTheDocument();
    await user.click(screen.getByRole('link', { name: 'Sign in' }));
    expect(await screen.findByRole('heading', { level: 1, name: 'Sign in' })).toBeInTheDocument();
  });

  it('creates an account, signs in and lands on Home greeting the new user', async () => {
    const user = userEvent.setup();
    renderApp('/signup');
    await screen.findByRole('heading', { level: 1, name: 'Create account' });
    await fill(user);
    await user.click(screen.getByRole('button', { name: 'Create account' }));
    expect(await screen.findByRole('heading', { level: 1, name: 'Hello, Rishit' })).toBeInTheDocument();
  });

  it('checks the form before sending and links each message to its field', async () => {
    const user = userEvent.setup();
    renderApp('/signup');
    await screen.findByRole('heading', { level: 1, name: 'Create account' });
    await fill(user, { name: ' ', email: 'nope', password: 'short' });
    await user.click(screen.getByRole('button', { name: 'Create account' }));
    expect(screen.getByLabelText('Name')).toHaveAccessibleDescription('Enter your name.');
    expect(screen.getByLabelText('Email')).toHaveAttribute('aria-invalid', 'true');
    expect(screen.getByText('Use at least 8 characters.')).toBeInTheDocument();
    expect(screen.queryByRole('heading', { level: 1, name: /Hello/ })).not.toBeInTheDocument();
  });

  it('says when the e-mail already has an account and links to sign in', async () => {
    const user = userEvent.setup();
    renderApp('/signup');
    await screen.findByRole('heading', { level: 1, name: 'Create account' });
    await fill(user, { email: 'worker@demo.local' });
    await user.click(screen.getByRole('button', { name: 'Create account' }));
    const alert = await screen.findByText(/already exists/);
    expect(within(alert.closest('[role]') ?? alert.parentElement).getByRole('link', { name: 'Go to sign in' })).toHaveAttribute('href', '/signin');
  });

  it('hides sign-up when the API has it turned off', async () => {
    useRoute('GET', '/api/health', () => jsonResponse({ status: 'ok', mode: 'stub', signupEnabled: false }));
    renderApp('/signup');
    expect(await screen.findByText('Sign-up is turned off')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Create account' })).not.toBeInTheDocument();
  });

  it('signUpErrors: password confirmation and e-mail format', () => {
    expect(signUpErrors({ name: 'A', email: 'a@b.org', password: 'longenough1', confirm: 'different1' })).toEqual({
      confirm: 'The passwords do not match.',
    });
    expect(signUpErrors({ name: 'A', email: 'a@b', password: 'longenough1', confirm: 'longenough1' }).email).toBe('Enter a valid email address.');
    expect(signUpErrors({ name: 'A', email: 'a@b.org', password: 'longenough1', confirm: 'longenough1' })).toEqual({});
  });
});
