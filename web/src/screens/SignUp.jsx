import { useState } from 'react';
import { Link, Navigate, useNavigate, useSearchParams } from 'react-router-dom';
import { useHealth, useMe, useRegister } from '../api/hooks';
import { Button } from '../components/Button';
import { Field } from '../components/Field';
import { UserPlus } from '../components/Icons';
import { Callout, Disclaimer, PageHeader } from '../components/ui';
import { safeNext } from '../lib/nav';
import '../styles/forms.css';

export const PASSWORD_MIN = 8;
const EMAIL = /^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/;

/** Client-side checks (the API checks again); one message per field. */
export function signUpErrors({ name, email, password, confirm }) {
  const errors = {};
  if (!name.trim()) errors.name = 'Enter your name.';
  if (!email.trim()) errors.email = 'Enter your email.';
  else if (!EMAIL.test(email.trim())) errors.email = 'Enter a valid email address.';
  if (password.length < PASSWORD_MIN) errors.password = `Use at least ${PASSWORD_MIN} characters.`;
  if (!errors.password && confirm !== password) errors.confirm = 'The passwords do not match.';
  return errors;
}

/**
 * Create account: new accounts are health workers (specialist and admin accounts are made by an administrator).
 * After sign-up the user lands on `next` (the Dashboard at "/" by default).
 */
export default function SignUp() {
  const [params] = useSearchParams();
  const navigate = useNavigate();
  const me = useMe();
  const health = useHealth();
  const register = useRegister();
  const [form, setForm] = useState({ name: '', email: '', password: '', confirm: '' });
  const [touched, setTouched] = useState(false);
  const next = safeNext(params.get('next'));
  const signInPath = next === '/' ? '/signin' : `/signin?next=${encodeURIComponent(next)}`;

  if (me.data) return <Navigate to={next} replace />;

  const errors = touched ? signUpErrors(form) : {};
  // Field problems reported by the API (e.g. a rule the browser check does not cover) are shown on the field too.
  const serverDetails = register.isError && Array.isArray(register.error?.details) ? register.error.details : [];
  const serverField = (path) => serverDetails.find((d) => d.path === path)?.message;
  const set = (key) => (e) => setForm((f) => ({ ...f, [key]: e.target.value }));

  const onSubmit = (e) => {
    e.preventDefault();
    setTouched(true);
    if (Object.keys(signUpErrors(form)).length) return;
    register.mutate(
      { name: form.name.trim(), email: form.email.trim(), password: form.password },
      { onSuccess: () => navigate(next, { replace: true }) },
    );
  };

  const disabled = health.data?.signupEnabled === false;
  const emailTaken = register.isError && register.error?.code === 'EMAIL_TAKEN';

  return (
    <div className="auth-page">
      <div className="auth-card">
        <PageHeader title="Create account" subtitle="For NICU staff who screen babies for ROP." />
        {disabled ? (
          <Callout status="warn" title="Sign-up is turned off">
            Ask an administrator for an account, then <Link to={signInPath} className="link">sign in</Link>.
          </Callout>
        ) : (
          <form noValidate onSubmit={onSubmit} className="auth-form">
            <Field label="Name" error={errors.name ?? serverField('name')}>
              <input name="name" autoComplete="name" required className="field-input" value={form.name} onChange={set('name')} />
            </Field>
            <Field label="Email" error={errors.email ?? serverField('email')}>
              <input
                name="email"
                type="email"
                autoComplete="username"
                inputMode="email"
                required
                className="field-input"
                value={form.email}
                onChange={set('email')}
              />
            </Field>
            <Field label="Password" hint={`At least ${PASSWORD_MIN} characters.`} error={errors.password ?? serverField('password')}>
              <input
                name="password"
                type="password"
                autoComplete="new-password"
                required
                minLength={PASSWORD_MIN}
                className="field-input"
                value={form.password}
                onChange={set('password')}
              />
            </Field>
            <Field label="Confirm password" error={errors.confirm}>
              <input
                name="confirm"
                type="password"
                autoComplete="new-password"
                required
                className="field-input"
                value={form.confirm}
                onChange={set('confirm')}
              />
            </Field>
            <div aria-live="assertive">
              {register.isError && !serverDetails.length && (
                <Callout status="danger" title="Could not create the account">
                  {register.error instanceof Error ? register.error.message : 'Sign-up failed.'}
                  {emailTaken && (
                    <>
                      {' '}
                      <Link to={signInPath} className="link">
                        Go to sign in
                      </Link>
                    </>
                  )}
                </Callout>
              )}
            </div>
            <Button type="submit" size="lg" block loading={register.isPending} icon={<UserPlus className="icon" />}>
              Create account
            </Button>
            <p className="auth-note">
              New accounts get the health-worker role; specialist and admin accounts are set up by an administrator.
            </p>
          </form>
        )}
        <p className="auth-switch">
          Already have an account?{' '}
          <Link to={signInPath} className="link link-touch">
            Sign in
          </Link>
        </p>
      </div>
      <Disclaimer />
    </div>
  );
}
