import { useId, useState } from 'react';
import { Link, Navigate, useNavigate, useSearchParams } from 'react-router-dom';
import { useHealth, useLogin, useMe } from '../api/hooks';
import { MOCK_API } from '../api/client';
import { Button } from '../components/Button';
import { LogIn } from '../components/Icons';
import { Callout, Disclaimer, PageHeader } from '../components/ui';
import { safeNext } from '../lib/nav';
import '../styles/forms.css';

/** Sign in: a centred card in the signed-out layout (the shell shows the RetinaCare brand above it). */
export default function SignIn() {
  const [params] = useSearchParams();
  const navigate = useNavigate();
  const me = useMe();
  const login = useLogin();
  const health = useHealth();
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [touched, setTouched] = useState(false);
  const emailId = useId();
  const passwordId = useId();
  const errorId = useId();
  const next = safeNext(params.get('next'));

  if (me.data) return <Navigate to={next} replace />;

  const missing = touched && (!email.trim() || !password);

  const onSubmit = (e) => {
    e.preventDefault();
    setTouched(true);
    if (!email.trim() || !password) return;
    login.mutate({ email: email.trim(), password }, { onSuccess: () => navigate(next, { replace: true }) });
  };

  const errorMessage = login.isError
    ? login.error instanceof Error
      ? login.error.message
      : 'Sign in failed.'
    : missing
      ? 'Enter your email and password.'
      : null;

  return (
    <div className="auth-page">
      <div className="auth-card">
        <PageHeader title="Sign in" subtitle="ROP screening and clinical review for NICU teams." />
        <form noValidate onSubmit={onSubmit} className="auth-form" aria-describedby={errorMessage ? errorId : undefined}>
          <div>
            <label htmlFor={emailId} className="field-label">
              Email
            </label>
            <input
              id={emailId}
              name="email"
              type="email"
              autoComplete="username"
              inputMode="email"
              required
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              className="field-input"
              aria-invalid={touched && !email.trim() ? true : undefined}
            />
          </div>
          <div>
            <label htmlFor={passwordId} className="field-label">
              Password
            </label>
            <input
              id={passwordId}
              name="password"
              type="password"
              autoComplete="current-password"
              required
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              className="field-input"
              aria-invalid={touched && !password ? true : undefined}
            />
          </div>
          <div aria-live="assertive" id={errorId}>
            {errorMessage && (
              <Callout status="danger" title="Could not sign in">
                {errorMessage}
              </Callout>
            )}
          </div>
          <Button type="submit" size="lg" block loading={login.isPending} icon={<LogIn className="icon" />}>
            Sign in
          </Button>
          {MOCK_API && (
            <p className="auth-note">
              Demo build with a mock server: use the demo account <span className="emphasis">worker@demo.local</span> /{' '}
              <span className="emphasis">Demo#2026</span>.
            </p>
          )}
        </form>
        {health.data?.signupEnabled !== false && (
          <p className="auth-switch">
            New here?{' '}
            <Link to={next === '/' ? '/signup' : `/signup?next=${encodeURIComponent(next)}`} className="link link-touch">
              Create an account
            </Link>
          </p>
        )}
      </div>
      <Disclaimer />
    </div>
  );
}
