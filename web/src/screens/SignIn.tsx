import { useId, useState, type FormEvent } from 'react';
import { Navigate, useNavigate, useSearchParams } from 'react-router-dom';
import { LogIn } from 'lucide-react';
import { useLogin, useMe } from '../api/queries';
import { MOCK_API } from '../api/client';
import { Button } from '../components/Button';
import { Callout, Disclaimer, PageHeading } from '../components/ui';
import { safeNext } from '../lib/nav';

/** Screen 1 — Sign in. */
export default function SignIn() {
  const [params] = useSearchParams();
  const navigate = useNavigate();
  const me = useMe();
  const login = useLogin();
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [touched, setTouched] = useState(false);
  const emailId = useId();
  const passwordId = useId();
  const errorId = useId();
  const next = safeNext(params.get('next'));

  if (me.data) return <Navigate to={next} replace />;

  const missing = touched && (!email.trim() || !password);

  const onSubmit = (e: FormEvent) => {
    e.preventDefault();
    setTouched(true);
    if (!email.trim() || !password) return;
    login.mutate(
      { email: email.trim(), password },
      { onSuccess: () => navigate(next, { replace: true }) },
    );
  };

  const errorMessage = login.isError
    ? login.error instanceof Error
      ? login.error.message
      : 'Sign in failed.'
    : missing
      ? 'Enter your email and password.'
      : null;

  return (
    <div className="mx-auto max-w-md space-y-6">
      <PageHeading title="Sign in" subtitle="ROP screening support for NICU teams.">
        Sign in
      </PageHeading>
      <form noValidate onSubmit={onSubmit} className="card space-y-4 p-6" aria-describedby={errorMessage ? errorId : undefined}>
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
        <Button type="submit" size="lg" block loading={login.isPending} icon={<LogIn aria-hidden="true" className="h-5 w-5" />}>
          Sign in
        </Button>
        {MOCK_API && (
          <p className="text-sm text-muted">
            Demo build with a mock server: use the demo account <span className="font-medium text-ink">worker@demo.local</span>{' '}
            / <span className="font-medium text-ink">Demo#2026</span>.
          </p>
        )}
      </form>
      <Disclaimer />
    </div>
  );
}
