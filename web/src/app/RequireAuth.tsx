import { Navigate, Outlet, useLocation } from 'react-router-dom';
import { useMe } from '../api/queries';
import { ErrorState, PageSkeleton } from '../components/ui';

/** Guards signed-in routes: redirects to /signin?next=… when there is no session (GET /api/me → 401). */
export function RequireAuth() {
  const location = useLocation();
  const me = useMe();

  if (me.isPending) return <PageSkeleton label="Checking your session" />;
  if (me.isError) return <ErrorState title="We could not check your session" error={me.error} onRetry={() => void me.refetch()} />;
  if (!me.data) {
    const next = `${location.pathname}${location.search}`;
    return <Navigate to={next === '/' ? '/signin' : `/signin?next=${encodeURIComponent(next)}`} replace />;
  }
  return <Outlet />;
}
