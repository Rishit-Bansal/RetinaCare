import { Suspense, useLayoutEffect, useRef } from 'react';
import { NavLink, Outlet, useLocation, useNavigate, Link } from 'react-router-dom';
import { AlertTriangle, Home, Info, LogOut, Settings as SettingsIcon, type LucideIcon } from 'lucide-react';
import { useHealth, useLogout, useMe } from '../api/queries';
import { DISCLAIMER } from '../api/types';
import { MOCK_API } from '../api/client';
import { useDemoSignal } from '../lib/demoStore';
import { PageSkeleton } from '../components/ui';
import { markRouteChange } from './routeFocus';

interface NavItem {
  to: string;
  label: string;
  icon: LucideIcon;
  end?: boolean;
}

const NAV: NavItem[] = [
  { to: '/', label: 'Home', icon: Home, end: true },
  { to: '/about', label: 'About the model', icon: Info },
  { to: '/settings', label: 'Settings', icon: SettingsIcon },
];

/** "Demo mode — not trained": shown whenever the backend reports stub models or demo mode. */
export function DemoBanner() {
  return (
    <div className="border-b-2 border-warn bg-warn-soft" data-testid="demo-banner">
      <div className="mx-auto flex max-w-5xl items-start gap-2 px-4 py-2 text-sm text-ink sm:items-center">
        <AlertTriangle aria-hidden="true" className="mt-0.5 h-5 w-5 shrink-0 text-warn sm:mt-0" strokeWidth={2.5} />
        <p>
          <strong className="font-bold">Demo mode — not trained.</strong>{' '}
          <span>Results come from placeholder models and must not be used for care.</span>
        </p>
      </div>
    </div>
  );
}

function BrandMark() {
  return (
    <svg viewBox="0 0 64 64" className="h-8 w-8" aria-hidden="true" focusable="false">
      <rect width="64" height="64" rx="14" className="fill-primary" />
      <circle cx="32" cy="32" r="17" fill="none" className="stroke-on-primary" strokeWidth="5" />
      <circle cx="32" cy="32" r="6" className="fill-on-primary" />
    </svg>
  );
}

/**
 * App shell: skip link, header (compact on phones), desktop nav, phone bottom nav, demo banner, <main>, footer with
 * the disclaimer. Marks client-side navigations so the next page heading takes focus.
 */
export function AppShell() {
  const location = useLocation();
  const navigate = useNavigate();
  const me = useMe();
  const health = useHealth();
  const logout = useLogout();
  const demoSignal = useDemoSignal();
  const first = useRef(true);
  const user = me.data ?? null;
  // The global banner follows the analysis service's current mode (GET /api/health). Older results that were made
  // in demo mode keep their own per-result "Demo result" notice; the latched signal is only a fallback while the
  // health check is unavailable.
  const demo = MOCK_API || (health.data ? health.data.demoMode === true : demoSignal);

  // Layout effect: runs before the new page's (passive) heading effect in the same commit.
  useLayoutEffect(() => {
    if (first.current) {
      first.current = false;
      return;
    }
    markRouteChange();
  }, [location.pathname]);

  const signOut = () => {
    logout.mutate(undefined, { onSettled: () => navigate('/signin', { replace: true }) });
  };

  const modelVersion = health.data?.modelVersion;

  return (
    <div className="flex min-h-screen flex-col bg-bg text-ink">
      <a
        href="#main"
        className="sr-only z-50 rounded-lg bg-surface px-4 py-3 font-semibold text-ink shadow-lift focus:not-sr-only focus:fixed focus:left-4 focus:top-4"
      >
        Skip to main content
      </a>
      {demo && <DemoBanner />}
      <header className="border-b border-line bg-surface">
        <div className="mx-auto flex max-w-5xl items-center justify-between gap-4 px-4 py-2">
          <Link
            to={user ? '/' : '/signin'}
            className="inline-flex min-h-[2.75rem] items-center gap-3 rounded-lg font-bold text-ink"
          >
            <BrandMark />
            <span className="text-lg">ROP Screening</span>
          </Link>
          {user && (
            <div className="flex items-center gap-2">
              <nav aria-label="Main" className="hidden md:block">
                <ul className="flex items-center gap-1">
                  {NAV.map((item) => (
                    <li key={item.to}>
                      <NavLink
                        to={item.to}
                        end={item.end}
                        className={({ isActive }) =>
                          `inline-flex min-h-[2.75rem] items-center gap-2 rounded-lg px-3 font-medium ${
                            isActive ? 'bg-primary-soft text-ink' : 'text-muted hover:bg-surface-2 hover:text-ink'
                          }`
                        }
                      >
                        <item.icon aria-hidden="true" className="h-5 w-5" />
                        {item.label}
                      </NavLink>
                    </li>
                  ))}
                </ul>
              </nav>
              <button
                type="button"
                onClick={signOut}
                className="inline-flex min-h-[2.75rem] min-w-[2.75rem] items-center justify-center gap-2 rounded-lg px-3 font-medium text-muted hover:bg-surface-2 hover:text-ink"
              >
                <LogOut aria-hidden="true" className="h-5 w-5" />
                <span className="sr-only sm:not-sr-only">Sign out</span>
              </button>
            </div>
          )}
        </div>
      </header>

      <main id="main" tabIndex={-1} className={`mx-auto w-full max-w-5xl flex-1 px-4 py-6 sm:py-8 ${user ? 'pb-28 md:pb-8' : ''}`}>
        <Suspense fallback={<PageSkeleton />}>
          <Outlet />
        </Suspense>
      </main>

      <footer className={`border-t border-line bg-surface ${user ? 'mb-[4.5rem] md:mb-0' : ''}`}>
        <div className="mx-auto flex max-w-5xl flex-col gap-1 px-4 py-4 text-sm sm:flex-row sm:items-center sm:justify-between">
          <p className="font-semibold text-ink" data-testid="footer-disclaimer">
            {DISCLAIMER}
          </p>
          <p className="text-muted">
            Model:{' '}
            {modelVersion ? (
              <span className="font-medium text-ink">{modelVersion === 'STUB' ? 'STUB (demo, not trained)' : modelVersion}</span>
            ) : (
              'unknown'
            )}
            {MOCK_API && ' · mock API'}
          </p>
        </div>
      </footer>

      {user && (
        <nav
          aria-label="Main"
          className="fixed inset-x-0 bottom-0 z-40 border-t border-line bg-surface pb-[env(safe-area-inset-bottom)] md:hidden"
        >
          <ul className="grid grid-cols-3">
            {NAV.map((item) => (
              <li key={item.to}>
                <NavLink
                  to={item.to}
                  end={item.end}
                  className={({ isActive }) =>
                    `flex min-h-[3.5rem] flex-col items-center justify-center gap-0.5 px-2 text-xs font-semibold ${
                      isActive ? 'text-primary' : 'text-muted'
                    }`
                  }
                >
                  {({ isActive }) => (
                    <>
                      <item.icon aria-hidden="true" className="h-6 w-6" strokeWidth={isActive ? 2.5 : 2} />
                      <span>{item.label === 'About the model' ? 'About' : item.label}</span>
                    </>
                  )}
                </NavLink>
              </li>
            ))}
          </ul>
        </nav>
      )}
    </div>
  );
}
