import { Suspense, useLayoutEffect, useRef } from 'react';
import { Link, NavLink, Outlet, useLocation, useNavigate } from 'react-router-dom';
import { useHealth, useLogout, useMe } from '../api/hooks';
import { DISCLAIMER } from '../api/constants';
import { MOCK_API } from '../api/client';
import { useDemoSignal } from '../lib/demoStore';
import { PageSkeleton } from '../components/ui';
import { AlertTriangle, Home, Info, LogOut, Settings } from '../components/Icons';
import { markRouteChange } from './routeFocus';

const NAV = [
  { to: '/', label: 'Home', short: 'Home', icon: Home, end: true },
  { to: '/about', label: 'About the model', short: 'About', icon: Info },
  { to: '/settings', label: 'Settings', short: 'Settings', icon: Settings },
];

/** "Demo mode — not trained": shown whenever the backend reports stub models or demo mode. */
export function DemoBanner() {
  return (
    <div className="demo-banner tone-warn" data-testid="demo-banner">
      <div className="container demo-banner-inner">
        <AlertTriangle className="icon tone-icon" strokeWidth={2.5} />
        <p>
          <strong>Demo mode — not trained.</strong> <span>Results come from placeholder models and must not be used for care.</span>
        </p>
      </div>
    </div>
  );
}

function BrandMark() {
  return (
    <svg viewBox="0 0 64 64" className="brand-mark" aria-hidden="true" focusable="false">
      <rect width="64" height="64" rx="14" className="brand-mark-bg" />
      <circle cx="32" cy="32" r="17" fill="none" className="brand-mark-ring" strokeWidth="5" />
      <circle cx="32" cy="32" r="6" className="brand-mark-dot" />
    </svg>
  );
}

const navClass = ({ isActive }) => `nav-link${isActive ? ' is-active' : ''}`;
const bottomNavClass = ({ isActive }) => `bottom-nav-link${isActive ? ' is-active' : ''}`;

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
    <div className={`app${user ? ' is-signed-in' : ''}`}>
      <a href="#main" className="skip-link">
        Skip to main content
      </a>
      {demo && <DemoBanner />}
      <header className="app-header">
        <div className="container app-header-inner">
          <Link to={user ? '/' : '/signin'} className="brand">
            <BrandMark />
            <span>ROP Screening</span>
          </Link>
          {user && (
            <div className="app-header-actions">
              <nav aria-label="Main" className="header-nav">
                <ul>
                  {NAV.map((item) => (
                    <li key={item.to}>
                      <NavLink to={item.to} end={item.end} className={navClass}>
                        <item.icon className="icon" />
                        {item.label}
                      </NavLink>
                    </li>
                  ))}
                </ul>
              </nav>
              <button type="button" onClick={signOut} className="signout">
                <LogOut className="icon" />
                <span className="signout-label">Sign out</span>
              </button>
            </div>
          )}
        </div>
      </header>

      <main id="main" tabIndex={-1} className="container app-main">
        <Suspense fallback={<PageSkeleton />}>
          <Outlet />
        </Suspense>
      </main>

      <footer className="app-footer">
        <div className="container app-footer-inner">
          <p className="app-footer-disclaimer" data-testid="footer-disclaimer">
            {DISCLAIMER}
          </p>
          <p className="muted">
            Model:{' '}
            {modelVersion ? (
              <span className="app-footer-model">{modelVersion === 'STUB' ? 'STUB (demo, not trained)' : modelVersion}</span>
            ) : (
              'unknown'
            )}
            {MOCK_API && ' · mock API'}
          </p>
        </div>
      </footer>

      {user && (
        <nav aria-label="Main" className="bottom-nav">
          <ul>
            {NAV.map((item) => (
              <li key={item.to}>
                <NavLink to={item.to} end={item.end} className={bottomNavClass}>
                  <item.icon className="icon-md" />
                  <span>{item.short}</span>
                </NavLink>
              </li>
            ))}
          </ul>
        </nav>
      )}
    </div>
  );
}
