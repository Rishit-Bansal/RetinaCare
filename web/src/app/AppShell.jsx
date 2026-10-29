import { Suspense, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { Link, Outlet, useLocation, useNavigate } from 'react-router-dom';
import { useHealth, useLogout, useMe } from '../api/hooks';
import { DISCLAIMER } from '../api/constants';
import { MOCK_API } from '../api/client';
import { useDemoSignal } from '../lib/demoStore';
import { NAV_ITEMS, sectionFor } from '../lib/nav';
import { Brand } from '../components/Brand';
import { PageSkeleton } from '../components/ui';
import { AlertTriangle, LogOut, Menu, X } from '../components/Icons';
import { markRouteChange } from './routeFocus';

/** "Demo mode — not trained": shown whenever the backend reports stub models or demo mode. */
export function DemoBanner() {
  return (
    <div className="demo-banner tone-warn" data-testid="demo-banner">
      <div className="demo-banner-inner">
        <AlertTriangle className="icon tone-icon" strokeWidth={2.5} />
        <p>
          <strong>Demo mode — not trained.</strong> <span>Results come from placeholder models and must not be used for care.</span>
        </p>
      </div>
    </div>
  );
}

const ROLE_LABEL = { WORKER: 'Health worker', SPECIALIST: 'Specialist', ADMIN: 'Administrator' };

function initials(name) {
  const parts = String(name ?? '').trim().split(/\s+/).filter(Boolean);
  return (parts[0]?.[0] ?? '?').toUpperCase() + (parts[1]?.[0] ?? '').toUpperCase();
}

/** The disclaimer and the analysis model in use, at the bottom of every page. */
function AppFooter({ modelVersion }) {
  return (
    <footer className="app-footer">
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
    </footer>
  );
}

/**
 * The sidebar item of the current section is marked (aria-current="page") also on detail pages, e.g. a baby's record
 * marks "Babies" and an opened screening marks "Screening history" (see sectionFor in lib/nav.js).
 *
 * Signed-in layout: persistent left sidebar from 1024 px (a drawer opened from the header below that), a compact
 * header with the current section and the account controls, the page, and a footer with the disclaimer.
 * Signed-out pages (sign in, create account) get a centred layout without navigation.
 * Client-side navigations are marked so the next page heading takes focus.
 */
export function AppShell() {
  const location = useLocation();
  const navigate = useNavigate();
  const me = useMe();
  const health = useHealth();
  const logout = useLogout();
  const demoSignal = useDemoSignal();
  const first = useRef(true);
  const menuButton = useRef(null);
  const closeButton = useRef(null);
  const column = useRef(null);
  const [drawerOpen, setDrawerOpen] = useState(false);
  /** Close the drawer and give focus back to the menu button (X, backdrop, Escape). */
  const closeDrawer = () => {
    setDrawerOpen(false);
    menuButton.current?.focus();
  };
  const user = me.data ?? null;
  // The global banner follows the analysis service's current mode (GET /api/health). Older results that were made
  // in demo mode keep their own per-result "Demo result" notice; the latched signal is only a fallback while the
  // health check is unavailable.
  const demo = MOCK_API || (health.data ? health.data.demoMode === true : demoSignal);
  const modelVersion = health.data?.modelVersion;

  // Layout effect: runs before the new page's (passive) heading effect in the same commit.
  useLayoutEffect(() => {
    if (first.current) {
      first.current = false;
      return;
    }
    markRouteChange();
  }, [location.pathname]);

  // The drawer closes on navigation and with Escape (focus returns to the menu button).
  useEffect(() => {
    setDrawerOpen(false);
  }, [location.pathname]);
  useEffect(() => {
    if (!drawerOpen) return undefined;
    const onKey = (e) => {
      if (e.key === 'Escape') {
        setDrawerOpen(false);
        menuButton.current?.focus();
      }
    };
    document.addEventListener('keydown', onKey);
    // While the drawer is open the page behind it is inert (not focusable, hidden from screen readers) and focus
    // starts inside the drawer.
    const col = column.current;
    col?.setAttribute('inert', '');
    closeButton.current?.focus();
    // From 1024 px the sidebar is always shown: an open drawer closes so the page does not stay inert.
    const wide = window.matchMedia?.('(min-width: 1024px)');
    const onWide = (e) => {
      if (e.matches) setDrawerOpen(false);
    };
    wide?.addEventListener?.('change', onWide);
    return () => {
      document.removeEventListener('keydown', onKey);
      col?.removeAttribute('inert');
      wide?.removeEventListener?.('change', onWide);
    };
  }, [drawerOpen]);

  const signOut = () => {
    logout.mutate(undefined, { onSettled: () => navigate('/signin', { replace: true }) });
  };

  const skipLink = (
    <a href="#main" className="skip-link">
      Skip to main content
    </a>
  );

  if (!user) {
    return (
      <div className="auth-layout">
        {skipLink}
        {demo && <DemoBanner />}
        <header className="auth-header">
          <Link to="/signin" className="brand-link" aria-label="RetinaCare — sign in">
            <Brand withSubtitle />
          </Link>
        </header>
        <main id="main" tabIndex={-1} className="auth-main">
          <Suspense fallback={<PageSkeleton />}>
            <Outlet />
          </Suspense>
        </main>
        <AppFooter modelVersion={modelVersion} />
      </div>
    );
  }

  const section = sectionFor(location.pathname);

  return (
    <div className={`app-layout${drawerOpen ? ' is-drawer-open' : ''}`}>
      {skipLink}
      <aside className="sidebar" id="app-sidebar" aria-label="Sidebar">
        <div className="sidebar-brand">
          <Link to="/" className="brand-link" aria-label="RetinaCare — dashboard">
            <Brand withSubtitle />
          </Link>
          <button ref={closeButton} type="button" className="icon-button sidebar-close" onClick={closeDrawer} aria-label="Close menu">
            <X className="icon" />
          </button>
        </div>
        <nav aria-label="Main" className="sidebar-nav">
          <ul>
            {NAV_ITEMS.map((item) => (
              <li key={item.to}>
                <Link
                  to={item.to}
                  className={`sidebar-link${section?.to === item.to ? ' is-active' : ''}`}
                  aria-current={section?.to === item.to ? 'page' : undefined}
                >
                  <item.icon className="icon" />
                  <span>{item.label}</span>
                </Link>
              </li>
            ))}
          </ul>
        </nav>
        <div className="sidebar-footer">
          <p className="sidebar-model">
            <span className="muted">Analysis model</span>
            <span className="sidebar-model-version">
              {modelVersion ? (modelVersion === 'STUB' ? 'STUB (demo)' : modelVersion) : 'unknown'}
            </span>
          </p>
        </div>
      </aside>
      <button
        type="button"
        className="drawer-backdrop"
        aria-label="Close menu"
        tabIndex={-1}
        onClick={closeDrawer}
      />

      <div className="app-column" ref={column}>
        {demo && <DemoBanner />}
        <header className="topbar">
          <button
            ref={menuButton}
            type="button"
            className="icon-button topbar-menu"
            onClick={() => setDrawerOpen(true)}
            aria-label="Open menu"
            aria-controls="app-sidebar"
            aria-expanded={drawerOpen}
          >
            <Menu className="icon" />
          </button>
          <Link to="/" className="topbar-brand brand-link" aria-label="RetinaCare — dashboard">
            <Brand />
          </Link>
          <p className="topbar-section">{section?.label ?? ''}</p>
          <div className="topbar-account">
            <span className="avatar" aria-hidden="true">
              {initials(user.name)}
            </span>
            <span className="topbar-user">
              <span className="topbar-user-name">{user.name}</span>
              <span className="topbar-user-role">{ROLE_LABEL[user.role] ?? user.role}</span>
            </span>
            <button type="button" onClick={signOut} className="btn btn-ghost signout" aria-label="Sign out">
              <LogOut className="icon" />
              <span className="signout-label">Sign out</span>
            </button>
          </div>
        </header>

        <main id="main" tabIndex={-1} className="app-main">
          <Suspense fallback={<PageSkeleton />}>
            <Outlet />
          </Suspense>
        </main>
        <AppFooter modelVersion={modelVersion} />
      </div>
    </div>
  );
}
