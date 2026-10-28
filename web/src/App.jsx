import { lazy } from 'react';
import { BrowserRouter, Route, Routes } from 'react-router-dom';
import { createQueryStore, QueryStoreProvider } from './api/store';
import { signOutOnUnauthorized } from './api/hooks';
import { SettingsProvider } from './app/settings-context';
import { AppShell } from './app/AppShell';
import { RequireAuth } from './app/RequireAuth';
import { ToastProvider } from './components/Toast';

/* Route-level code splitting: every screen is its own chunk. */
const SignIn = lazy(() => import('./screens/SignIn'));
const SignUp = lazy(() => import('./screens/SignUp'));
const Home = lazy(() => import('./screens/Home'));
const NewScreening = lazy(() => import('./screens/NewScreening'));
const QualityFeedback = lazy(() => import('./screens/QualityFeedback'));
const Result = lazy(() => import('./screens/Result'));
const BabyHistory = lazy(() => import('./screens/BabyHistory'));
const Report = lazy(() => import('./screens/Report'));
const About = lazy(() => import('./screens/About'));
const Settings = lazy(() => import('./screens/Settings'));
const NotFound = lazy(() => import('./screens/NotFound'));

/** Opt in to React Router v7 behaviour now (also silences the upgrade warnings). */
export const ROUTER_FUTURE = { v7_startTransition: true, v7_relativeSplatPath: true };

/** A data cache that returns to sign in when any request answers 401. */
export function createAppStore(options) {
  return createQueryStore({ onError: signOutOnUnauthorized, ...options });
}

export function AppProviders({ store, children }) {
  return (
    <QueryStoreProvider store={store}>
      <SettingsProvider>
        <ToastProvider>{children}</ToastProvider>
      </SettingsProvider>
    </QueryStoreProvider>
  );
}

export function AppRoutes() {
  return (
    <Routes>
      <Route element={<AppShell />}>
        <Route path="/signin" element={<SignIn />} />
        <Route path="/signup" element={<SignUp />} />
        <Route element={<RequireAuth />}>
          <Route index element={<Home />} />
          <Route path="/screenings/new" element={<NewScreening />} />
          <Route path="/screenings/:id" element={<Result />} />
          <Route path="/screenings/:id/quality" element={<QualityFeedback />} />
          <Route path="/screenings/:id/report" element={<Report />} />
          <Route path="/babies/:id" element={<BabyHistory />} />
          <Route path="/about" element={<About />} />
          <Route path="/settings" element={<Settings />} />
          <Route path="*" element={<NotFound />} />
        </Route>
      </Route>
    </Routes>
  );
}

const store = createAppStore();

export function App() {
  return (
    <AppProviders store={store}>
      <BrowserRouter future={ROUTER_FUTURE}>
        <AppRoutes />
      </BrowserRouter>
    </AppProviders>
  );
}
