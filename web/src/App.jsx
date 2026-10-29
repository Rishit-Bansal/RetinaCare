import { lazy } from 'react';
import { BrowserRouter, Navigate, Route, Routes, useParams } from 'react-router-dom';
import { createQueryStore, QueryStoreProvider } from './api/store';
import { signOutOnUnauthorized } from './api/hooks';
import { SettingsProvider } from './app/settings-context';
import { AppShell } from './app/AppShell';
import { RequireAuth } from './app/RequireAuth';
import { ToastProvider } from './components/Toast';

/* Route-level code splitting: every screen is its own chunk. */
const SignIn = lazy(() => import('./screens/SignIn'));
const SignUp = lazy(() => import('./screens/SignUp'));
const Dashboard = lazy(() => import('./screens/Dashboard'));
const Patients = lazy(() => import('./screens/Patients'));
const PatientRecord = lazy(() => import('./screens/PatientRecord'));
const StartScreening = lazy(() => import('./screens/StartScreening'));
const Workspace = lazy(() => import('./screens/Workspace'));
const History = lazy(() => import('./screens/History'));
const Report = lazy(() => import('./screens/Report'));
const Models = lazy(() => import('./screens/Models'));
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

/** Old links keep working: /babies/:id -> /patients/:id, /screenings/:id/quality -> the screening workspace. */
function LegacyRedirect({ to }) {
  const { id = '' } = useParams();
  return <Navigate replace to={to.replace(':id', encodeURIComponent(id))} />;
}

export function AppRoutes() {
  return (
    <Routes>
      <Route element={<AppShell />}>
        <Route path="/signin" element={<SignIn />} />
        <Route path="/signup" element={<SignUp />} />
        <Route element={<RequireAuth />}>
          <Route index element={<Dashboard />} />
          <Route path="/patients" element={<Patients />} />
          <Route path="/patients/:id" element={<PatientRecord />} />
          <Route path="/patients/:patientId/screen" element={<Workspace />} />
          <Route path="/screenings/new" element={<StartScreening />} />
          <Route path="/screenings/:id" element={<Workspace />} />
          <Route path="/screenings/:id/report" element={<Report />} />
          <Route path="/screenings/:id/quality" element={<LegacyRedirect to="/screenings/:id" />} />
          <Route path="/history" element={<History />} />
          <Route path="/models" element={<Models />} />
          <Route path="/about" element={<Navigate replace to="/models" />} />
          <Route path="/babies/:id" element={<LegacyRedirect to="/patients/:id" />} />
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
