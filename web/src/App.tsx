import { lazy, type ReactNode } from 'react';
import { BrowserRouter, Route, Routes } from 'react-router-dom';
import { QueryClientProvider, type QueryClient } from '@tanstack/react-query';
import { LazyMotion, MotionConfig } from 'framer-motion';
import * as Tooltip from '@radix-ui/react-tooltip';
import { createQueryClient } from './app/queryClient';
import { ROUTER_FUTURE } from './app/routerFuture';
import { SettingsProvider } from './app/settings-context';
import { ToastProvider } from './components/Toast';
import { AppShell } from './app/AppShell';
import { RequireAuth } from './app/RequireAuth';

/* Route-level code splitting: every screen is its own chunk. */
const SignIn = lazy(() => import('./screens/SignIn'));
const Home = lazy(() => import('./screens/Home'));
const NewScreening = lazy(() => import('./screens/NewScreening'));
const QualityFeedback = lazy(() => import('./screens/QualityFeedback'));
const Result = lazy(() => import('./screens/Result'));
const BabyHistory = lazy(() => import('./screens/BabyHistory'));
const Report = lazy(() => import('./screens/Report'));
const About = lazy(() => import('./screens/About'));
const Settings = lazy(() => import('./screens/Settings'));
const NotFound = lazy(() => import('./screens/NotFound'));

const loadMotionFeatures = () => import('./app/motionFeatures').then((m) => m.default);

export function AppProviders({ client, children }: { client: QueryClient; children: ReactNode }) {
  return (
    <QueryClientProvider client={client}>
      <SettingsProvider>
        {/* reducedMotion="user": transforms are disabled when the OS asks for reduced motion. */}
        <MotionConfig reducedMotion="user">
          <LazyMotion features={loadMotionFeatures} strict>
            <Tooltip.Provider delayDuration={300}>
              <ToastProvider>{children}</ToastProvider>
            </Tooltip.Provider>
          </LazyMotion>
        </MotionConfig>
      </SettingsProvider>
    </QueryClientProvider>
  );
}

export function AppRoutes() {
  return (
    <Routes>
      <Route element={<AppShell />}>
        <Route path="/signin" element={<SignIn />} />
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

const queryClient = createQueryClient();

export function App() {
  return (
    <AppProviders client={queryClient}>
      <BrowserRouter future={ROUTER_FUTURE}>
        <AppRoutes />
      </BrowserRouter>
    </AppProviders>
  );
}
