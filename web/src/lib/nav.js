/**
 * Primary destinations of the signed-in app (the sidebar, in this order) and the section a path belongs to
 * (used to highlight the sidebar item and to label the header on detail pages).
 */
import { ClipboardList, Layers, LayoutDashboard, Plus, Settings, Users } from '../components/Icons';

export const NAV_ITEMS = [
  { to: '/', label: 'Dashboard', icon: LayoutDashboard, end: true },
  { to: '/patients', label: 'Babies', icon: Users },
  { to: '/screenings/new', label: 'New screening', icon: Plus },
  { to: '/history', label: 'Screening history', icon: ClipboardList },
  { to: '/models', label: 'Models', icon: Layers },
  { to: '/settings', label: 'Settings', icon: Settings },
];

/**
 * Sidebar item for a path: a baby's record and its screening workspace belong to "Babies"; an opened screening and
 * its report belong to "Screening history"; "/screenings/new" is "New screening".
 */
export function sectionFor(pathname) {
  const byTo = (to) => NAV_ITEMS.find((i) => i.to === to) ?? null;
  if (pathname === '/') return byTo('/');
  if (pathname.startsWith('/screenings/new')) return byTo('/screenings/new');
  if (/^\/patients\/[^/]+\/screen/.test(pathname)) return byTo('/screenings/new');
  if (pathname.startsWith('/patients')) return byTo('/patients');
  if (pathname.startsWith('/screenings') || pathname.startsWith('/history')) return byTo('/history');
  if (pathname.startsWith('/models')) return byTo('/models');
  if (pathname.startsWith('/settings')) return byTo('/settings');
  return null;
}

/** Only same-app paths are accepted as a post-sign-in destination (no open redirects such as //evil.example). */
export function safeNext(next) {
  if (!next || !next.startsWith('/') || next.startsWith('//') || next.startsWith('/\\')) return '/';
  return next;
}
