/**
 * Focus management on route change: the shell marks a client-side navigation; the next <PageHeading> to mount
 * takes focus so screen-reader and keyboard users land on the new page title.
 */
let pending = false;

export function markRouteChange(): void {
  pending = true;
}

export function consumeRouteChange(): boolean {
  const was = pending;
  pending = false;
  return was;
}
