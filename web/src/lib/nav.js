/** Only same-app paths are accepted as a post-sign-in destination (no open redirects such as //evil.example). */
export function safeNext(next) {
  if (!next || !next.startsWith('/') || next.startsWith('//') || next.startsWith('/\\')) return '/';
  return next;
}
