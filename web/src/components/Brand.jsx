import { APP_NAME, APP_SUBTITLE } from './ui';

/**
 * RetinaCare mark: an eye outline around a retina disc with two vessel arcs, on a deep-blue tile. Decorative
 * (the wordmark next to it carries the name).
 */
export function BrandMark({ className = 'brand-mark' }) {
  return (
    <svg viewBox="0 0 32 32" className={className} aria-hidden="true" focusable="false">
      <rect width="32" height="32" rx="7" className="brand-mark-bg" />
      <path d="M4.5 16c2.9-4.6 6.8-7 11.5-7s8.6 2.4 11.5 7c-2.9 4.6-6.8 7-11.5 7s-8.6-2.4-11.5-7Z" className="brand-mark-eye" />
      <circle cx="16" cy="16" r="4.6" className="brand-mark-iris" />
      <path d="M16 11.4c1.8 1.2 2.6 2.7 2.6 4.6M13.4 16c0-1.9.8-3.4 2.6-4.6" className="brand-mark-vessel" />
      <circle cx="16" cy="16" r="1.4" className="brand-mark-pupil" />
    </svg>
  );
}

/** Mark + "RetinaCare" wordmark; `withSubtitle` adds "ROP Screening & Clinical Review Platform". */
export function Brand({ withSubtitle = false }) {
  return (
    <span className="brand">
      <BrandMark />
      <span className="brand-text">
        <span className="brand-name">{APP_NAME}</span>
        {withSubtitle && <span className="brand-subtitle">{APP_SUBTITLE}</span>}
      </span>
    </span>
  );
}
