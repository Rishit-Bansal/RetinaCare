/**
 * Small shared building blocks: page heading (focus on route change), disclaimer, demo notices, skeletons,
 * error and empty states, status line (icon + words + colour).
 */
import { useEffect, useId, useRef } from 'react';
import { Link } from 'react-router-dom';
import { DISCLAIMER } from '../api/constants';
import { consumeRouteChange } from '../app/routeFocus';
import { STATUS_ICON, toneClass } from '../lib/decision';
import { Button } from './Button';
import { Info } from './Icons';

export const APP_NAME = 'RetinaCare';
export const APP_SUBTITLE = 'ROP Screening & Clinical Review Platform';

const cx = (...names) => names.filter(Boolean).join(' ');

/**
 * The page's single <h1> (`title` = plain-text title for the browser tab; defaults to the heading text). After a
 * client-side navigation it receives focus, so keyboard and screen-reader users start on the new page title.
 */
export function PageHeading({ children, title, subtitle, className }) {
  const ref = useRef(null);
  const pageTitle = title ?? (typeof children === 'string' ? children : APP_NAME);
  useEffect(() => {
    document.title = `${pageTitle} · ${APP_NAME}`;
  }, [pageTitle]);
  useEffect(() => {
    if (consumeRouteChange()) ref.current?.focus();
  }, []);
  return (
    <div className={className}>
      <h1 ref={ref} tabIndex={-1} className="page-title">
        {children}
      </h1>
      {subtitle && <p className="page-subtitle">{subtitle}</p>}
    </div>
  );
}

/**
 * Standard page header: optional breadcrumb trail, the page's <h1> (via PageHeading), a one-line subtitle and the
 * page's actions (at most one primary button). `breadcrumbs`: [{ label, to? }] — the last item is the current page.
 */
export function PageHeader({ title, docTitle, subtitle, breadcrumbs, actions, meta, className }) {
  return (
    <header className={cx('page-header', className)}>
      {breadcrumbs && breadcrumbs.length > 0 && (
        <nav aria-label="Breadcrumb" className="breadcrumbs">
          <ol>
            {breadcrumbs.map((b, i) => (
              <li key={`${b.label}-${i}`}>
                {b.to && i < breadcrumbs.length - 1 ? (
                  <Link to={b.to}>{b.label}</Link>
                ) : (
                  <span aria-current={i === breadcrumbs.length - 1 ? 'page' : undefined}>{b.label}</span>
                )}
              </li>
            ))}
          </ol>
        </nav>
      )}
      <div className="page-header-row">
        <PageHeading title={docTitle ?? (typeof title === 'string' ? title : undefined)} subtitle={subtitle} className="page-header-text">
          {title}
        </PageHeading>
        {actions && <div className="page-header-actions">{actions}</div>}
      </div>
      {meta && <div className="page-header-meta">{meta}</div>}
    </header>
  );
}

/**
 * A titled section of a page (white surface with a subtle border). `title` renders an <h2>; `actions` sit on the
 * right of the title row; `flush` removes the body padding (tables that run edge to edge).
 */
export function Panel({ title, titleId, actions, children, flush = false, className, as: Tag = 'section', ...rest }) {
  const autoId = useId();
  const headingId = titleId ?? `panel-${autoId.replace(/:/g, '')}`;
  return (
    <Tag className={cx('panel', className)} aria-labelledby={title ? headingId : undefined} {...rest}>
      {(title || actions) && (
        <div className="panel-header">
          {title && (
            <h2 id={headingId} className="panel-title">
              {title}
            </h2>
          )}
          {actions && <div className="panel-actions">{actions}</div>}
        </div>
      )}
      <div className={flush ? 'panel-body-flush' : 'panel-body'}>{children}</div>
    </Tag>
  );
}

/** The fixed disclaimer, shown on every result and report screen (and in the footer). */
export function Disclaimer({ className }) {
  return (
    <p className={cx('disclaimer', className)} data-testid="disclaimer">
      <Info className="icon-sm disclaimer-icon" />
      <span>{DISCLAIMER}</span>
    </p>
  );
}

/** A status message: always icon + words + colour (never colour alone). `status`: ok | warn | danger. */
export function StatusLine({ status, children, icon, className }) {
  const Icon = icon ?? STATUS_ICON[status];
  return (
    <p className={cx('status-line', toneClass(status), className)} data-status={status}>
      <Icon className="icon tone-icon" strokeWidth={2.5} />
      <span>{children}</span>
    </p>
  );
}

/** Callout box tinted by status, with icon and words. */
export function Callout({ status, title, children, icon, className, role }) {
  const Icon = icon ?? STATUS_ICON[status];
  return (
    <div role={role} className={cx('callout', toneClass(status), className)} data-status={status}>
      <Icon className="icon-md tone-icon" strokeWidth={2.5} />
      <div className="callout-body">
        <p className="callout-title">{title}</p>
        {children && <div className="callout-text">{children}</div>}
      </div>
    </div>
  );
}

/** Notice on any screen that shows a result produced by stub (untrained) models. */
export function DemoResultNotice({ className }) {
  return (
    <Callout status="warn" title="Demo result — models not trained" className={className} role="note">
      This result comes from placeholder (stub) models. It is for trying the app only and must not be used for care.
    </Callout>
  );
}

/** Small inline tag for a result produced by the untrained STUB models, shown outside the result screen. */
export function DemoTag({ className }) {
  return (
    <span data-testid="demo-tag" className={cx('demo-tag', className)}>
      Demo — not trained
    </span>
  );
}

/** Grey placeholder block shown while data loads. */
export function Skeleton({ width = '100%', height = '1rem', className }) {
  return <div aria-hidden="true" className={cx('skeleton', className)} style={{ width, height }} />;
}

/**
 * Skeleton for a whole page while its data loads; announced once as "Loading". It fills the window so the footer
 * starts below the fold and is not pushed down (layout shift) when the real content arrives.
 */
export function PageSkeleton({ label = 'Loading' }) {
  return (
    <div className="page-skeleton stack" role="status" aria-live="polite">
      <span className="sr-only">{label}…</span>
      <Skeleton width="66%" height="2rem" />
      <Skeleton width="50%" />
      <div className="card card-pad-lg stack-sm">
        <Skeleton width="33%" height="1.5rem" />
        <Skeleton height="6rem" />
        <Skeleton width="83%" />
      </div>
    </div>
  );
}

export function ErrorState({ title = 'Something went wrong', error, onRetry }) {
  const message = error instanceof Error ? error.message : 'Please try again.';
  return (
    <Callout status="danger" title={title} role="alert">
      <p>{message}</p>
      {onRetry && (
        <Button variant="secondary" className="mt-3" onClick={onRetry}>
          Try again
        </Button>
      )}
    </Callout>
  );
}

/** Empty state: what is missing, why, and (optionally) the one next step as `action`. */
export function EmptyState({ title, children, icon, action, className }) {
  return (
    <div className={cx('empty-state', className)}>
      {icon && <span className="empty-state-icon">{icon}</span>}
      <p className="strong">{title}</p>
      {children && <div className="muted">{children}</div>}
      {action && <div className="empty-state-action">{action}</div>}
    </div>
  );
}

/**
 * Horizontally scrollable wrapper for wide tables on narrow screens. Focusable and labelled so keyboard users can
 * scroll it (WCAG 2.1.1; axe "scrollable-region-focusable").
 */
export function ScrollRegion({ label, children }) {
  return (
    <div className="scroll-region" role="region" aria-label={label} tabIndex={0}>
      {children}
    </div>
  );
}
