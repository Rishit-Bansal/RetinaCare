/**
 * Small shared building blocks: page heading (focus on route change), disclaimer, demo notices, skeletons,
 * error and empty states, status line (icon + words + colour).
 */
import { useEffect, useRef, type ReactNode } from 'react';
import { AlertOctagon, AlertTriangle, CheckCircle2, Info, type LucideIcon } from 'lucide-react';
import { DISCLAIMER } from '../api/types';
import { consumeRouteChange } from '../app/routeFocus';
import { STATUS_CLASSES, type Status } from '../lib/decision';
import { Button } from './Button';

export const APP_NAME = 'ROP Screening';

/** Sets the document title. */
function usePageTitle(title: string): void {
  useEffect(() => {
    document.title = `${title} · ${APP_NAME}`;
  }, [title]);
}

export interface PageHeadingProps {
  children: ReactNode;
  /** Plain-text title for the browser tab (defaults to the heading text when it is a string). */
  title?: string;
  subtitle?: ReactNode;
  className?: string;
}

/**
 * The page's single <h1>. After a client-side navigation it receives focus, so keyboard and screen-reader users
 * start on the new page title.
 */
export function PageHeading({ children, title, subtitle, className }: PageHeadingProps) {
  const ref = useRef<HTMLHeadingElement>(null);
  usePageTitle(title ?? (typeof children === 'string' ? children : APP_NAME));
  useEffect(() => {
    if (consumeRouteChange()) ref.current?.focus();
  }, []);
  return (
    <div className={className}>
      <h1 ref={ref} tabIndex={-1} className="text-2xl font-bold tracking-tight text-ink sm:text-3xl">
        {children}
      </h1>
      {subtitle && <p className="mt-2 text-base text-muted">{subtitle}</p>}
    </div>
  );
}

/** The fixed disclaimer, shown on every result and report screen (and in the footer). */
export function Disclaimer({ className }: { className?: string }) {
  return (
    <p
      className={`flex items-start gap-2 rounded-xl border border-line bg-surface-2 px-4 py-3 text-sm font-semibold text-ink ${className ?? ''}`}
      data-testid="disclaimer"
    >
      <Info aria-hidden="true" className="mt-0.5 h-4 w-4 shrink-0 text-primary" />
      <span>{DISCLAIMER}</span>
    </p>
  );
}

const STATUS_ICON: Record<Status, LucideIcon> = { ok: CheckCircle2, warn: AlertTriangle, danger: AlertOctagon };

/** A status message: always icon + words + colour (never colour alone). */
export function StatusLine({
  status,
  children,
  icon,
  className,
}: {
  status: Status;
  children: ReactNode;
  icon?: LucideIcon;
  className?: string;
}) {
  const Icon = icon ?? STATUS_ICON[status];
  return (
    <p className={`flex items-start gap-2 text-base text-ink ${className ?? ''}`} data-status={status}>
      <Icon aria-hidden="true" className={`mt-0.5 h-5 w-5 shrink-0 ${STATUS_CLASSES[status].icon}`} strokeWidth={2.5} />
      <span>{children}</span>
    </p>
  );
}

/** Callout box tinted by status, with icon and words. */
export function Callout({
  status,
  title,
  children,
  icon,
  className,
  role,
}: {
  status: Status;
  title: ReactNode;
  children?: ReactNode;
  icon?: LucideIcon;
  className?: string;
  role?: 'alert' | 'status' | 'note';
}) {
  const Icon = icon ?? STATUS_ICON[status];
  const cls = STATUS_CLASSES[status];
  return (
    <div
      role={role}
      className={`flex items-start gap-3 rounded-card border-2 p-4 ${cls.soft} ${cls.border} ${className ?? ''}`}
      data-status={status}
    >
      <Icon aria-hidden="true" className={`mt-0.5 h-6 w-6 shrink-0 ${cls.icon}`} strokeWidth={2.5} />
      <div className="min-w-0 flex-1 text-ink">
        <p className="font-semibold">{title}</p>
        {children && <div className="mt-1 text-base">{children}</div>}
      </div>
    </div>
  );
}

/** Notice on any screen that shows a result produced by stub (untrained) models. */
export function DemoResultNotice({ className }: { className?: string }) {
  return (
    <Callout status="warn" title="Demo result — models not trained" className={className} role="note">
      This result comes from placeholder (stub) models. It is for trying the app only and must not be used for care.
    </Callout>
  );
}

/** Small inline tag for a result produced by the untrained STUB models, shown outside the result screen. */
export function DemoTag({ className }: { className?: string }) {
  return (
    <span
      data-testid="demo-tag"
      className={`inline-flex items-center whitespace-nowrap rounded-full border border-warn bg-warn-soft px-2 py-0.5 text-xs font-medium text-ink ${className ?? ''}`}
    >
      Demo — not trained
    </span>
  );
}

export function Skeleton({ className }: { className?: string }) {
  return <div aria-hidden="true" className={`skeleton ${className ?? 'h-4 w-full'}`} />;
}

/**
 * Skeleton for a whole page while its data loads; announced once as "Loading". It fills the window so the footer
 * starts below the fold and is not pushed down (layout shift) when the real content arrives.
 */
export function PageSkeleton({ label = 'Loading' }: { label?: string }) {
  return (
    <div className="min-h-screen space-y-4" role="status" aria-live="polite">
      <span className="sr-only">{label}…</span>
      <Skeleton className="h-8 w-2/3" />
      <Skeleton className="h-4 w-1/2" />
      <div className="card space-y-3 p-6">
        <Skeleton className="h-6 w-1/3" />
        <Skeleton className="h-24 w-full" />
        <Skeleton className="h-4 w-5/6" />
      </div>
    </div>
  );
}

export function ErrorState({
  title = 'Something went wrong',
  error,
  onRetry,
}: {
  title?: string;
  error?: unknown;
  onRetry?: () => void;
}) {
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

export function EmptyState({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="rounded-card border border-dashed border-line-strong p-6 text-center">
      <p className="font-semibold text-ink">{title}</p>
      {children && <div className="mt-1 text-muted">{children}</div>}
    </div>
  );
}

/**
 * Horizontally scrollable wrapper for wide tables on narrow screens. Focusable and labelled so keyboard users can
 * scroll it (WCAG 2.1.1; axe "scrollable-region-focusable").
 */
export function ScrollRegion({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="overflow-x-auto rounded-lg" role="region" aria-label={label} tabIndex={0}>
      {children}
    </div>
  );
}
