import { forwardRef, type ReactNode } from 'react';
import { m, type HTMLMotionProps } from 'framer-motion';
import { Link, type LinkProps } from 'react-router-dom';
import { Loader2 } from 'lucide-react';
import { PRESS_SCALE, PRESS_TRANSITION } from '../lib/motion';
import { useSettings } from '../app/settings-context';

import { buttonClasses, type ButtonSize, type ButtonVariant } from './buttonStyles';

export type { ButtonSize, ButtonVariant };

export interface ButtonProps extends Omit<HTMLMotionProps<'button'>, 'children'> {
  variant?: ButtonVariant;
  size?: ButtonSize;
  block?: boolean;
  loading?: boolean;
  icon?: ReactNode;
  children: ReactNode;
}

/** Button that presses in (scale 0.97, 120 ms spring) and optionally vibrates (Settings → vibration). */
export const Button = forwardRef<HTMLButtonElement, ButtonProps>(function Button(
  { variant = 'primary', size = 'md', block = false, loading = false, icon, children, className, onClick, disabled, type, ...rest },
  ref,
) {
  const { haptic } = useSettings();
  return (
    <m.button
      ref={ref}
      type={type ?? 'button'}
      whileTap={disabled || loading ? undefined : { scale: PRESS_SCALE }}
      transition={PRESS_TRANSITION}
      className={`${buttonClasses(variant, size, block)} ${className ?? ''}`}
      disabled={disabled || loading}
      aria-busy={loading || undefined}
      onClick={(e) => {
        haptic();
        onClick?.(e);
      }}
      {...rest}
    >
      {loading ? <Loader2 aria-hidden="true" className="h-5 w-5 animate-spin" /> : icon}
      {children}
    </m.button>
  );
});

const MotionLink = m.create(Link);

/** Native animation/drag handlers clash with Framer Motion's props of the same name, so they are not accepted. */
type MotionSafeLinkProps = Omit<LinkProps, 'onAnimationStart' | 'onAnimationEnd' | 'onAnimationIteration' | 'onDrag' | 'onDragStart' | 'onDragEnd'>;

export interface ButtonLinkProps extends MotionSafeLinkProps {
  variant?: ButtonVariant;
  size?: ButtonSize;
  block?: boolean;
  icon?: ReactNode;
}

/** A router link that looks and presses like a button. */
export function ButtonLink({ variant = 'primary', size = 'md', block = false, icon, children, className, onClick, ...rest }: ButtonLinkProps) {
  const { haptic } = useSettings();
  return (
    <MotionLink
      whileTap={{ scale: PRESS_SCALE }}
      transition={PRESS_TRANSITION}
      className={`${buttonClasses(variant, size, block)} ${className ?? ''}`}
      onClick={(e: React.MouseEvent<HTMLAnchorElement>) => {
        haptic();
        onClick?.(e);
      }}
      {...rest}
    >
      {icon}
      {children}
    </MotionLink>
  );
}
