import { Link } from 'react-router-dom';
import { useSettings } from '../app/settings-context';
import { Loader } from './Icons';

/**
 * CSS classes of a button: variant 'primary' | 'secondary' | 'ghost' | 'danger', size 'md' | 'lg', `block` = full
 * width. Shared by <Button>, <ButtonLink> and button-styled links such as the PDF download.
 * Buttons press in on tap (scale 0.97, 120 ms spring, CSS `.btn:active`); no motion under prefers-reduced-motion.
 */
export function buttonClass({ variant = 'primary', size = 'md', block = false, className } = {}) {
  return ['btn', `btn-${variant}`, size === 'lg' && 'btn-lg', block && 'btn-block', className].filter(Boolean).join(' ');
}

/** Button that presses in and optionally vibrates (Settings → "Vibrate on tap"). */
export function Button({
  variant,
  size,
  block,
  loading = false,
  icon,
  children,
  className,
  onClick,
  disabled,
  type = 'button',
  ...rest
}) {
  const { haptic } = useSettings();
  return (
    <button
      type={type}
      className={buttonClass({ variant, size, block, className })}
      disabled={disabled || loading}
      aria-busy={loading || undefined}
      onClick={(e) => {
        haptic();
        onClick?.(e);
      }}
      {...rest}
    >
      {loading ? <Loader className="icon spin" /> : icon}
      {children}
    </button>
  );
}

/** A router link that looks and presses like a button. */
export function ButtonLink({ variant, size, block, icon, children, className, onClick, ...rest }) {
  const { haptic } = useSettings();
  return (
    <Link
      className={buttonClass({ variant, size, block, className })}
      onClick={(e) => {
        haptic();
        onClick?.(e);
      }}
      {...rest}
    >
      {icon}
      {children}
    </Link>
  );
}
