/**
 * Motion presets. Framer Motion runs under <MotionConfig reducedMotion="user"> (transforms off when the OS asks for
 * reduced motion); `useMotionSafe()` additionally makes opacity/height transitions instant in that case, so under
 * prefers-reduced-motion nothing moves or fades.
 */
import { useReducedMotion, type Transition } from 'framer-motion';

/** Buttons press in: scale 0.97 with a 120 ms spring. */
export const PRESS_SCALE = 0.97;
export const PRESS_TRANSITION: Transition = { type: 'spring', duration: 0.12, bounce: 0.25 };

export const SLIDE_UP: Transition = { type: 'spring', duration: 0.45, bounce: 0.15 };
export const CROSSFADE: Transition = { duration: 0.22, ease: 'easeOut' };

export function useMotionSafe(): { reduced: boolean; t: (tr: Transition) => Transition } {
  const reduced = useReducedMotion() === true;
  return { reduced, t: (tr: Transition) => (reduced ? { duration: 0 } : tr) };
}
