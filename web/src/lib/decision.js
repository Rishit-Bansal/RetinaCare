/**
 * Presentation of decision codes: exactly three status colours (ok / warn / danger), each always shown with an
 * icon and words — never colour alone (CLAUDE.md B10).
 */
import { AlertOctagon, AlertTriangle, Camera, CheckCircle, HelpCircle } from '../components/Icons';

/** status: 'ok' | 'warn' | 'danger'; title: words in the badge; advice: what the health worker should do next. */
export const DECISION_META = {
  NO_REFERRAL: {
    code: 'NO_REFERRAL',
    status: 'ok',
    title: 'No referral suggested',
    advice: 'Continue the routine screening schedule for this baby.',
    icon: CheckCircle,
  },
  REFER_REVIEW: {
    code: 'REFER_REVIEW',
    status: 'warn',
    title: 'Refer for specialist review',
    advice: 'Share these photos with an ROP specialist for review.',
    icon: AlertTriangle,
  },
  REFER_URGENT: {
    code: 'REFER_URGENT',
    status: 'danger',
    title: 'Refer urgently',
    advice: 'Contact an ROP specialist today.',
    icon: AlertOctagon,
  },
  NOT_SURE: {
    code: 'NOT_SURE',
    status: 'warn',
    title: 'Not sure — please refer',
    advice: 'The system is not confident about this photo. Refer to a specialist.',
    icon: HelpCircle,
  },
  RETAKE: {
    code: 'RETAKE',
    status: 'warn',
    title: 'Retake photo',
    advice: 'The photo quality is too low to read. Please take it again.',
    icon: Camera,
  },
};

export function decisionMeta(code) {
  return DECISION_META[code];
}

/** Default icon for each status (status lines, callouts, gauge zone). */
export const STATUS_ICON = { ok: CheckCircle, warn: AlertTriangle, danger: AlertOctagon };

/**
 * CSS class that sets the status colours (`--tone` and `--tone-soft`) for an element and its children
 * (see .tone-* in styles/index.css). Text keeps the main text colour; the status colour is on borders and icons.
 */
export function toneClass(status) {
  return `tone-${status}`;
}
