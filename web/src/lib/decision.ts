/**
 * Presentation of decision codes: exactly three status colours (ok / warn / danger), each always shown with an
 * icon and words — never colour alone (CLAUDE.md B10).
 */
import { AlertOctagon, AlertTriangle, Camera, CheckCircle2, HelpCircle, type LucideIcon } from 'lucide-react';
import type { DecisionCode } from '../api/types';

export type Status = 'ok' | 'warn' | 'danger';

export interface DecisionMeta {
  code: DecisionCode;
  status: Status;
  /** Words shown in the badge. */
  title: string;
  /** What the health worker should do next. */
  advice: string;
  icon: LucideIcon;
}

export const DECISION_META: Record<DecisionCode, DecisionMeta> = {
  NO_REFERRAL: {
    code: 'NO_REFERRAL',
    status: 'ok',
    title: 'No referral suggested',
    advice: 'Continue the routine screening schedule for this baby.',
    icon: CheckCircle2,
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

export function decisionMeta(code: DecisionCode): DecisionMeta {
  return DECISION_META[code];
}

/** Tailwind classes per status (soft tint background, status border, icon colour). Text stays `text-ink`. */
export const STATUS_CLASSES: Record<Status, { soft: string; border: string; icon: string; fill: string }> = {
  ok: { soft: 'bg-ok-soft', border: 'border-ok', icon: 'text-ok', fill: 'fill-ok' },
  warn: { soft: 'bg-warn-soft', border: 'border-warn', icon: 'text-warn', fill: 'fill-warn' },
  danger: { soft: 'bg-danger-soft', border: 'border-danger', icon: 'text-danger', fill: 'fill-danger' },
};
