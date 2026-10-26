/** Summary-decision logic for a screening (docs/INTERFACES.md section 7). */
import { DECISION_CODES, DECISION_PRIORITY, type DecisionCode } from '../constants';

export function isDecisionCode(v: unknown): v is DecisionCode {
  return typeof v === 'string' && (DECISION_CODES as readonly string[]).includes(v);
}

/**
 * Highest-priority decision among the images of a screening:
 * REFER_URGENT > REFER_REVIEW > NOT_SURE > RETAKE > NO_REFERRAL.
 * Unknown codes are treated as NOT_SURE (fail safe: refer rather than reassure).
 * An empty list yields NOT_SURE for the same reason.
 */
export function summaryDecision(codes: readonly string[]): DecisionCode {
  let best: DecisionCode | null = null;
  for (const raw of codes) {
    const code: DecisionCode = isDecisionCode(raw) ? raw : 'NOT_SURE';
    if (best === null || DECISION_PRIORITY[code] > DECISION_PRIORITY[best]) best = code;
  }
  return best ?? 'NOT_SURE';
}
