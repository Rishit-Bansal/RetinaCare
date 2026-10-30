/**
 * "Signs of ROP" (ridge / demarcation line) wording, shared by the result panel and the report preview, and worded
 * exactly like the PDF (api/src/services/report.js `ropSignsLines`) and docs/INTERFACES.md §6.
 * The reading comes from the severity model's ROP head and its stage head (normalised in api/normalize.js
 * `ropSigns`); it is separate from plus disease, so a photo can show ROP signs with normal vessels.
 */
import { formatPercent } from './format';

/** Decisions that send the baby onward: a "not detected" ROP reading must not sound reassuring next to them. */
const ONWARD_CODES = new Set(['REFER_URGENT', 'REFER_REVIEW', 'NOT_SURE']);

export const ROP_STAGE_UNCLEAR = 'Stage unclear — specialist to decide';
export const ROP_NO_STAGE = 'No ROP stage suggested';
export const ROP_NOT_DETECTED_ONWARD = 'Ridge or demarcation line not detected by the model — the specialist still checks the stage';

/** "Stage 2" / "Stage 3 or worse" for a stage number 1-3 (the stage head's class 3 is "stage 3 or worse"). */
export function stageName(n) {
  return n >= 3 ? 'Stage 3 or worse' : `Stage ${n}`;
}

/**
 * The stage line for likely ROP signs: the stage head's own most likely class with its probability, e.g.
 * "Stage 2 — rough estimate (stage head 61%)", or "Stage unclear — specialist to decide" when that class is "no stage"
 * or there is no stage head.
 */
export function stageEstimateText(rs) {
  if (rs.estimatedStage === null) return ROP_STAGE_UNCLEAR;
  return `${stageName(rs.estimatedStage)} — rough estimate (stage head ${formatPercent(rs.likelyStageProb, 0)})`;
}

/**
 * The chance and the review threshold as percentages that do not read equal when they differ: whole percent, or one
 * decimal for both when they round to the same whole percent (more, up to three, only while they still tie).
 */
export function chanceAndThreshold(prob, threshold) {
  let digits = 0;
  if (prob !== null && threshold !== null && formatPercent(prob, 0) === formatPercent(threshold, 0)) {
    digits = 1;
    while (prob !== threshold && digits < 3 && formatPercent(prob, digits) === formatPercent(threshold, digits)) digits += 1;
  }
  return { chance: prob === null ? null : formatPercent(prob, digits), threshold: threshold === null ? null : formatPercent(threshold, digits) };
}

/**
 * A result's ROP-signs reading in words, or null without a result:
 * `{ kind, tone, label, chance, note }` with
 * - kind 'likely' (tone 'warn'), 'notDetected' (tone 'ok' only with NO_REFERRAL; 'neutral' with a referral or "not
 *   sure", where it never says "no ROP stage"), 'unknown' (tone 'neutral') or 'notRead' (a photo to retake);
 * - label "Signs of ROP: likely / not detected / unknown / not read";
 * - chance: the probability to show next to the label (null when none, or for an unknown reading in demo mode, where
 *   the stub's number is not a reading);
 * - note: the stage line or the reason the reading is unknown (null when there is nothing to add).
 */
export function ropSignsView(result) {
  if (!result) return null;
  const code = result.decision.code;
  if (code === 'RETAKE') {
    return { kind: 'notRead', tone: 'neutral', label: 'Signs of ROP: not read', chance: null, note: 'The photo must be retaken first' };
  }
  const rs = result.ropSigns;
  const unknown = { kind: 'unknown', tone: 'neutral', label: 'Signs of ROP: unknown' };
  // Demo mode first: a placeholder number is never shown as a ROP reading, whatever fields the result carries.
  if (result.demo) return { ...unknown, chance: null, note: 'Demo mode: no ROP reading' };
  if (rs.flag === true) {
    return { kind: 'likely', tone: 'warn', label: 'Signs of ROP: likely', chance: rs.prob, note: stageEstimateText(rs) };
  }
  if (rs.flag === false) {
    const view = { kind: 'notDetected', label: 'Signs of ROP: not detected', chance: rs.prob };
    if (ONWARD_CODES.has(code)) return { ...view, tone: 'neutral', note: ROP_NOT_DETECTED_ONWARD };
    // The stage head's own top class being a stage would contradict "no ROP stage": say nothing about a stage then.
    return { ...view, tone: 'ok', note: rs.likelyStage !== null && rs.likelyStage >= 1 ? null : ROP_NO_STAGE };
  }
  if (rs.prob === null) return { ...unknown, chance: null, note: 'No reading from this model' };
  if (rs.thresholdState === 'notApplied') return { ...unknown, chance: rs.prob, note: 'No review threshold applies' };
  return { ...unknown, chance: rs.prob, note: 'Older result: no threshold stored' };
}

/**
 * One-line summary of a result's ROP-signs reading for tables, the same text as the PDF line, or null without a
 * result. Examples: "Signs of ROP: likely (62%) · Stage 2 — rough estimate (stage head 61%)",
 * "Signs of ROP: not detected (4%) · No ROP stage suggested", "Signs of ROP: unknown (30%) · Older result: no threshold
 * stored".
 */
export function ropSignsSummary(result) {
  const view = ropSignsView(result);
  if (!view) return null;
  const chance = view.chance === null ? '' : ` (${formatPercent(view.chance, 0)})`;
  return `${view.label}${chance}${view.note ? ` · ${view.note}` : ''}`;
}
