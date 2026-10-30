import { describe, expect, it } from 'vitest';
import { normalizeResult } from '../api/normalize';
import { chanceAndThreshold, ropSignsSummary, ropSignsView, stageName } from './rop';

/** Stage head with stage 2 on top (61%). */
const STAGE2 = { none: 0.2, stage1: 0.1, stage2: 0.61, stage3: 0.09 };
/** Stage head with "no stage" on top (55%), stage 2 second. */
const NONE_TOP = { none: 0.55, stage1: 0.1, stage2: 0.3, stage3: 0.05 };

const result = (severity, decision = 'NO_REFERRAL', extra = {}) =>
  normalizeResult(
    {
      severity: { probs: { normal: 0.9, preplus: 0.08, plus: 0.02 }, stage_probs: NONE_TOP, ...severity },
      decision,
      modelVersion: 'severity-effb3-2026.10.29',
      ...extra,
    },
    '/img',
  );

describe('ROP-signs wording', () => {
  it('names stages, with the last class as "stage 3 or worse"', () => {
    expect(stageName(1)).toBe('Stage 1');
    expect(stageName(2)).toBe('Stage 2');
    expect(stageName(3)).toBe('Stage 3 or worse');
  });

  it('likely: the stage head\'s own top class with its probability, or "stage unclear" when that class is no stage', () => {
    expect(ropSignsSummary(result({ rop_prob: 0.62, rop_threshold: 0.12, stage_probs: STAGE2 }, 'REFER_REVIEW'))).toBe(
      'Signs of ROP: likely (62%) · Stage 2 — rough estimate (stage head 61%)',
    );
    expect(
      ropSignsSummary(result({ rop_prob: 0.9, rop_threshold: 0.12, stage_probs: { none: 0.1, stage1: 0.1, stage2: 0.2, stage3: 0.6 } }, 'REFER_URGENT')),
    ).toBe('Signs of ROP: likely (90%) · Stage 3 or worse — rough estimate (stage head 60%)');
    // "no stage" (55%) is the stage head's top class: never "Stage 2" against it.
    expect(ropSignsSummary(result({ rop_prob: 0.62, rop_threshold: 0.12 }, 'REFER_REVIEW'))).toBe(
      'Signs of ROP: likely (62%) · Stage unclear — specialist to decide',
    );
    // no stage head at all
    expect(ropSignsSummary(result({ rop_prob: 0.62, rop_threshold: 0.12, stage_probs: null }, 'REFER_REVIEW'))).toBe(
      'Signs of ROP: likely (62%) · Stage unclear — specialist to decide',
    );
    expect(ropSignsView(result({ rop_prob: 0.62, rop_threshold: 0.12 }, 'REFER_REVIEW')).tone).toBe('warn');
  });

  it('not detected reassures only with "no referral"', () => {
    const home = ropSignsView(result({ rop_prob: 0.04, rop_threshold: 0.12 }));
    expect(home).toMatchObject({ kind: 'notDetected', tone: 'ok', label: 'Signs of ROP: not detected', note: 'No ROP stage suggested' });
    expect(ropSignsSummary(result({ rop_prob: 0.04, rop_threshold: 0.12 }))).toBe('Signs of ROP: not detected (4%) · No ROP stage suggested');
    // the stage head's top class is a stage: no "No ROP stage" against it
    expect(ropSignsView(result({ rop_prob: 0.04, rop_threshold: 0.12, stage_probs: STAGE2 }))).toMatchObject({ tone: 'ok', note: null });
  });

  it.each(['REFER_URGENT', 'REFER_REVIEW', 'NOT_SURE'])('not detected next to %s is neutral and never says "no ROP stage"', (code) => {
    // e.g. REFER_URGENT from the plus rule with the ROP head at 5%
    const view = ropSignsView(result({ rop_prob: 0.05, rop_threshold: 0.12 }, code));
    expect(view).toMatchObject({
      kind: 'notDetected',
      tone: 'neutral',
      label: 'Signs of ROP: not detected',
      note: 'Ridge or demarcation line not detected by the model — the specialist still checks the stage',
    });
    expect(ropSignsSummary(result({ rop_prob: 0.05, rop_threshold: 0.12 }, code))).not.toMatch(/No ROP stage|not likely/i);
  });

  it('unknown: demo mode, a rule that did not apply, an older result and no ROP head are told apart', () => {
    const demo = result({ rop_prob: 0.3, rop_threshold: null, rop_flag: null }, 'NO_REFERRAL', { modelVersion: 'STUB' });
    expect(ropSignsView(demo)).toMatchObject({ kind: 'unknown', tone: 'neutral', chance: null, note: 'Demo mode: no ROP reading' });
    expect(ropSignsSummary(demo)).toBe('Signs of ROP: unknown · Demo mode: no ROP reading');
    expect(ropSignsSummary(result({ rop_prob: 0.3, rop_threshold: null, rop_flag: null }))).toBe(
      'Signs of ROP: unknown (30%) · No review threshold applies',
    );
    expect(ropSignsSummary(result({ rop_prob: 0.3 }))).toBe('Signs of ROP: unknown (30%) · Older result: no threshold stored');
    expect(ropSignsSummary(normalizeResult({ severity: { probs: [0.9, 0.08, 0.02] }, decision: 'NO_REFERRAL' }, '/img'))).toBe(
      'Signs of ROP: unknown · No reading from this model',
    );
  });

  it('a photo to retake is not read; no result gives nothing', () => {
    expect(ropSignsSummary(result({ rop_prob: 0.62, rop_threshold: 0.12 }, 'RETAKE'))).toBe(
      'Signs of ROP: not read · The photo must be retaken first',
    );
    expect(ropSignsSummary(null)).toBeNull();
  });

  it('shows one decimal for the chance and the threshold when they round to the same whole percent', () => {
    // 11.6% and 12% both round to 12%: "12% vs 12%" with "not detected" would read as equal.
    expect(chanceAndThreshold(0.116, 0.12)).toEqual({ chance: '11.6%', threshold: '12.0%' });
    expect(chanceAndThreshold(0.04, 0.12)).toEqual({ chance: '4%', threshold: '12%' });
    // equal values keep one decimal; still tied at one decimal while different: more decimals
    expect(chanceAndThreshold(0.12, 0.12)).toEqual({ chance: '12.0%', threshold: '12.0%' });
    expect(chanceAndThreshold(0.1196, 0.12)).toEqual({ chance: '11.96%', threshold: '12.00%' });
    expect(chanceAndThreshold(0.11996, 0.12)).toEqual({ chance: '11.996%', threshold: '12.000%' });
    expect(chanceAndThreshold(0.3, null)).toEqual({ chance: '30%', threshold: null });
  });
});
