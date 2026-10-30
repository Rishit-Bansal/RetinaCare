import { describe, expect, it } from 'vitest';
import {
  normalizeDecisionCode,
  normalizeEye,
  normalizeHealth,
  normalizeModelCard,
  normalizePatientDetail,
  normalizeResult,
  normalizeScreening,
  normalizeUser,
  summarizeDecisions,
  toImageSrc,
} from './normalize';
import { DISCLAIMER } from './constants';

/** Shape produced by api/src/services/serialize.ts serializeResult. */
const apiResult = {
  id: 'r1',
  modelVersion: 'severity-effb3-2026.10.01',
  demoMode: false,
  vsi: 5.8,
  probs: { normal: 0.2, preplus: 0.5, plus: 0.3 },
  decision: { code: 'REFER_REVIEW', reasons: ['pre-plus or plus probability 80%'] },
  severity: { vsi: 5.8, probs: { normal: 0.2, preplus: 0.5, plus: 0.3 }, label: 'preplus', confidence: 0.5, calibrated: true },
  quality: { ok: true, reasons: [], scores: { blur: 210, brightness: 98, glare: 0.001 } },
  ood: { flag: false, distance: 7.1, threshold: 12.5 },
  bleeding: { prob: null, available: false },
  evidence: {
    vessel_features: { tortuosity_top10: 1.21, tortuosity_median: 1.04, width_top20_px: 7.5, density: 0.11, branches: 41 },
    disc: { x: 300, y: 310, diameter_px: 70 },
    overlays: { vessels: '/api/images/i1/overlays/vessels', ridge: null, gradcam: '/api/images/i1/overlays/gradcam' },
  },
};

const B64 = 'A'.repeat(80);

describe('normalizeResult', () => {
  it('reads the API stored-result shape', () => {
    const r = normalizeResult(apiResult, '/api/images/i1');
    expect(r).not.toBeNull();
    expect(r?.decision).toEqual({ code: 'REFER_REVIEW', reasons: ['pre-plus or plus probability 80%'] });
    expect(r?.vsi).toBe(5.8);
    expect(r?.probs).toEqual({ normal: 0.2, preplus: 0.5, plus: 0.3 });
    expect(r?.confidence).toBe(0.5);
    expect(r?.calibrated).toBe(true);
    expect(r?.demo).toBe(false);
    expect(r?.bleeding).toEqual({ available: false, prob: null });
    expect(r?.evidence.vesselFeatures).toMatchObject({ tortuosityTop10: 1.21, widthTop20Px: 7.5, branches: 41 });
    // gradcam is shown as the "heatmap" view; original falls back to the image URL.
    expect(r?.evidence.overlays).toEqual({
      original: '/api/images/i1',
      vessels: '/api/images/i1/overlays/vessels',
      ridge: null,
      heatmap: '/api/images/i1/overlays/gradcam',
    });
  });

  it('reads a raw ML response (CLAUDE.md B8) with base64 overlays and snake_case keys', () => {
    const raw = {
      model_version: 'STUB',
      quality: { ok: false, reasons: ['image is blurry'], scores: { blur: 12, brightness: 80, glare: 0 } },
      ood: { flag: false, distance: 1, threshold: 2 },
      severity: { vsi: 2, probs: { normal: 0.8, preplus: 0.15, plus: 0.05 }, label: 'normal', confidence: 0.8, calibrated: false },
      bleeding: { prob: 0.02, available: true },
      decision: { code: 'RETAKE', reasons: ['image is blurry'] },
      evidence: {
        vessel_features: {},
        overlays: { vessels_png: B64, ridge_png: '', gradcam_png: 'base64' },
        disc: { x: 0, y: 0, diameter_px: 0 },
      },
      disclaimer: DISCLAIMER,
    };
    const r = normalizeResult(raw, '/img');
    expect(r?.modelVersion).toBe('STUB');
    expect(r?.demo).toBe(true);
    expect(r?.decision.code).toBe('RETAKE');
    expect(r?.quality).toMatchObject({ ok: false, reasons: ['image is blurry'] });
    expect(r?.vsi).toBe(2);
    expect(r?.bleeding).toEqual({ available: true, prob: 0.02 });
    expect(r?.evidence.overlays.vessels).toBe('data:image/png;base64,' + B64);
    expect(r?.evidence.overlays.ridge).toBeNull();
    expect(r?.evidence.overlays.heatmap).toBeNull(); // the literal placeholder "base64" is not an image
  });

  it('treats a missing or unknown decision as NOT_SURE (safe default)', () => {
    expect(normalizeResult({ vsi: 3 }, '/x')?.decision.code).toBe('NOT_SURE');
    expect(normalizeResult({ decision: 'MAYBE' }, '/x')?.decision.code).toBe('NOT_SURE');
    expect(normalizeResult(null, '/x')).toBeNull();
  });
});

describe('decision helpers', () => {
  it('normalises decision spellings', () => {
    expect(normalizeDecisionCode('refer-urgent')).toBe('REFER_URGENT');
    expect(normalizeDecisionCode(' no referral ')).toBe('NO_REFERRAL');
    expect(normalizeDecisionCode('other')).toBeNull();
  });

  it('summary = highest priority: REFER_URGENT > REFER_REVIEW > NOT_SURE > RETAKE > NO_REFERRAL', () => {
    expect(summarizeDecisions(['NO_REFERRAL', 'RETAKE', 'REFER_REVIEW'])).toBe('REFER_REVIEW');
    expect(summarizeDecisions(['RETAKE', 'NO_REFERRAL'])).toBe('RETAKE');
    expect(summarizeDecisions(['NOT_SURE', 'RETAKE'])).toBe('NOT_SURE');
    expect(summarizeDecisions(['REFER_REVIEW', 'REFER_URGENT'])).toBe('REFER_URGENT');
    expect(summarizeDecisions([])).toBeNull();
  });
});

describe('normalizeScreening', () => {
  it('unwraps {screening, disclaimer, modelVersion, demoMode} and flags demo mode', () => {
    const s = normalizeScreening({
      screening: {
        id: 's1',
        patientId: 'p1',
        patient: { id: 'p1', babyCode: 'B-1', gaWeeks: 28, bwGrams: 1000 },
        pmaWeeks: 33,
        camera: 'neo',
        date: '2026-10-01T09:00:00.000Z',
        operator: { name: 'Asha' },
        images: [
          { id: 'i1', eye: 'od', url: '/api/images/i1', result: { ...apiResult, decision: { code: 'NO_REFERRAL', reasons: [] } } },
          { id: 'i2', eye: 'UNKNOWN', result: { ...apiResult, modelVersion: 'STUB', decision: { code: 'RETAKE', reasons: [] } } },
        ],
      },
      disclaimer: DISCLAIMER,
      modelVersion: 'STUB',
      demoMode: true,
    });
    expect(s.id).toBe('s1');
    expect(s.patient?.babyCode).toBe('B-1');
    expect(s.operator).toBe('Asha');
    expect(s.images.map((i) => i.eye)).toEqual(['OD', 'unknown']);
    expect(s.images[1]?.url).toBe('/api/images/i2');
    expect(s.summaryDecision).toBe('RETAKE'); // computed when the API omits it
    expect(s.demoMode).toBe(true);
    expect(s.disclaimer).toBe(DISCLAIMER);
  });

  it('prefers the API summary decision when present', () => {
    expect(normalizeScreening({ id: 's', summaryDecision: 'REFER_URGENT', images: [] }).summaryDecision).toBe('REFER_URGENT');
  });
});

describe('normalizePatientDetail', () => {
  it('reads vsiTrend from the envelope and sorts by PMA; screenings newest first', () => {
    const d = normalizePatientDetail({
      patient: { id: 'p1', babyCode: 'B-1' },
      screenings: [
        { id: 'a', date: '2026-09-01T00:00:00Z', images: [] },
        { id: 'b', date: '2026-09-29T00:00:00Z', images: [] },
      ],
      vsiTrend: [
        { date: '2026-09-29', pmaWeeks: 35, vsi: 4.4, screeningId: 'b' },
        { date: '2026-09-01', pmaWeeks: 31, vsi: 2.1, screeningId: 'a' },
        { date: '2026-09-15', pmaWeeks: 33, vsi: null },
      ],
    });
    expect(d.vsiTrend.map((t) => t.pmaWeeks)).toEqual([31, 35]);
    expect(d.screenings.map((s) => s.id)).toEqual(['b', 'a']);
    expect(d.screenings[0]?.patient?.babyCode).toBe('B-1');
  });

  it('keeps the trend in visit order when PMA is missing for some visits (PMA is optional)', () => {
    // Regression: the sort key mixed PMA weeks (~30-45) with "weeks since 1970" (~2900) for visits without PMA,
    // so every visit with a PMA sorted before every visit without one, whatever the dates.
    const d = normalizePatientDetail({
      patient: { id: 'p1', babyCode: 'B-1' },
      screenings: [],
      vsiTrend: [
        { date: '2026-09-01T12:00:00Z', pmaWeeks: null, vsi: 2.0, screeningId: 'a' },
        { date: '2026-09-15T12:00:00Z', pmaWeeks: 33, vsi: 3.0, screeningId: 'b' },
        { date: '2026-09-29T12:00:00Z', pmaWeeks: null, vsi: 4.0, screeningId: 'c' },
      ],
    });
    expect(d.vsiTrend.map((t) => t.screeningId)).toEqual(['a', 'b', 'c']);
  });

  it('marks trend points of STUB (demo) screenings, from the envelope trend and from the screenings', () => {
    const screenings = [
      { id: 'real', date: '2026-09-01T00:00:00Z', images: [{ id: 'i1', eye: 'OD', result: { ...apiResult, vsi: 3.5 } }] },
      {
        id: 'stub',
        date: '2026-09-15T00:00:00Z',
        images: [{ id: 'i2', eye: 'OD', result: { ...apiResult, modelVersion: 'STUB', demoMode: true } }],
      },
    ];
    const fromTrend = normalizePatientDetail({
      patient: { id: 'p1', babyCode: 'B-1' },
      screenings,
      vsiTrend: [
        { date: '2026-09-01', pmaWeeks: 31, vsi: 3.5, screeningId: 'real' },
        { date: '2026-09-15', pmaWeeks: 33, vsi: 5.8, screeningId: 'stub' },
        { date: '2026-09-29', pmaWeeks: 35, vsi: 6.0, screeningId: 'other', modelVersion: 'STUB' },
      ],
    });
    expect(fromTrend.vsiTrend.map((t) => [t.screeningId, t.demo])).toEqual([
      ['real', false],
      ['stub', true],
      ['other', true],
    ]);
    const fromScreenings = normalizePatientDetail({ patient: { id: 'p1', babyCode: 'B-1' }, screenings });
    expect(fromScreenings.vsiTrend.map((t) => [t.screeningId, t.demo])).toEqual([
      ['real', false],
      ['stub', true],
    ]);
  });
});

describe('misc normalisers', () => {
  it('eyes', () => {
    expect(normalizeEye('os')).toBe('OS');
    expect(normalizeEye('Right')).toBe('OD');
    expect(normalizeEye(undefined)).toBe('unknown');
  });

  it('image sources', () => {
    expect(toImageSrc('/api/images/1')).toBe('/api/images/1');
    expect(toImageSrc('https://x/y.png')).toBe('https://x/y.png');
    expect(toImageSrc('api/images/1/overlays/vessels')).toBe('/api/images/1/overlays/vessels');
    expect(toImageSrc('')).toBeNull();
    expect(toImageSrc(null)).toBeNull();
  });

  it('users', () => {
    expect(normalizeUser({ user: { id: 1, email: 'a@b', role: 'specialist' } })).toEqual({
      id: '1',
      email: 'a@b',
      name: null,
      role: 'SPECIALIST',
    });
    expect(normalizeUser({})).toBeNull();
  });

  it('health: stub mode means demo mode', () => {
    expect(normalizeHealth({ status: 'ok', ml: { mode: 'stub', model_version: 'STUB' } }, false)).toMatchObject({
      mode: 'stub',
      demoMode: true,
      modelVersion: 'STUB',
    });
    expect(normalizeHealth({ status: 'ok', mode: 'real', modelVersion: 'severity-effb3-2026.10.01' }, false).demoMode).toBe(false);
  });

  it('health: pipeline components, stub components, calibration and threshold notes only as reported', () => {
    const h = normalizeHealth(
      {
        status: 'ok',
        mode: 'real',
        modelVersion: 'severity-effb3-2026.10.26',
        ml: {
          reachable: true,
          components: { severity: true, vessel: true, disc: false, ridge: true, ood: true, bleeding: false, extra: true },
          stub_components: ['disc', 'bleeding', 7],
          calibrated: true,
          thresholds: { quality_tuned_on: 'val-2026-10', policy_tuned_on: '' },
        },
      },
      false,
    );
    expect(h.components).toEqual({ severity: true, vessel: true, disc: false, ridge: true, ood: true, bleeding: false });
    expect(h.stubComponents).toEqual(['disc', 'bleeding']);
    expect(h.calibrated).toBe(true);
    expect(h.mlReachable).toBe(true);
    expect(h.thresholds).toEqual({ qualityTunedOn: 'val-2026-10', policyTunedOn: null });

    const bare = normalizeHealth({ status: 'ok', mode: 'stub' }, true);
    expect(bare.components).toBeNull();
    expect(bare.stubComponents).toBeNull();
    expect(bare.calibrated).toBeNull();
    expect(bare.mlReachable).toBeNull();
    expect(bare.thresholds).toEqual({ qualityTunedOn: null, policyTunedOn: null });
    expect(normalizeHealth({ components: { severity: 'yes' } }, false).components).toBeNull();
  });

  it('model card: untrained when trained=false, STUB, or empty', () => {
    expect(normalizeModelCard({ trained: false, message: 'not trained yet' }).trained).toBe(false);
    expect(normalizeModelCard({ model_version: 'STUB', metrics: {} }).trained).toBe(false);
    expect(normalizeModelCard({}).trained).toBe(false);
    expect(normalizeModelCard({ model_version: 'severity-effb3-2026.10.01', metrics: { a: 1 } }).trained).toBe(true);
  });
});

describe('ROP signs (stage evidence)', () => {
  it('reads the ROP probability and the stage head’s own most likely class', () => {
    const r = normalizeResult({
      severity: { probs: { normal: 0.5, preplus: 0.4, plus: 0.1 }, rop_prob: 0.97, stage_probs: { none: 0.05, stage1: 0.1, stage2: 0.25, stage3: 0.6 } },
      decision: { code: 'NOT_SURE', reasons: [] },
    }, '/img');
    expect(r.ropSigns).toEqual({
      prob: 0.97,
      threshold: null,
      thresholdState: 'notStored',
      flag: null,
      stageProbs: { none: 0.05, stage1: 0.1, stage2: 0.25, stage3: 0.6 },
      likelyStage: 3,
      likelyStageProb: 0.6,
      estimatedStage: null,
    });
  });

  it('is empty when an older result has no such readings', () => {
    const r = normalizeResult({ severity: { probs: { normal: 1, preplus: 0, plus: 0 } }, decision: 'NO_REFERRAL' }, '/img');
    expect(r.ropSigns).toEqual({
      prob: null,
      threshold: null,
      thresholdState: 'notStored',
      flag: null,
      stageProbs: null,
      likelyStage: null,
      likelyStageProb: null,
      estimatedStage: null,
    });
  });

  /** Stage head whose top class is "no stage" (55%); stage 2 is the most probable of stages 1-3. */
  const sev = (extra) => ({
    probs: { normal: 0.9, preplus: 0.08, plus: 0.02 },
    stage_probs: { none: 0.55, stage1: 0.1, stage2: 0.3, stage3: 0.05 },
    ...extra,
  });
  const stage2 = { none: 0.2, stage1: 0.1, stage2: 0.61, stage3: 0.09 };

  it('derives the flag from the probability and the release threshold', () => {
    const likely = normalizeResult({ severity: sev({ rop_prob: 0.62, rop_threshold: 0.12, rop_flag: false }), decision: 'REFER_REVIEW' }, '/img');
    // the probability against the threshold wins over a stored flag
    expect(likely.ropSigns).toMatchObject({ prob: 0.62, threshold: 0.12, thresholdState: 'stored', flag: true });
    const unlikely = normalizeResult({ severity: sev({ rop_prob: 0.05, rop_threshold: 0.12 }), decision: 'NO_REFERRAL' }, '/img');
    expect(unlikely.ropSigns).toMatchObject({ prob: 0.05, threshold: 0.12, flag: false, estimatedStage: null });
    const atThreshold = normalizeResult({ severity: sev({ rop_prob: 0.12, rop_threshold: 0.12 }) }, '/img');
    expect(atThreshold.ropSigns.flag).toBe(true);
  });

  it('never picks a stage the stage head did not pick: likely ROP signs with "no stage" on top give no stage', () => {
    // Stage head: none 55% > stage 2 30%. The estimate must not say "stage 2" against the head's own top class.
    const unclear = normalizeResult({ severity: sev({ rop_prob: 0.62, rop_threshold: 0.12 }), decision: 'REFER_REVIEW' }, '/img');
    expect(unclear.ropSigns).toMatchObject({ flag: true, likelyStage: 0, likelyStageProb: 0.55, estimatedStage: null });
    // Stage head: stage 2 61% on top -> estimated stage 2 with that probability.
    const clear = normalizeResult({ severity: sev({ rop_prob: 0.62, rop_threshold: 0.12, stage_probs: stage2 }), decision: 'REFER_REVIEW' }, '/img');
    expect(clear.ropSigns).toMatchObject({ flag: true, likelyStage: 2, likelyStageProb: 0.61, estimatedStage: 2 });
    // Not flagged: no estimated stage even when the stage head's top class is a stage.
    const notFlagged = normalizeResult({ severity: sev({ rop_prob: 0.05, rop_threshold: 0.12, stage_probs: stage2 }), decision: 'NO_REFERRAL' }, '/img');
    expect(notFlagged.ropSigns).toMatchObject({ flag: false, likelyStage: 2, estimatedStage: null });
  });

  it('tells a threshold sent as null (no rule applied) from one never stored (older result)', () => {
    const ruleOff = normalizeResult({ severity: sev({ rop_prob: 0.3, rop_threshold: null, rop_flag: null }) }, '/img');
    expect(ruleOff.ropSigns).toMatchObject({ threshold: null, thresholdState: 'notApplied', flag: null });
    const older = normalizeResult({ severity: sev({ rop_prob: 0.3 }) }, '/img');
    expect(older.ropSigns).toMatchObject({ threshold: null, thresholdState: 'notStored', flag: null });
  });

  it('uses the service flag when there is no threshold, and accepts camelCase', () => {
    const r = normalizeResult({ severity: sev({ ropProb: 0.4, ropFlag: true, stage_probs: undefined, stageProbs: stage2 }) }, '/img');
    expect(r.ropSigns).toMatchObject({ prob: 0.4, threshold: null, flag: true, estimatedStage: 2 });
  });

  it('falls back to the ROP-signs decision reason for older results', () => {
    const reason = 'Signs of ROP (ridge or demarcation line) — specialist review advised';
    const r = normalizeResult({ severity: sev({ rop_prob: 0.3, stage_probs: stage2 }), decision: { code: 'REFER_REVIEW', reasons: [reason] } }, '/img');
    expect(r.ropSigns).toMatchObject({ flag: true, estimatedStage: 2 });
    const none = normalizeResult({ severity: sev({ rop_prob: 0.3 }), decision: { code: 'NO_REFERRAL', reasons: ['No referral signs'] } }, '/img');
    expect(none.ropSigns).toMatchObject({ flag: null, estimatedStage: null });
  });
});
