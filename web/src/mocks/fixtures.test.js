import { describe, expect, it } from 'vitest';
import { fnv1a, minimalPdf, prng, stubResult } from './fixtures';
import { MockDb, seedMockDb } from './db';

describe('mock fixtures', () => {
  it('fnv1a matches the reference value for "a"', () => {
    // FNV-1a 32-bit: (0x811c9dc5 ^ 0x61) * 0x01000193 mod 2^32 = 0xe40c292c
    expect(fnv1a('a')).toBe(0xe40c292c);
  });

  it('prng is deterministic and in [0, 1)', () => {
    const a = prng(42);
    const b = prng(42);
    const xs = Array.from({ length: 5 }, () => a());
    expect(xs).toEqual(Array.from({ length: 5 }, () => b()));
    expect(xs.every((x) => x >= 0 && x < 1)).toBe(true);
  });

  it('stub results are labelled STUB / demo and internally consistent (VSI = 1 + 4 (p1 + 2 p2))', () => {
    for (const seed of ['a', 'b', 'c', 'd', 'e', 'f']) {
      const r = stubResult(seed, { imageId: 'i1' });
      expect(r.modelVersion).toBe('STUB');
      expect(r.demoMode).toBe(true);
      const p = r.probs;
      expect(p.normal + p.preplus + p.plus).toBeCloseTo(1, 2);
      expect(r.vsi).toBeCloseTo(1 + 4 * (p.preplus + 2 * p.plus), 2);
      expect(r.vsi).toBeGreaterThanOrEqual(1);
      expect(r.vsi).toBeLessThanOrEqual(9);
    }
    // Hand check of the formula: P = (0.10, 0.30, 0.60) -> 1 + 4 * (0.30 + 1.20) = 7.0
    expect(1 + 4 * (0.3 + 2 * 0.6)).toBeCloseTo(7, 10);
  });

  it('a forced quality failure gives RETAKE with reasons', () => {
    const r = stubResult('x', { imageId: 'i', qualityFail: true });
    expect(r.decision).toMatchObject({ code: 'RETAKE' });
    expect(r.quality?.ok).toBe(false);
    expect(r.quality?.reasons?.length).toBeGreaterThan(0);
  });

  it('produces a structurally valid PDF', () => {
    const text = new TextDecoder().decode(minimalPdf(['Title (demo)', 'Screening support only. Not a diagnosis.']));
    expect(text.startsWith('%PDF-1.4')).toBe(true);
    expect(text.trimEnd().endsWith('%%EOF')).toBe(true);
    const startxref = Number(/startxref\n(\d+)/.exec(text)?.[1]);
    expect(text.slice(startxref, startxref + 4)).toBe('xref');
    expect(text).toContain('Title \\(demo\\)');
  });

  it('seeded database: summary decision priority and VSI trend (oldest first, readable photos only)', () => {
    const db = seedMockDb(new MockDb());
    expect(db.patients.map((p) => p.babyCode)).toEqual(['BABY-001', 'BABY-002', 'BABY-003']);
    const trend = db.vsiTrend('p-1');
    expect(trend.map((t) => t.pmaWeeks)).toEqual([31, 33, 35]);
    const s = db.findScreening('s-1');
    expect(s).toBeDefined();
    if (s) {
      s.images[0].result = { ...s.images[0].result, decision: { code: 'RETAKE', reasons: [] } };
      s.images[1].result = { ...s.images[1].result, decision: { code: 'NO_REFERRAL', reasons: [] } };
      expect(db.summaryDecision(s)).toBe('RETAKE');
    }
  });
});

describe('mock database serialisation (images the page can load)', () => {
  it('hands out seeded photos and placeholder overlays as data: URLs, keeping the stored storage URLs', () => {
    const db = seedMockDb(new MockDb());
    const s = db.serializeScreening(db.findScreening('s-1'));
    expect(s.modelVersion).toBe('STUB');
    expect(s.demoMode).toBe(true);
    const im = s.images[0];
    expect(im.url.startsWith('data:image/svg+xml')).toBe(true);
    expect(im.result.evidence.overlays.vessels.startsWith('data:image/svg+xml')).toBe(true);
    expect(decodeURIComponent(im.result.evidence.overlays.gradcam)).toContain('Demo overlay (gradcam)');
    expect(im.result.evidence.overlays.ridge).toBeNull();
    // The stored result keeps the API's URL shape.
    expect(db.findScreening('s-1').images[0].result.evidence.overlays.vessels).toBe('/api/images/s-1-i1/overlays/vessels');
  });
});
