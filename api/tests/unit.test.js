/**
 * Unit tests for pure helpers (no database, no HTTP). Expected values are hand-checked; the reasoning
 * is written next to each case.
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import PDFDocument from 'pdfkit';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { groupVisits, resolveRepoPath, visitDate } from '../scripts/seed.js';
import { ConfigError, loadConfig, REPO_ROOT } from '../src/config.js';
import { DECISION_CODES, DECISION_DISPLAY, DISCLAIMER } from '../src/constants.js';
import { summaryDecision } from '../src/services/decision.js';
import { normaliseDeclaredMime, sniffImageMime } from '../src/services/mime.js';
import {
  badgeWidth,
  fitRopSignsLines,
  fmt,
  MAX_THUMB,
  pct,
  photoTextColumn,
  ROP_TEXT_SIZE,
  ropSignsLine,
  ropSignsReading,
  ropSignsWording,
  setupFonts,
  vsiZoneLabel,
} from '../src/services/report.js';
import { decodeOverlay, md5Hex, safeOriginalName } from '../src/services/screenings.js';
import { overlayKeys, resultEnvelope, vsiTrend } from '../src/services/serialize.js';
import { InvalidStorageKeyError, LocalStorage, StorageNotFoundError } from '../src/storage/local.js';
import { FieldError, normaliseEye, optionalNumber, parseEyes } from '../src/validation.js';
import { makeFakeJpeg, makePng } from './helpers/fixtures.js';

describe('summaryDecision (priority REFER_URGENT > REFER_REVIEW > NOT_SURE > RETAKE > NO_REFERRAL)', () => {
  it.each([
    // one urgent photo outranks everything else
    [['NO_REFERRAL', 'REFER_URGENT', 'RETAKE'], 'REFER_URGENT'],
    // review outranks not-sure, retake and no-referral
    [['NOT_SURE', 'REFER_REVIEW', 'NO_REFERRAL'], 'REFER_REVIEW'],
    // not-sure outranks retake
    [['RETAKE', 'NOT_SURE'], 'NOT_SURE'],
    // a retake outranks a reassuring result: the visit is not complete
    [['NO_REFERRAL', 'RETAKE'], 'RETAKE'],
    [['NO_REFERRAL', 'NO_REFERRAL'], 'NO_REFERRAL'],
    [['NO_REFERRAL'], 'NO_REFERRAL'],
    // unknown codes fail safe as NOT_SURE (which outranks NO_REFERRAL)
    [['NO_REFERRAL', 'SOMETHING_NEW'], 'NOT_SURE'],
    // empty list fails safe as NOT_SURE
    [[], 'NOT_SURE'],
  ])('%j -> %s', (codes, expected) => {
    expect(summaryDecision(codes)).toBe(expected);
  });
});

describe('image type sniffing', () => {
  it('recognises PNG and JPEG magic bytes and rejects other content', () => {
    expect(sniffImageMime(makePng(2, 2))).toBe('image/png');
    expect(sniffImageMime(makeFakeJpeg())).toBe('image/jpeg');
    expect(sniffImageMime(Buffer.from('GIF89a....'))).toBeNull();
    expect(sniffImageMime(Buffer.from([0xff, 0xd8]))).toBeNull(); // too short for the 3-byte JPEG signature
  });

  it('normalises browser MIME spellings', () => {
    expect(normaliseDeclaredMime('image/JPG')).toBe('image/jpeg');
    expect(normaliseDeclaredMime('image/pjpeg')).toBe('image/jpeg');
    expect(normaliseDeclaredMime(undefined)).toBe('');
  });
});

describe('overlay decoding', () => {
  it('decodes base64 PNG and data URLs, ignores empty / non-image payloads', () => {
    const png = makePng(4, 4);
    expect(decodeOverlay(png.toString('base64'))?.data.equals(png)).toBe(true);
    expect(decodeOverlay(`data:image/png;base64,${png.toString('base64')}`)?.mime).toBe('image/png');
    expect(decodeOverlay('')).toBeNull();
    expect(decodeOverlay(null)).toBeNull();
    expect(decodeOverlay(Buffer.from('not an image').toString('base64'))).toBeNull();
  });

  it('md5 of "abc" is the RFC 1321 test vector', () => {
    expect(md5Hex(Buffer.from('abc'))).toBe('900150983cd24fb0d6963f7d28e17f72');
  });

  it('strips directories and control characters from upload names', () => {
    expect(safeOriginalName('C:\\fakepath\\eye\u0001.png', 'x')).toBe('eye.png');
    expect(safeOriginalName('../../etc/passwd', 'x')).toBe('passwd');
    expect(safeOriginalName('', 'fallback.png')).toBe('fallback.png');
  });
});

describe('result envelope', () => {
  it('always carries the disclaimer and the newest model version', () => {
    expect(resultEnvelope(['v2', 'v1'])).toEqual({ disclaimer: DISCLAIMER, modelVersion: 'v2' });
    expect(resultEnvelope([])).toEqual({ disclaimer: DISCLAIMER, modelVersion: null });
  });

  it('adds demoMode only when a STUB result is present', () => {
    expect(resultEnvelope(['STUB'])).toEqual({ disclaimer: DISCLAIMER, modelVersion: 'STUB', demoMode: true });
    expect(resultEnvelope(['v1', 'STUB']).demoMode).toBe(true);
    expect('demoMode' in resultEnvelope(['v1'])).toBe(false);
  });

  it('reads overlay storage keys from stored evidence', () => {
    expect(overlayKeys({ overlays: { vessels: 'a/b.png', ridge: null, gradcam: '' } })).toEqual({
      vessels: 'a/b.png',
      ridge: null,
      gradcam: null,
    });
    expect(overlayKeys(null)).toEqual({ vessels: null, ridge: null, gradcam: null });
  });
});

describe('vsiTrend', () => {
  const r = (vsi, decision = 'NO_REFERRAL', flag = false) => ({ vsi, decision, ood: { flag } });
  it('takes the highest usable VSI per screening, oldest first, skipping RETAKE / OOD / missing', () => {
    const points = vsiTrend([
      {
        id: 's2',
        date: '2026-02-10T00:00:00.000Z',
        pmaWeeks: 36,
        // 8.0 is a RETAKE and 9.0 is flagged unusual -> both ignored; max usable = 4.5 (OS)
        images: [
          { eye: 'OD', result: r(3.0) },
          { eye: 'OS', result: r(4.5) },
          { eye: 'OD', result: r(8.0, 'RETAKE') },
          { eye: 'OS', result: r(9.0, 'NOT_SURE', true) },
        ],
      },
      { id: 's1', date: '2026-02-01T00:00:00.000Z', pmaWeeks: 35, images: [{ eye: 'OD', result: r(2.5) }] },
      // no usable result -> no point
      { id: 's3', date: '2026-02-20T00:00:00.000Z', pmaWeeks: 37, images: [{ eye: 'OD', result: r(null) }] },
    ]);
    expect(points).toEqual([
      { screeningId: 's1', date: '2026-02-01T00:00:00.000Z', pmaWeeks: 35, vsi: 2.5, eye: 'OD' },
      { screeningId: 's2', date: '2026-02-10T00:00:00.000Z', pmaWeeks: 36, vsi: 4.5, eye: 'OS' },
    ]);
  });
});

describe('request validation helpers', () => {
  it('parses eyes as JSON array or comma list aligned with the files', () => {
    expect(parseEyes('["OD","os","unknown"]', 3)).toEqual(['OD', 'OS', 'UNKNOWN']);
    expect(parseEyes('OD,OS', 2)).toEqual(['OD', 'OS']);
    expect(parseEyes(undefined, 2)).toEqual(['UNKNOWN', 'UNKNOWN']);
    expect(() => parseEyes('["OD"]', 2)).toThrow(/1 entries but 2/);
    expect(() => parseEyes('["XX"]', 1)).toThrow(/OD, OS or unknown/);
    expect(() => parseEyes('[oops', 1)).toThrow(/JSON array/);
  });

  it('normalises eye spellings', () => {
    expect(normaliseEye('right')).toBe('OD');
    expect(normaliseEye('L')).toBe('OS');
    expect(normaliseEye('')).toBe('UNKNOWN');
    expect(normaliseEye(5)).toBeNull();
  });

  it('optionalNumber accepts numeric strings, treats blanks as missing and enforces the range', () => {
    const s = optionalNumber(20, 45, 'gaWeeks');
    expect(s('31.5')).toBe(31.5);
    expect(s('')).toBeUndefined();
    expect(s(null)).toBeUndefined();
    expect(() => s('abc')).toThrow(FieldError);
    expect(() => s(19.9)).toThrow('gaWeeks must be at least 20');
    expect(s(45)).toBe(45);
  });
});

describe('config', () => {
  it('applies the documented defaults', () => {
    const c = loadConfig({ NODE_ENV: 'development' });
    expect(c.port).toBe(4000);
    expect(c.databaseFile).toBe(path.resolve(REPO_ROOT, 'data/app.sqlite'));
    expect(c.mlUrl).toBe('http://127.0.0.1:8000');
    expect(c.storageDir).toBe(path.resolve(REPO_ROOT, 'data/uploads'));
    expect(c.corsOrigins).toEqual(['http://localhost:5173']);
    expect(c.jwtSecretIsDefault).toBe(true);
    expect(c.cookieSecure).toBe(false);
    expect(c.logLevel).toBe('info');
    expect(loadConfig({ NODE_ENV: 'test' }).logLevel).toBe('silent');
  });

  it('reads values from the environment (blank values mean "not set")', () => {
    const c = loadConfig({
      PORT: '4100',
      DATABASE_FILE: ':memory:',
      ML_URL: 'http://ml.local:9000/',
      CORS_ORIGIN: 'http://a.test, http://b.test',
      COOKIE_SECURE: '1',
      JWT_TTL_HOURS: '1.5',
      STORAGE_DIR: '   ',
    });
    expect(c.port).toBe(4100);
    expect(c.databaseFile).toBe(':memory:');
    expect(c.mlUrl).toBe('http://ml.local:9000');
    expect(c.corsOrigins).toEqual(['http://a.test', 'http://b.test']);
    expect(c.cookieSecure).toBe(true);
    expect(c.jwtTtlHours).toBe(1.5);
    expect(c.storageDir).toBe(path.resolve(REPO_ROOT, 'data/uploads'));
  });

  it('requires JWT_SECRET in production and makes cookies secure there', () => {
    expect(() => loadConfig({ NODE_ENV: 'production' })).toThrow(ConfigError);
    const c = loadConfig({ NODE_ENV: 'production', JWT_SECRET: 'x'.repeat(32) });
    expect(c.cookieSecure).toBe(true);
    expect(c.jwtSecretIsDefault).toBe(false);
  });

  it('rejects invalid values and lists every problem', () => {
    expect(() => loadConfig({ PORT: 'abc' })).toThrow(/PORT/);
    expect(() => loadConfig({ ML_URL: 'ftp://x' })).toThrow(/ML_URL/);
    expect(() => loadConfig({ JWT_SECRET: 'short' })).toThrow(/JWT_SECRET/);
    expect(() => loadConfig({ PORT: '70000', LOG_LEVEL: 'loud' })).toThrow(/PORT.*LOG_LEVEL/);
  });

  it('does not trust X-Forwarded-For unless TRUST_PROXY is set', () => {
    expect(loadConfig({}).trustProxy).toBe(false);
    expect(loadConfig({ TRUST_PROXY: 'false' }).trustProxy).toBe(false);
    expect(loadConfig({ TRUST_PROXY: '1' }).trustProxy).toBe(1);
    expect(loadConfig({ TRUST_PROXY: 'true' }).trustProxy).toBe(true);
    expect(loadConfig({ TRUST_PROXY: '10.0.0.0/8, loopback' }).trustProxy).toBe('10.0.0.0/8, loopback');
  });
});

describe('LocalStorage', () => {
  let dir;
  let storage;
  beforeEach(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'rop-storage-'));
    storage = new LocalStorage(dir);
  });
  afterEach(() => fs.rmSync(dir, { recursive: true, force: true }));

  it('puts, gets, streams and deletes objects', async () => {
    const data = Buffer.from('hello');
    await storage.put('a/b/c.txt', data);
    expect(await storage.exists('a/b/c.txt')).toBe(true);
    expect((await storage.get('a/b/c.txt')).toString()).toBe('hello');
    const { stream, size } = await storage.stream('a/b/c.txt');
    expect(size).toBe(5);
    const chunks = [];
    for await (const c of stream) chunks.push(c);
    expect(Buffer.concat(chunks).toString()).toBe('hello');
    await storage.delete('a/b/c.txt');
    expect(await storage.exists('a/b/c.txt')).toBe(false);
    expect(fs.existsSync(path.join(dir, 'a'))).toBe(false); // empty parents removed
    await expect(storage.get('a/b/c.txt')).rejects.toBeInstanceOf(StorageNotFoundError);
    await expect(storage.stream('a/b/c.txt')).rejects.toBeInstanceOf(StorageNotFoundError);
    await expect(storage.delete('a/b/c.txt')).resolves.toBeUndefined(); // deleting twice is fine
  });

  it('rejects keys that could escape the root', async () => {
    for (const key of ['../x', 'a/../../x', '/abs', 'a\\b', '', 'a//b']) {
      await expect(storage.put(key, Buffer.from('x'))).rejects.toBeInstanceOf(InvalidStorageKeyError);
    }
  });
});

/** WCAG 2.x relative luminance and contrast ratio (https://www.w3.org/TR/WCAG21/#dfn-contrast-ratio). */
function luminance(hex) {
  const [r, g, b] = [1, 3, 5].map((i) => {
    const c = parseInt(hex.slice(i, i + 2), 16) / 255;
    return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}
function contrast(a, b) {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return (hi + 0.05) / (lo + 0.05);
}

describe('PDF decision badge colours (WCAG AA)', () => {
  it('reference values: black on white is 21:1, white on the old amber #B7791F fails AA', () => {
    expect(contrast('#000000', '#FFFFFF')).toBeCloseTo(21, 5);
    expect(contrast('#FFFFFF', '#B7791F')).toBeLessThan(4.5);
  });

  it.each(DECISION_CODES)('%s badge text/fill contrast is at least 4.5:1', (code) => {
    const { color, textColor } = DECISION_DISPLAY[code];
    expect(contrast(textColor, color)).toBeGreaterThanOrEqual(4.5);
  });
});

describe('report formatting helpers', () => {
  it('formats numbers and percentages, n/a for missing', () => {
    expect(fmt(1.23456, 2)).toBe('1.23');
    expect(fmt(null)).toBe('n/a');
    expect(fmt(5.25, 1, ' px')).toBe('5.3 px'); // 5.25 rounds half up to 5.3 in toFixed for this binary value
    expect(pct(0.875)).toBe('88%'); // 87.5 rounds to 88
    expect(pct(undefined)).toBe('n/a');
  });

  it('places a VSI in the nearest-grade zone (anchors 1 / 5 / 9, boundaries 3 and 7)', () => {
    expect(vsiZoneLabel(1)).toBe('normal');
    expect(vsiZoneLabel(2.99)).toBe('normal');
    expect(vsiZoneLabel(3)).toBe('pre-plus');
    expect(vsiZoneLabel(6.99)).toBe('pre-plus');
    expect(vsiZoneLabel(7)).toBe('plus');
    expect(vsiZoneLabel(9)).toBe('plus');
  });
});

describe('report ROP-signs line', () => {
  /** Stage head with stage 2 on top (45%). */
  const STAGES = { none: 0.2, stage1: 0.25, stage2: 0.45, stage3: 0.1 };
  /** Stage head with "no stage" on top (55%), stage 2 second. */
  const NONE_TOP = { none: 0.55, stage1: 0.1, stage2: 0.3, stage3: 0.05 };
  const ROP_REASON = 'Signs of ROP (ridge or demarcation line) — specialist review advised';
  const result = (severity, decision = 'NO_REFERRAL', reasons = [], modelVersion = 'severity-effb3-2026.10.29') => ({
    decision,
    reasons,
    modelVersion,
    severity: { stage_probs: STAGES, ...severity },
  });

  it('likely: probability at or above the stored threshold, with the stage head’s own top class and its probability', () => {
    expect(ropSignsReading({ rop_prob: 0.12, rop_threshold: 0.12, stage_probs: STAGES }, [])).toEqual({
      prob: 0.12,
      threshold: 0.12,
      thresholdState: 'stored',
      flag: true,
      likelyStage: 2,
      likelyStageProb: 0.45,
      estimatedStage: 2,
    });
    expect(ropSignsLine(result({ rop_prob: 0.62, rop_threshold: 0.12, rop_flag: true }, 'REFER_REVIEW'))).toBe(
      'Signs of ROP: likely (62%) · Stage 2 — rough estimate (stage head 45%)',
    );
    // stage 3 is "stage 3 or worse"; the stage head may also come as a [none, 1, 2, 3] array
    expect(ropSignsLine(result({ rop_prob: 0.9, rop_threshold: 0.12, stage_probs: [0.1, 0.1, 0.2, 0.6] }, 'REFER_URGENT'))).toBe(
      'Signs of ROP: likely (90%) · Stage 3 or worse — rough estimate (stage head 60%)',
    );
  });

  it('likely with "no stage" as the stage head’s top class (or no stage head) is "stage unclear", never a stage it did not pick', () => {
    const r = result({ rop_prob: 0.62, rop_threshold: 0.12, stage_probs: NONE_TOP }, 'REFER_REVIEW');
    expect(ropSignsReading(r.severity, [])).toMatchObject({ flag: true, likelyStage: 0, likelyStageProb: 0.55, estimatedStage: null });
    expect(ropSignsLine(r)).toBe('Signs of ROP: likely (62%) · Stage unclear — specialist to decide');
    expect(ropSignsLine(result({ rop_prob: 0.62, rop_threshold: 0.12, stage_probs: null }, 'REFER_REVIEW'))).toBe(
      'Signs of ROP: likely (62%) · Stage unclear — specialist to decide',
    );
  });

  it('not detected reassures only with "no referral"', () => {
    const home = result({ rop_prob: 0.04, rop_threshold: 0.12, rop_flag: false, stage_probs: NONE_TOP });
    expect(ropSignsLine(home)).toBe('Signs of ROP: not detected (4%) · No ROP stage suggested');
    expect(ropSignsWording(home).tone).toBe('ok');
    // the stage head's top class is a stage: no "No ROP stage" against it
    expect(ropSignsLine(result({ rop_prob: 0.04, rop_threshold: 0.12 }))).toBe('Signs of ROP: not detected (4%)');
  });

  it.each(['REFER_URGENT', 'REFER_REVIEW', 'NOT_SURE'])('not detected next to %s is neutral and never says "no ROP stage"', (code) => {
    // e.g. REFER_URGENT from the plus rule while the ROP head stays at 5%
    const r = result({ rop_prob: 0.05, rop_threshold: 0.12, stage_probs: NONE_TOP }, code);
    expect(ropSignsWording(r).tone).toBe('neutral');
    expect(ropSignsLine(r)).toBe(
      'Signs of ROP: not detected (5%) · Ridge or demarcation line not detected by the model — the specialist still checks the stage',
    );
    expect(ropSignsLine(r)).not.toMatch(/No ROP stage|not likely|unlikely/i);
  });

  it('unknown: demo mode, a rule that did not apply, an older result and no ROP head are told apart', () => {
    // stub: rop_prob set, threshold and flag null -> no reading; the placeholder number is not shown
    expect(ropSignsLine(result({ rop_prob: 0.3, rop_threshold: null, rop_flag: null }, 'NO_REFERRAL', [], 'STUB'))).toBe(
      'Signs of ROP: unknown · Demo mode: no ROP reading',
    );
    // newer result, key present but null: the ROP rule did not apply
    expect(ropSignsReading({ rop_prob: 0.3, rop_threshold: null, rop_flag: null }, []).thresholdState).toBe('notApplied');
    expect(ropSignsLine(result({ rop_prob: 0.3, rop_threshold: null, rop_flag: null }))).toBe(
      'Signs of ROP: unknown (30%) · No review threshold applies',
    );
    // older stored row: no such key at all
    expect(ropSignsReading({ rop_prob: 0.3 }, []).thresholdState).toBe('notStored');
    expect(ropSignsLine(result({ rop_prob: 0.3 }))).toBe('Signs of ROP: unknown (30%) · Older result: no threshold stored');
    expect(ropSignsLine(result({}))).toBe('Signs of ROP: unknown · No reading from this model');
  });

  it('older results whose reasons name ROP signs read as likely; a retake is not read', () => {
    expect(ropSignsLine(result({ rop_prob: 0.3 }, 'REFER_REVIEW', [ROP_REASON]))).toBe(
      'Signs of ROP: likely (30%) · Stage 2 — rough estimate (stage head 45%)',
    );
    expect(ropSignsLine(result({ rop_prob: 0.62, rop_threshold: 0.12 }, 'RETAKE'))).toBe(
      'Signs of ROP: not read · The photo must be retaken first',
    );
  });

  it('every ROP-signs line fits next to the widest decision badge (measured with pdfkit widthOfString)', () => {
    const doc = new PDFDocument({ autoFirstPage: false });
    const fonts = setupFonts(doc);
    expect(fonts.unicode).toBe(true); // the bundled DejaVu Sans the report is drawn with
    const badges = DECISION_CODES.map((code) => [code, badgeWidth(doc, fonts, code, 8.5)]);
    const [widestCode, widest] = badges.reduce((a, b) => (b[1] > a[1] ? b : a));
    expect(widestCode).toBe('REFER_REVIEW');
    // the text column is narrowest with the largest thumbnails
    const width = photoTextColumn(MAX_THUMB).colW - widest - 8;
    const fits = (s, bold) => {
      doc.font(bold ? fonts.bold : fonts.regular).fontSize(ROP_TEXT_SIZE);
      return doc.widthOfString(s) <= width;
    };
    // the longest variant of each wording: 100% chances, "stage 3 or worse", every unknown reason
    const cases = [
      result({ rop_prob: 1, rop_threshold: 0.12, stage_probs: [0, 0, 0, 1] }, 'REFER_REVIEW'),
      result({ rop_prob: 1, rop_threshold: 0.12, stage_probs: NONE_TOP }, 'REFER_REVIEW'),
      result({ rop_prob: 0.99, rop_threshold: 1, stage_probs: NONE_TOP }, 'REFER_REVIEW'),
      result({ rop_prob: 0.99, rop_threshold: 1, stage_probs: NONE_TOP }, 'NOT_SURE'),
      result({ rop_prob: 0.99, rop_threshold: 1, stage_probs: NONE_TOP }),
      result({ rop_prob: 1, rop_threshold: null, rop_flag: null }, 'REFER_REVIEW'),
      result({ rop_prob: 1 }, 'REFER_REVIEW'),
      result({ rop_prob: 1, rop_threshold: null, rop_flag: null }, 'REFER_REVIEW', [], 'STUB'),
      result({}, 'REFER_REVIEW'),
      result({ rop_prob: 1, rop_threshold: 0.12 }, 'RETAKE'),
    ];
    for (const r of cases) {
      const lines = fitRopSignsLines(doc, fonts, r, width);
      expect(fits(lines.reading, true), lines.reading).toBe(true);
      if (lines.note) expect(fits(lines.note, false), lines.note).toBe(true);
    }
    // the long forms that need it fall back to the shorter wording, keeping the stage and its probability
    const stage3 = fitRopSignsLines(doc, fonts, cases[0], width);
    expect(stage3.note).toMatch(/^Stage 3 or worse — rough est(imate|\.) \(100%\)$/);
    expect(fitRopSignsLines(doc, fonts, cases[2], width).note).toMatch(/specialist still checks the stage$/i);
    // next to the narrow "Refer urgently" badge the full wording is kept
    const roomy = photoTextColumn(MAX_THUMB).colW - badgeWidth(doc, fonts, 'REFER_URGENT', 8.5) - 8;
    expect(fitRopSignsLines(doc, fonts, result({ rop_prob: 0.62, rop_threshold: 0.12 }, 'REFER_URGENT'), roomy).note).toBe(
      'Stage 2 — rough estimate (stage head 45%)',
    );
  });
});
describe('seed helpers', () => {
  const e = (babyCode, pmaWeeks, camera = 'neo') => ({
    entry: { path: `data/x/${babyCode}-${pmaWeeks}.png`, babyCode, pmaWeeks, camera },
  });

  it('groups a baby’s photos into visits by PMA and camera, at most 4 per screening', () => {
    const items = [e('A', 35), e('A', 35), e('A', 36), e('B', 35), ...Array.from({ length: 5 }, () => e('C', 40))];
    const groups = groupVisits(items).map((g) => g.map((x) => `${x.entry.babyCode}${x.entry.pmaWeeks}`));
    // A35 x2 | A36 | B35 | C40 x4 | C40 x1  (5 photos of one visit split into 4 + 1)
    expect(groups).toEqual([['A35', 'A35'], ['A36'], ['B35'], ['C40', 'C40', 'C40', 'C40'], ['C40']]);
  });

  it('spaces visits one week apart per PMA week, latest PMA = now', () => {
    const now = new Date('2026-03-01T00:00:00Z');
    // max PMA 37, entry PMA 35 -> 2 weeks earlier = 2026-02-15
    expect(visitDate({ path: 'p', babyCode: 'A', pmaWeeks: 35 }, 37, now).toISOString()).toBe('2026-02-15T00:00:00.000Z');
    expect(visitDate({ path: 'p', babyCode: 'A', pmaWeeks: null }, 37, now)).toBe(now);
    expect(visitDate({ path: 'p', babyCode: 'A', date: '2026-01-02' }, null, now).toISOString().slice(0, 10)).toBe('2026-01-02');
  });

  it('only resolves paths inside the repository', () => {
    expect(resolveRepoPath('data/interim/x.png', '/repo')).toBe(path.resolve('/repo', 'data/interim/x.png'));
    expect(resolveRepoPath('../outside.png', '/repo')).toBeNull();
  });
});
