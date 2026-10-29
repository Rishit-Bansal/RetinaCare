import { describe, expect, it } from 'vitest';
import {
  cameraLabel,
  formatDate,
  formatDateTime,
  formatGrams,
  formatNumber,
  formatPercent,
  formatVsi,
  formatWeeks,
  humanizeKey,
  isDateOnly,
  todayIso,
} from './format';
import { parseOptionalNumber, validateBaby, validateVisit } from './validation';
import { safeNext, sectionFor } from './nav';
import { hasDemoMarker, resetDemoSignal, reportDemoSignal } from './demoStore';
import { ANALYSIS_STEPS } from './progress';

describe('format', () => {
  it('never invents values: missing numbers render as an em dash', () => {
    expect(formatNumber(null)).toBe('—');
    expect(formatNumber(Number.NaN)).toBe('—');
    expect(formatPercent(undefined)).toBe('—');
    expect(formatVsi(null)).toBe('—');
    expect(formatDate(null)).toBe('—');
    expect(formatDate('not a date')).toBe('—');
  });

  it('formats values', () => {
    expect(formatPercent(0.583)).toBe('58%'); // 0.583 * 100 = 58.3 -> 0 digits -> 58
    expect(formatPercent(0.5834, 1)).toBe('58.3%');
    expect(formatVsi(6.25)).toBe('6.3'); // toFixed(1) rounds half up here (6.25 is exact in binary)
    expect(formatWeeks(32)).toBe('32 weeks');
    expect(formatWeeks(32.5)).toBe('32.5 weeks');
    expect(formatGrams(1149.6)).toBe('1150 g');
    expect(formatDate('2026-10-05T10:00:00Z')).toBe('5 Oct 2026');
    expect(cameraLabel('neo')).toBe('3nethra Neo');
    expect(cameraLabel('mystery')).toBe('mystery');
  });

  it('today as yyyy-mm-dd in local time', () => {
    expect(todayIso(new Date(2026, 0, 9))).toBe('2026-01-09');
  });

  it('humanises card keys', () => {
    expect(humanizeKey('intended_use')).toBe('Intended use');
    expect(humanizeKey('auc_plus')).toBe('AUC plus');
    expect(humanizeKey('eceVal')).toBe('ECE val');
  });
});

describe('validation', () => {
  it('parses optional numbers', () => {
    expect(parseOptionalNumber('')).toBeUndefined();
    expect(parseOptionalNumber(' 27,5 ')).toBe(27.5);
    expect(parseOptionalNumber('abc')).toBeNaN();
  });

  it('validates the new-baby form', () => {
    expect(validateBaby({ babyCode: 'NICU-12', gaWeeks: '28', bwGrams: '950' })).toEqual({});
    expect(validateBaby({ babyCode: '', gaWeeks: '', bwGrams: '' })).toEqual({ babyCode: 'Enter a baby code.' });
    const e = validateBaby({ babyCode: '<script>', gaWeeks: '280', bwGrams: 'x' });
    expect(e.babyCode).toBeDefined();
    expect(e.gaWeeks).toBe('Enter a value between 20 and 44 weeks.');
    expect(e.bwGrams).toBe('Enter a number.');
  });

  it('validates the visit form', () => {
    const today = '2026-10-25';
    expect(validateVisit({ pmaWeeks: '34', camera: 'neo', date: '2026-10-25' }, today, 28)).toEqual({});
    // PMA and camera are optional; only the date is needed.
    expect(validateVisit({ pmaWeeks: '', camera: '', date: '' }, today)).toEqual({ date: 'Enter the visit date.' });
    expect(validateVisit({ pmaWeeks: '', camera: '', date: '2026-10-25' }, today)).toEqual({});
    expect(validateVisit({ pmaWeeks: '27', camera: 'neo', date: '2026-10-26' }, today, 28)).toEqual({
      pmaWeeks: 'PMA cannot be less than the gestational age at birth (28 weeks).',
      date: 'The visit date cannot be in the future.',
    });
  });
});

describe('safeNext (no open redirects)', () => {
  it.each([
    ['/screenings/1', '/screenings/1'],
    [null, '/'],
    ['https://evil.example', '/'],
    ['//evil.example', '/'],
    ['/\\evil.example', '/'],
  ])('%s -> %s', (input, expected) => {
    expect(safeNext(input)).toBe(expected);
  });
});

describe('demo signal', () => {
  it('detects STUB model versions and demoMode anywhere in a response', () => {
    expect(hasDemoMarker({ modelVersion: 'STUB' })).toBe(true);
    expect(hasDemoMarker({ screening: { images: [{ result: { model_version: 'stub' } }] } })).toBe(true);
    expect(hasDemoMarker({ demoMode: true })).toBe(true);
    expect(hasDemoMarker({ ml: { mode: 'stub' } })).toBe(true);
    expect(hasDemoMarker({ modelVersion: 'severity-effb3-2026.10.01', demoMode: false })).toBe(false);
    expect(hasDemoMarker(null)).toBe(false);
    resetDemoSignal();
    reportDemoSignal({ modelVersion: 'STUB' });
  });
});

describe('stepped progress', () => {
  it('uses the three steps from the spec, in order', () => {
    expect(ANALYSIS_STEPS).toEqual(['Checking photo', 'Reading vessels', 'Scoring']);
  });
});

describe('formatDateTime', () => {
  it('shows the local time for real timestamps but never for date-only visit dates (stored at 12:00 UTC)', () => {
    expect(isDateOnly('2026-10-29T12:00:00.000Z')).toBe(true);
    expect(isDateOnly('2026-10-29T04:37:05.100Z')).toBe(false);
    expect(formatDateTime('2026-10-29T12:00:00.000Z')).toBe(formatDate('2026-10-29T12:00:00.000Z'));
    const d = new Date('2026-10-29T04:37:05.100Z');
    const hhmm = `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`;
    expect(formatDateTime('2026-10-29T04:37:05.100Z')).toBe(`${formatDate('2026-10-29T04:37:05.100Z')}, ${hhmm}`);
    expect(formatDateTime(null)).toBe('—');
  });
});

describe('sectionFor (sidebar highlight)', () => {
  it('maps detail pages to their primary destination', () => {
    expect(sectionFor('/')?.label).toBe('Dashboard');
    expect(sectionFor('/patients')?.label).toBe('Babies');
    expect(sectionFor('/patients/p-1')?.label).toBe('Babies');
    expect(sectionFor('/patients/p-1/screen')?.label).toBe('New screening');
    expect(sectionFor('/screenings/new')?.label).toBe('New screening');
    expect(sectionFor('/screenings/s-1')?.label).toBe('Screening history');
    expect(sectionFor('/screenings/s-1/report')?.label).toBe('Screening history');
    expect(sectionFor('/history')?.label).toBe('Screening history');
    expect(sectionFor('/models')?.label).toBe('Models');
    expect(sectionFor('/settings')?.label).toBe('Settings');
    expect(sectionFor('/nope')).toBeNull();
  });
});
