/** Hand-written request validators: messages, error shape (400 VALIDATION_ERROR with details) and edge cases. */
import { describe, expect, it } from 'vitest';
import { HttpError } from '../src/errors.js';
import {
  anything,
  FieldError,
  limitQuery,
  optionalCode,
  optionalDate,
  optionalNumber,
  parseId,
  string,
  validate,
} from '../src/validation.js';

/** The HttpError thrown by `fn` (fails the test when nothing is thrown). */
function thrown(fn) {
  try {
    fn();
  } catch (err) {
    return err;
  }
  throw new Error('expected an error');
}

describe('validate', () => {
  const fields = {
    name: string({ min: 1, max: 5 }),
    age: optionalNumber(0, 10, 'age'),
    extra: anything,
  };

  it('returns the parsed values', () => {
    expect(validate({ name: '  Ann ', age: '7', extra: [1] }, fields)).toEqual({ name: 'Ann', age: 7, extra: [1] });
  });

  it('lists every problem as 400 VALIDATION_ERROR details', () => {
    const err = thrown(() => validate({ name: 'too long', age: 11 }, fields));
    expect(err).toBeInstanceOf(HttpError);
    expect(err).toMatchObject({ status: 400, code: 'VALIDATION_ERROR', message: 'Some fields are missing or invalid.' });
    expect(err.details).toEqual([
      { path: 'name', message: 'Too big: expected string to have <=5 characters' },
      { path: 'age', message: 'age must be at most 10' },
    ]);
  });

  it('treats a missing body as an empty object', () => {
    const err = thrown(() => validate(undefined, fields));
    expect(err.details).toEqual([{ path: 'name', message: 'Invalid input: expected string, received undefined' }]);
  });

  it('lets unexpected errors through unchanged', () => {
    const boom = new Error('boom');
    expect(() =>
      validate({}, {
        x: () => {
          throw boom;
        },
      }),
    ).toThrow(boom);
  });
});

describe('string', () => {
  it('trims, lower-cases and checks length and pattern with custom messages', () => {
    expect(string({ lowerCase: true })('  MiXeD ')).toBe('mixed');
    expect(string({ trim: false })(' keep ')).toBe(' keep ');
    expect(() => string({ min: 1, minMessage: 'name is required' })('   ')).toThrow('name is required');
    expect(() => string({ pattern: /^[a-z]+$/, patternMessage: 'letters only' })('abc1')).toThrow('letters only');
    expect(() => string({ typeMessage: 'id is required' })(42)).toThrow('id is required');
    expect(() => string()(['a', 'b'])).toThrow('Invalid input: expected string, received array');
    expect(() => string()(null)).toThrow(FieldError);
  });

  it('reports every failed check of one field, like before', () => {
    const code = string({ min: 1, pattern: /^[A-Z]/, minMessage: 'code is required', patternMessage: 'starts with a capital' });
    const err = thrown(() => validate({ code: '   ' }, { code }));
    expect(err.details).toEqual([
      { path: 'code', message: 'code is required' },
      { path: 'code', message: 'starts with a capital' },
    ]);
  });

  it('optional strings accept undefined but not null', () => {
    expect(string({ optional: true })(undefined)).toBeUndefined();
    expect(() => string({ optional: true })(null)).toThrow(/received null/);
  });
});

describe('optionalNumber', () => {
  const pma = optionalNumber(22, 70, 'pmaWeeks');
  it('accepts numbers and numeric strings within the range', () => {
    expect(pma(22)).toBe(22);
    expect(pma(' 36.5 ')).toBe(36.5);
    expect(pma('70')).toBe(70);
  });
  it('treats blanks, "null" and "undefined" as not given', () => {
    for (const v of [undefined, null, '', '  ', 'null', 'undefined']) expect(pma(v)).toBeUndefined();
  });
  it('rejects non-numbers and values outside the range', () => {
    expect(() => pma('abc')).toThrow('pmaWeeks must be a number');
    expect(() => pma(true)).toThrow('pmaWeeks must be a number');
    expect(() => pma('Infinity')).toThrow('pmaWeeks must be a number');
    expect(() => pma(21.9)).toThrow('pmaWeeks must be at least 22');
    expect(() => pma('71')).toThrow('pmaWeeks must be at most 70');
  });
});

describe('optionalCode', () => {
  it('accepts short codes and ignores blanks', () => {
    expect(optionalCode(' retcam_envision ')).toBe('retcam_envision');
    expect(optionalCode('3nethra Neo-2.1')).toBe('3nethra Neo-2.1');
    expect(optionalCode('')).toBeUndefined();
    expect(optionalCode(undefined)).toBeUndefined();
  });
  it('rejects unsafe characters and long values', () => {
    expect(() => optionalCode('<script>')).toThrow(/Only letters, digits/);
    expect(() => optionalCode('x'.repeat(65))).toThrow(/<=64/);
  });
});

describe('optionalDate', () => {
  it('stores a plain date at 12:00 UTC and accepts ISO date-times', () => {
    expect(optionalDate('2026-01-10').toISOString()).toBe('2026-01-10T12:00:00.000Z');
    expect(optionalDate('2026-01-10T08:30:00Z').toISOString()).toBe('2026-01-10T08:30:00.000Z');
    expect(optionalDate('')).toBeUndefined();
  });
  it('rejects invalid dates and dates more than a day in the future', () => {
    expect(() => optionalDate('31/01/2026')).toThrow('date must be yyyy-mm-dd or an ISO date-time');
    expect(() => optionalDate('2999-01-01')).toThrow('date cannot be in the future');
    const tomorrowish = new Date(Date.now() + 12 * 3600 * 1000).toISOString();
    expect(optionalDate(tomorrowish).toISOString()).toBe(tomorrowish); // within the one-day tolerance
  });
});

describe('limitQuery', () => {
  const limit = limitQuery(20, 100);
  it('uses the default when missing and accepts whole numbers in range', () => {
    expect(limit(undefined)).toBe(20);
    expect(limit('1')).toBe(1);
    expect(limit('100')).toBe(100);
  });
  it('rejects 0, too large, fractions, text and repeated parameters', () => {
    expect(() => limit('0')).toThrow('Too small: expected number to be >=1');
    expect(() => limit('101')).toThrow('Too big: expected number to be <=100');
    expect(() => limit('2.5')).toThrow(/expected int/);
    expect(() => limit('abc')).toThrow(/received NaN/);
    expect(() => limit(['1', '2'])).toThrow(/received NaN/);
    expect(() => limit('')).toThrow(/>=1/);
  });
});

describe('parseId', () => {
  it('trims ids and rejects empty or over-long ones with 400 VALIDATION_ERROR', () => {
    expect(parseId(' abc ')).toBe('abc');
    for (const bad of ['', '   ', 'x'.repeat(65), undefined]) {
      const err = thrown(() => parseId(bad));
      expect(err).toMatchObject({ status: 400, code: 'VALIDATION_ERROR' });
      expect(err.details[0].path).toBe('');
    }
  });
});
