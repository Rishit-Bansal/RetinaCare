import { describe, expect, it } from 'vitest';
import { asCiValue, formatCardNumber, formatCi, isMetricRecord, isRecordArray, orderedKeys, scalarText, unionKeys } from './modelCard';

describe('model card rendering helpers (format what is in the file, add nothing)', () => {
  it('orders well-known sections first and hides control keys', () => {
    const card = { zeta: 1, limitations: [], trained: true, metrics: {}, intended_use: 'x', disclaimer: 'd', message: null };
    expect(orderedKeys(card)).toEqual(['intended_use', 'metrics', 'limitations', 'zeta']);
  });

  it('recognises metric values with and without confidence intervals', () => {
    expect(asCiValue(0.91)).toEqual({ value: 0.91, low: null, high: null, n: null });
    expect(asCiValue({ value: 0.91, ci_low: 0.88, ci_high: 0.94 })).toEqual({ value: 0.91, low: 0.88, high: 0.94, n: null });
    expect(asCiValue({ estimate: 0.7, ci: [0.6, 0.8], n: 120 })).toEqual({ value: 0.7, low: 0.6, high: 0.8, n: 120 });
    expect(asCiValue({ mean: 0.5, lower: 0.4, upper: 0.6 })).toEqual({ value: 0.5, low: 0.4, high: 0.6, n: null });
    // Not a metric: extra non-metric keys, or no value.
    expect(asCiValue({ value: 1, dataset: 'czech' })).toBeNull();
    expect(asCiValue({ ci: [0, 1] })).toBeNull();
    expect(asCiValue('0.9')).toBeNull();
  });

  it('formats numbers as found: integers as-is, up to 3 decimals, trailing zeros removed', () => {
    expect(formatCardNumber(120)).toBe('120');
    expect(formatCardNumber(0.9)).toBe('0.9');
    expect(formatCardNumber(0.91234)).toBe('0.912');
    expect(formatCardNumber(0.1005)).toBe('0.101'); // 0.1005.toFixed(3) = "0.101" (binary rounding)
  });

  it('formats a CI as "value (95% CI low–high; n = N)"', () => {
    expect(formatCi({ value: 0.912, low: 0.88, high: 0.94, n: 120 })).toBe('0.912 (95% CI 0.88–0.94; n = 120)');
    expect(formatCi({ value: 0.5, low: null, high: null, n: null })).toBe('0.5');
  });

  it('classifies values for table rendering', () => {
    expect(isMetricRecord({ auc: 0.9, ece: { value: 0.03, ci_low: 0.02, ci_high: 0.05 } })).toBe(true);
    expect(isMetricRecord({ auc: 0.9, notes: 'x' })).toBe(false);
    expect(isMetricRecord({})).toBe(false);
    expect(isRecordArray([{ dataset: 'czech', auc: 0.8 }, { dataset: 'farfum', auc: 0.7, n: 3 }])).toBe(true);
    expect(isRecordArray([{ nested: { a: 'b' } }])).toBe(false);
    expect(unionKeys([{ a: 1 }, { b: 2, a: 3 }])).toEqual(['a', 'b']);
  });

  it('renders scalars', () => {
    expect(scalarText(null)).toBe('—');
    expect(scalarText(true)).toBe('yes');
    expect(scalarText(0.25)).toBe('0.25');
    expect(scalarText('text')).toBe('text');
  });
});
