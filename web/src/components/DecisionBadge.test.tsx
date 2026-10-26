import { describe, expect, it } from 'vitest';
import { screen } from '@testing-library/react';
import { DecisionBadge } from './DecisionBadge';
import { DECISION_META } from '../lib/decision';
import { DECISION_CODES, type DecisionCode } from '../api/types';
import { renderWithProviders } from '../test/render';

const EXPECTED: Record<DecisionCode, { words: string; status: string }> = {
  NO_REFERRAL: { words: 'No referral suggested', status: 'ok' },
  REFER_REVIEW: { words: 'Refer for specialist review', status: 'warn' },
  REFER_URGENT: { words: 'Refer urgently', status: 'danger' },
  NOT_SURE: { words: 'Not sure — please refer', status: 'warn' },
  RETAKE: { words: 'Retake photo', status: 'warn' },
};

describe('<DecisionBadge>', () => {
  it.each(DECISION_CODES)('%s shows an icon, words and a status colour', (code) => {
    const { container } = renderWithProviders(<DecisionBadge code={code} size="lg" showAdvice />);
    const badge = screen.getByTestId('decision-badge');
    expect(badge).toHaveAttribute('data-status', EXPECTED[code].status);
    expect(badge).toHaveTextContent(EXPECTED[code].words);
    expect(badge).toHaveTextContent(DECISION_META[code].advice);
    const icon = container.querySelector('svg');
    expect(icon).not.toBeNull();
    expect(icon).toHaveAttribute('aria-hidden', 'true');
    // Colour is carried by border + icon; words stay in the main text colour (AA on the soft tint).
    expect(badge.className).toContain(`border-${EXPECTED[code].status}`);
    expect(icon?.getAttribute('class')).toContain(`text-${EXPECTED[code].status}`);
  });

  it('small badge also pairs icon and words', () => {
    const { container } = renderWithProviders(<DecisionBadge code="REFER_URGENT" />);
    expect(screen.getByText('Refer urgently')).toBeInTheDocument();
    expect(container.querySelector('svg')).not.toBeNull();
    expect(container.querySelector('[data-status="danger"]')).not.toBeNull();
  });

  it('uses exactly three status colours', () => {
    const statuses = new Set(Object.values(DECISION_META).map((m) => m.status));
    expect([...statuses].sort()).toEqual(['danger', 'ok', 'warn']);
  });
});
