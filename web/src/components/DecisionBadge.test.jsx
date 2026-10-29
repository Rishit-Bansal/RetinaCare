import { describe, expect, it } from 'vitest';
import { screen } from '@testing-library/react';
import { DecisionBadge } from './DecisionBadge';
import { DECISION_META } from '../lib/decision';
import { DECISION_CODES } from '../api/constants';
import { renderWithProviders } from '../test/render';

const EXPECTED = {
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
    // Colour is carried by the tone class (border + icon); words stay in the main text colour.
    expect(badge.className).toContain(`tone-${EXPECTED[code].status}`);
    expect(icon.getAttribute('class')).toContain('tone-icon');
  });

  it('small badge also pairs icon and words', () => {
    const { container } = renderWithProviders(<DecisionBadge code="REFER_URGENT" />);
    expect(screen.getByText('Refer urgently')).toBeInTheDocument();
    expect(container.querySelector('svg')).not.toBeNull();
    expect(container.querySelector('[data-status="danger"]')).not.toBeNull();
  });

  it('large badge only fades in after the given delay (no movement)', () => {
    renderWithProviders(<DecisionBadge code="REFER_REVIEW" size="lg" appearDelay={0.2} />);
    const badge = screen.getByTestId('decision-badge');
    expect(badge.className).toContain('fade-in-late');
    expect(badge.className).not.toContain('appear-late');
    expect(badge.style.getPropertyValue('--appear-delay')).toBe('0.2s');
    expect(badge).not.toHaveTextContent(DECISION_META.REFER_REVIEW.advice);
  });

  it('uses exactly three status colours', () => {
    const statuses = new Set(Object.values(DECISION_META).map((m) => m.status));
    expect([...statuses].sort()).toEqual(['danger', 'ok', 'warn']);
  });
});
