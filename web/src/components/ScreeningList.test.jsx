import { describe, expect, it } from 'vitest';
import { screen, within } from '@testing-library/react';
import { ScreeningList } from './ScreeningList';
import { DISCLAIMER } from '../api/constants';
import { renderWithProviders } from '../test/render';

function image(id, eye, code) {
  return { id, eye, url: `blob:${id}`, name: null, result: code ? { decision: { code, reasons: [] } } : null };
}

function screening(id, demoMode, images = []) {
  return {
    id,
    patientId: 'p1',
    patient: { id: 'p1', babyCode: 'BABY-1', gaWeeks: null, bwGrams: null },
    pmaWeeks: 34,
    camera: 'neo',
    date: '2026-09-01T00:00:00Z',
    operator: null,
    images,
    summaryDecision: 'NO_REFERRAL',
    modelVersion: demoMode ? 'STUB' : 'severity-effb3-2026.10.01',
    demoMode,
    disclaimer: DISCLAIMER,
  };
}

describe('<ScreeningList>', () => {
  it('tags only STUB/demo screenings with "Demo — not trained" next to the session badge', () => {
    renderWithProviders(<ScreeningList screenings={[screening('real', false), screening('stub', true)]} />);
    const [real, stub] = screen.getAllByRole('listitem');
    expect(real.querySelector('.badge[data-decision="NO_REFERRAL"]')).not.toBeNull();
    expect(within(real).queryByTestId('demo-tag')).not.toBeInTheDocument();
    expect(stub.querySelector('.badge[data-decision="NO_REFERRAL"]')).not.toBeNull();
    expect(within(stub).getByTestId('demo-tag')).toHaveTextContent('Demo — not trained');
  });

  it('shows each photo with its eye and its own decision chip (icon + words), apart from the session result', () => {
    const images = [image('a', 'OD', 'REFER_URGENT'), image('b', 'unknown', 'RETAKE'), image('c', 'OS', null)];
    renderWithProviders(<ScreeningList screenings={[screening('s', false, images)]} />);
    const item = screen.getByRole('listitem');
    expect(within(item).getByRole('img', { name: 'Photo 1, Right eye (OD)' })).toHaveAttribute('src', 'blob:a');
    expect(within(item).getByRole('img', { name: 'Photo 2, Eye not recorded' })).toBeInTheDocument();
    const chips = [...item.querySelectorAll('.chip')];
    expect(chips.map((c) => c.dataset.decision)).toEqual(['REFER_URGENT', 'RETAKE', 'none']);
    expect(chips.map((c) => c.textContent)).toEqual(['Urgent referral', 'Retake photo', 'No result']);
    chips.forEach((c) => expect(c.querySelector('svg')).not.toBeNull());
    expect(item).toHaveTextContent('Operator—');
    expect(item).toHaveTextContent('Photos3');
  });
});
