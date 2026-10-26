import { describe, expect, it } from 'vitest';
import { screen, within } from '@testing-library/react';
import { ScreeningList } from './ScreeningList';
import { DISCLAIMER, type Screening } from '../api/types';
import { renderWithProviders } from '../test/render';

function screening(id: string, demoMode: boolean): Screening {
  return {
    id,
    patientId: 'p1',
    patient: { id: 'p1', babyCode: `BABY-${id}`, gaWeeks: null, bwGrams: null },
    pmaWeeks: 34,
    camera: 'neo',
    date: '2026-09-01T00:00:00Z',
    operator: null,
    images: [],
    summaryDecision: 'NO_REFERRAL',
    modelVersion: demoMode ? 'STUB' : 'severity-effb3-2026.10.01',
    demoMode,
    disclaimer: DISCLAIMER,
  };
}

describe('<ScreeningList>', () => {
  it('tags only STUB/demo screenings with "Demo — not trained" next to the decision badge', () => {
    renderWithProviders(<ScreeningList screenings={[screening('real', false), screening('stub', true)]} />);
    const [real, stub] = screen.getAllByRole('listitem') as [HTMLElement, HTMLElement];
    expect(real.querySelector('[data-decision="NO_REFERRAL"]')).not.toBeNull();
    expect(within(real).queryByTestId('demo-tag')).not.toBeInTheDocument();
    expect(stub.querySelector('[data-decision="NO_REFERRAL"]')).not.toBeNull();
    expect(within(stub).getByTestId('demo-tag')).toHaveTextContent('Demo — not trained');
  });
});
