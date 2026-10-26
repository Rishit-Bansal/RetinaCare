import { describe, expect, it } from 'vitest';
import { screen } from '@testing-library/react';
import { VsiGauge } from './VsiGauge';
import { renderWithProviders } from '../test/render';

describe('<VsiGauge>', () => {
  it('is an accessible meter with value, min, max and a text alternative', () => {
    renderWithProviders(<VsiGauge value={6.24} />);
    const meter = screen.getByRole('meter', { name: /vascular severity index/i });
    expect(meter).toHaveAttribute('aria-valuemin', '1');
    expect(meter).toHaveAttribute('aria-valuemax', '9');
    expect(meter).toHaveAttribute('aria-valuenow', '6.24');
    expect(meter).toHaveAttribute('aria-valuetext', '6.2 of 9, pre-plus zone');
    expect(meter).toHaveAttribute('data-zone', 'preplus');
    // Visible words, not colour alone.
    expect(screen.getByText('Pre-plus zone')).toBeInTheDocument();
    expect(screen.getByText('6.2')).toBeInTheDocument();
  });

  it.each([
    [1.4, 'normal', 'Normal zone'],
    [3, 'preplus', 'Pre-plus zone'],
    [7, 'plus', 'Plus zone'],
    [8.9, 'plus', 'Plus zone'],
  ])('VSI %s is in the %s zone', (value, zone, words) => {
    renderWithProviders(<VsiGauge value={value} />);
    expect(screen.getByRole('meter')).toHaveAttribute('data-zone', zone);
    expect(screen.getByText(words)).toBeInTheDocument();
  });

  it('draws three zone arcs, the current one emphasised', () => {
    const { container } = renderWithProviders(<VsiGauge value={8} />);
    const arcs = container.querySelectorAll('[data-zone-arc]');
    expect(arcs).toHaveLength(3);
    expect(container.querySelector('[data-zone-arc="plus"]')?.getAttribute('class')).toContain('opacity-100');
    expect(container.querySelector('[data-zone-arc="normal"]')?.getAttribute('class')).toContain('opacity-35');
  });

  it('shows a message instead of a meter when there is no score', () => {
    renderWithProviders(<VsiGauge value={null} emptyText="No score: retake" />);
    expect(screen.queryByRole('meter')).not.toBeInTheDocument();
    expect(screen.getByText('No score: retake')).toBeInTheDocument();
  });
});
