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
    expect(container.querySelectorAll('[data-zone-arc]')).toHaveLength(3);
    expect(container.querySelector('[data-zone-arc="plus"]').getAttribute('class')).toContain('is-current');
    expect(container.querySelector('[data-zone-arc="normal"]').getAttribute('class')).toContain('is-dimmed');
  });

  it('shows the zone scale with the current zone marked (decorative; the meter carries the value)', () => {
    const { container } = renderWithProviders(<VsiGauge value={2} />);
    const scale = container.querySelector('.gauge-scale');
    expect(scale).toHaveAttribute('aria-hidden', 'true');
    expect(scale.querySelectorAll('li')).toHaveLength(3);
    expect(scale.querySelector('.is-current')).toHaveTextContent('Normal1–3');
    renderWithProviders(<VsiGauge value={2} showScale={false} />);
    expect(document.querySelectorAll('.gauge-scale')).toHaveLength(1);
  });

  it('shows a message instead of a meter when there is no score', () => {
    renderWithProviders(<VsiGauge value={null} emptyText="No score: retake" />);
    expect(screen.queryByRole('meter')).not.toBeInTheDocument();
    expect(screen.getByText('No score: retake')).toBeInTheDocument();
  });
});
