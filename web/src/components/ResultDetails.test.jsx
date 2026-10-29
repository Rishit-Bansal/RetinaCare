import { describe, expect, it } from 'vitest';
import { screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { ImageResultView } from './ResultDetails';
import { normalizeImage } from '../api/normalize';
import { DECISION_META } from '../lib/decision';
import { stubResult } from '../mocks/fixtures';
import { renderWithProviders } from '../test/render';

/** A stored image as the API sends it, with the mock's placeholder (stub) result; normalised like the app does. */
function imageWith(seed, opts = {}, overrides = {}) {
  const raw = stubResult(seed, { imageId: 'im-1', ...opts });
  return normalizeImage({ id: 'im-1', eye: 'OD', originalName: 'od-1.jpg', result: { ...raw, ...overrides } }, 0, null);
}

describe('<ImageResultView>', () => {
  it('shows the decision with its advice, key measures, image evidence, metadata and the disclaimer', () => {
    const image = imageWith('seed-a');
    const code = image.result.decision.code;
    renderWithProviders(<ImageResultView image={image} index={0} />);

    expect(screen.getByRole('heading', { level: 3, name: 'AI screening result' })).toBeInTheDocument();
    const badge = screen.getByTestId('decision-badge');
    expect(badge).toHaveTextContent(DECISION_META[code].title);
    expect(badge).toHaveTextContent(DECISION_META[code].advice);

    expect(screen.getByRole('heading', { level: 4, name: 'Key measures' })).toBeInTheDocument();
    expect(screen.getByRole('heading', { level: 4, name: 'Image evidence' })).toBeInTheDocument();
    if (code !== 'RETAKE') {
      const meter = screen.getByRole('meter', { name: /vascular severity index/i });
      expect(meter).toHaveAttribute('aria-valuemin', '1');
      expect(meter).toHaveAttribute('aria-valuemax', '9');
      // Calibration is stated with the probabilities (the stub result says calibrated: false).
      expect(screen.getByText('(not calibrated)')).toBeInTheDocument();
      const chart = screen.getByTestId('probability-chart');
      expect(within(chart).getByText('Pre-plus')).toBeInTheDocument();
    }

    // Retinal image: original view first; the vessel overlay can be chosen; ridge is not produced in stub mode.
    expect(screen.getByTestId('overlay-viewer')).toHaveAttribute('data-view', 'original');
    expect(screen.getByRole('radio', { name: 'Vessels' })).toBeEnabled();
    expect(screen.getByRole('radio', { name: /ridge/i })).toBeDisabled();

    expect(screen.getByText('od-1.jpg')).toBeInTheDocument();
    expect(screen.getByTestId('demo-tag')).toBeInTheDocument();
    expect(screen.getByTestId('disclaimer')).toHaveTextContent('Screening support only. Not a diagnosis.');
  });

  it('switches the overlay view and opens "Why this result?" with every detail section', async () => {
    const user = userEvent.setup();
    renderWithProviders(<ImageResultView image={imageWith('seed-b')} index={1} />);
    await user.click(screen.getByRole('radio', { name: 'Vessels' }));
    expect(screen.getByTestId('overlay-viewer')).toHaveAttribute('data-view', 'vessels');

    const why = screen.getByRole('button', { name: 'Why this result?' });
    expect(why).toHaveAttribute('aria-expanded', 'false');
    expect(screen.queryByTestId('vessel-table')).not.toBeInTheDocument();
    await user.click(why);
    expect(why).toHaveAttribute('aria-expanded', 'true');
    expect(within(screen.getByTestId('vessel-table')).getByText('Tortuosity, 10 most twisted branches')).toBeInTheDocument();
    expect(screen.getByTestId('probability-table')).toBeInTheDocument();
    expect(screen.getByTestId('rop-signs')).toHaveTextContent('Chance of ROP signs');
    expect(screen.getByTestId('rop-signs')).toHaveTextContent('sent for specialist review even without plus signs');
    const flags = screen.getByTestId('result-flags');
    expect(within(flags).getByText(/Unusual image: not flagged/)).toBeInTheDocument();
    expect(within(flags).getByText(/no separate check is available/)).toBeInTheDocument();
    expect(screen.getByText(/placeholder components:/)).toBeInTheDocument();
  });

  it('a photo to retake has no score and says why', async () => {
    const user = userEvent.setup();
    renderWithProviders(<ImageResultView image={imageWith('seed-c', { qualityFail: true })} index={0} />);
    expect(screen.getByTestId('decision-badge')).toHaveAttribute('data-decision', 'RETAKE');
    expect(screen.queryByRole('meter')).not.toBeInTheDocument();
    expect(screen.getByText('No score: the photo must be retaken first.')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Why this result?' }));
    expect(within(screen.getByTestId('result-flags')).getByText(/Photo quality: needs a retake/)).toBeInTheDocument();
  });

  it('shows "—" for measurements that were not returned, never a made-up value', async () => {
    const user = userEvent.setup();
    const image = imageWith('seed-d', {}, { evidence: { overlays: {} } });
    renderWithProviders(<ImageResultView image={image} index={0} />);
    await user.click(screen.getByRole('button', { name: 'Why this result?' }));
    const rows = within(screen.getByTestId('vessel-table')).getAllByRole('row').slice(1);
    for (const row of rows) expect(row).toHaveTextContent('—');
  });

  it('says when no result is stored', () => {
    renderWithProviders(<ImageResultView image={{ id: 'x', eye: 'OS', url: '/x', name: null, result: null }} index={2} />);
    expect(screen.getByText('Photo 3 · Left eye (OS)')).toBeInTheDocument();
    expect(screen.getByText('No result is stored for this photo.')).toBeInTheDocument();
    expect(screen.queryByTestId('decision-badge')).not.toBeInTheDocument();
  });

  it('omits its own disclaimer when the page already shows one', () => {
    renderWithProviders(<ImageResultView image={imageWith('seed-e')} index={0} disclaimer={false} />);
    expect(screen.queryByTestId('disclaimer')).not.toBeInTheDocument();
  });
});
