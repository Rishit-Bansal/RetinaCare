import { describe, expect, it } from 'vitest';
import { screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { ImageResultView } from './ResultDetails';
import { normalizeImage } from '../api/normalize';
import { DECISION_META } from '../lib/decision';
import { stubResult } from '../mocks/fixtures';
import { renderWithProviders } from '../test/render';

/** A stored image as the API sends it, with the mock's placeholder (stub) result; normalised like the app does. */
/** A result from a released model (not demo mode), for the ROP-signs readings; the stub fixtures are demo results. */
const REAL = { modelVersion: 'severity-convnext_tiny-2026.10.29', demoMode: false };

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
    renderWithProviders(<ImageResultView image={imageWith('seed-b', {}, REAL)} index={1} />);
    await user.click(screen.getByRole('radio', { name: 'Vessels' }));
    expect(screen.getByTestId('overlay-viewer')).toHaveAttribute('data-view', 'vessels');

    const why = screen.getByRole('button', { name: 'Why this result?' });
    expect(why).toHaveAttribute('aria-expanded', 'false');
    expect(screen.queryByTestId('vessel-table')).not.toBeInTheDocument();
    await user.click(why);
    expect(why).toHaveAttribute('aria-expanded', 'true');
    expect(within(screen.getByTestId('vessel-table')).getByText('Tortuosity, 10 most twisted branches')).toBeInTheDocument();
    expect(screen.getByTestId('probability-table')).toBeInTheDocument();
    expect(screen.getByTestId('rop-signs')).toHaveTextContent('Review threshold for ROP signs');
    expect(screen.getByTestId('rop-signs')).toHaveTextContent('sent for specialist review even without plus signs');
    expect(within(screen.getByTestId('stage-table')).getByText('Stage 2 (ridge)')).toBeInTheDocument();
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

  /** A stage-2-like photo: normal plus status, ROP head above its release threshold (values as the ML service sends). */
  const ropSeverity = (extra) => ({
    vsi: 1.6,
    probs: { normal: 0.86, preplus: 0.12, plus: 0.02 },
    label: 'normal',
    confidence: 0.86,
    calibrated: true,
    stage_probs: { none: 0.2, stage1: 0.25, stage2: 0.45, stage3: 0.1 },
    ...extra,
  });
  const ROP_REASON = 'Signs of ROP (ridge or demarcation line) — specialist review advised';

  it('shows likely ROP signs and the rough stage in Key measures, apart from the plus-disease measures', () => {
    const image = imageWith('seed-f', {}, {
      ...REAL,
      vsi: 1.6,
      probs: { normal: 0.86, preplus: 0.12, plus: 0.02 },
      severity: ropSeverity({ rop_prob: 0.62, rop_threshold: 0.12, rop_flag: true }),
      decision: { code: 'REFER_REVIEW', reasons: [ROP_REASON] },
    });
    renderWithProviders(<ImageResultView image={image} index={0} />);
    const rop = screen.getByTestId('rop-measure');
    expect(within(rop).getByText('ROP signs (stage evidence)')).toBeInTheDocument();
    const line = within(rop).getByText('Signs of ROP: likely').closest('.status-line');
    expect(line).toHaveAttribute('data-status', 'warn');
    expect(line.querySelector('svg')).not.toBeNull(); // icon + words, never colour alone
    expect(line).toHaveTextContent('chance 62%, review threshold 12%');
    // the stage head's own top class (stage 2, 45%) with its probability
    expect(within(rop).getByTestId('rop-stage')).toHaveTextContent('Stage 2 — rough estimate (stage head 45%)');
    // The plus measures are titled as plus disease, so "Normal" there is not read as "no ROP".
    expect(screen.getByText('Plus disease — vascular severity index (VSI)')).toBeInTheDocument();
    expect(screen.getByText('Plus status probabilities')).toBeInTheDocument();
    expect(screen.getByText(/does not rule out ROP/)).toBeInTheDocument();
    // ROP signs come before the VSI in the main panel.
    const measures = screen.getByRole('region', { name: 'Key measures' });
    const titles = within(measures).getAllByText(/ROP signs \(stage evidence\)|Plus disease/).map((n) => n.textContent);
    expect(titles[0]).toBe('ROP signs (stage evidence)');
  });

  it('says "stage unclear" when ROP signs are likely but the stage head puts "no stage" on top', () => {
    const image = imageWith('seed-f', {}, {
      ...REAL,
      severity: ropSeverity({ rop_prob: 0.62, rop_threshold: 0.12, stage_probs: { none: 0.55, stage1: 0.1, stage2: 0.3, stage3: 0.05 } }),
      decision: { code: 'REFER_REVIEW', reasons: [ROP_REASON] },
    });
    renderWithProviders(<ImageResultView image={image} index={0} />);
    const rop = screen.getByTestId('rop-measure');
    expect(within(rop).getByTestId('rop-stage')).toHaveTextContent('Stage unclear — specialist to decide');
    expect(rop).not.toHaveTextContent(/Stage [123]/);
  });

  it('shows "not detected" with a tick and no stage only when no referral is suggested', () => {
    const image = imageWith('seed-g', {}, {
      ...REAL,
      severity: ropSeverity({ rop_prob: 0.04, rop_threshold: 0.12, rop_flag: false, stage_probs: { none: 0.7, stage1: 0.2, stage2: 0.05, stage3: 0.05 } }),
      decision: { code: 'NO_REFERRAL', reasons: ['No referral signs'] },
    });
    renderWithProviders(<ImageResultView image={image} index={0} />);
    const rop = screen.getByTestId('rop-measure');
    const line = within(rop).getByText('Signs of ROP: not detected').closest('.status-line');
    expect(line).toHaveAttribute('data-status', 'ok');
    expect(line).toHaveTextContent('chance 4%, review threshold 12%');
    expect(within(rop).getByTestId('rop-stage')).toHaveTextContent('No ROP stage suggested');
    expect(within(rop).queryByText(/rough estimate/)).not.toBeInTheDocument();
  });

  it.each(['REFER_URGENT', 'REFER_REVIEW', 'NOT_SURE'])('never shows a reassuring "no ROP" next to %s', (code) => {
    // e.g. REFER_URGENT from the plus rule while the ROP head stays at 5%
    const image = imageWith('seed-g', {}, {
      ...REAL,
      severity: ropSeverity({ rop_prob: 0.05, rop_threshold: 0.12, rop_flag: false }),
      decision: { code, reasons: ['plus probability 80%'] },
    });
    renderWithProviders(<ImageResultView image={image} index={0} />);
    const rop = screen.getByTestId('rop-measure');
    const line = within(rop).getByText('Signs of ROP: not detected').closest('.status-line');
    expect(line).toHaveAttribute('data-status', 'neutral');
    expect(within(rop).getByTestId('rop-stage')).toHaveTextContent(
      'Ridge or demarcation line not detected by the model — the specialist still checks the stage',
    );
    expect(rop).not.toHaveTextContent(/No ROP stage|not likely/i);
  });

  it('shows one decimal when the chance and the threshold round to the same whole percent', () => {
    const image = imageWith('seed-g', {}, {
      ...REAL,
      severity: ropSeverity({ rop_prob: 0.116, rop_threshold: 0.12 }),
      decision: { code: 'NO_REFERRAL', reasons: ['No referral signs'] },
    });
    renderWithProviders(<ImageResultView image={image} index={0} />);
    const line = within(screen.getByTestId('rop-measure')).getByText('Signs of ROP: not detected').closest('.status-line');
    expect(line).toHaveTextContent('chance 11.6%, review threshold 12.0%');
  });

  it('an older result without a threshold is "unknown", or "likely" when its reasons name ROP signs', () => {
    const real = { modelVersion: 'severity-effb3-2026.10.01', demoMode: false };
    const old = imageWith('seed-h', {}, {
      ...real,
      severity: ropSeverity({ rop_prob: 0.3, rop_threshold: undefined, rop_flag: undefined }),
      decision: { code: 'NO_REFERRAL', reasons: ['No referral signs'] },
    });
    const view = renderWithProviders(<ImageResultView image={old} index={0} />);
    let rop = screen.getByTestId('rop-measure');
    const line = within(rop).getByText('Signs of ROP: unknown').closest('.status-line');
    expect(line).toHaveAttribute('data-status', 'neutral');
    expect(line).toHaveTextContent('chance 30%');
    expect(within(rop).getByTestId('rop-stage')).toHaveTextContent('Older result: no threshold stored');
    expect(within(rop).queryByText(/rough estimate/)).not.toBeInTheDocument();
    view.unmount();

    const referred = imageWith('seed-h', {}, {
      ...real,
      severity: ropSeverity({ rop_prob: 0.3, rop_threshold: undefined, rop_flag: undefined }),
      decision: { code: 'REFER_REVIEW', reasons: [ROP_REASON] },
    });
    renderWithProviders(<ImageResultView image={referred} index={0} />);
    rop = screen.getByTestId('rop-measure');
    expect(within(rop).getByText('Signs of ROP: likely')).toBeInTheDocument();
    expect(within(rop).getByTestId('rop-stage')).toHaveTextContent('Stage 2 — rough estimate (stage head 45%)');
  });

  it('tells demo mode from a newer result where no review threshold applies', () => {
    const ruleOff = imageWith('seed-h', {}, {
      modelVersion: 'severity-effb3-2026.10.29',
      demoMode: false,
      severity: ropSeverity({ rop_prob: 0.3, rop_threshold: null, rop_flag: null }),
      decision: { code: 'NO_REFERRAL', reasons: ['No referral signs'] },
    });
    const view = renderWithProviders(<ImageResultView image={ruleOff} index={0} />);
    let rop = screen.getByTestId('rop-measure');
    expect(within(rop).getByTestId('rop-stage')).toHaveTextContent('No review threshold applies');
    expect(rop).not.toHaveTextContent(/older result/i);
    view.unmount();

    // The stub: rop_prob set, threshold and flag null -> no reading, and its number is not shown.
    const demo = imageWith('seed-h', {}, {
      severity: ropSeverity({ rop_prob: 0.3, rop_threshold: null, rop_flag: null }),
      decision: { code: 'NO_REFERRAL', reasons: ['No referral signs'] },
    });
    renderWithProviders(<ImageResultView image={demo} index={0} />);
    rop = screen.getByTestId('rop-measure');
    expect(within(rop).getByText('Signs of ROP: unknown')).toBeInTheDocument();
    expect(within(rop).getByTestId('rop-stage')).toHaveTextContent('Demo mode: no ROP reading');
    expect(rop).not.toHaveTextContent('30%');
  });

  it('demo mode never shows a ROP reading or stage percentages, even when the result carries a threshold and flag', async () => {
    const user = userEvent.setup();
    const demo = imageWith('seed-h', {}, {
      severity: ropSeverity({ rop_prob: 0.9, rop_threshold: 0.5, rop_flag: true }),
      decision: { code: 'REFER_REVIEW', reasons: ['Signs of ROP (ridge or demarcation line) — specialist review advised'] },
    });
    renderWithProviders(<ImageResultView image={demo} index={0} />);
    const rop = screen.getByTestId('rop-measure');
    expect(within(rop).getByText('Signs of ROP: unknown')).toBeInTheDocument();
    expect(rop).not.toHaveTextContent('90%');
    await user.click(screen.getByText('Why this result?'));
    expect(screen.queryByTestId('stage-table')).not.toBeInTheDocument();
    expect(screen.getByTestId('rop-signs')).toHaveTextContent('Demo mode: no stage reading.');
    expect(screen.getByTestId('rop-signs')).toHaveTextContent('none in demo mode');
    expect(screen.getByTestId('rop-signs')).not.toHaveTextContent('50%');
  });

  it('a result without any ROP reading says so, and a photo to retake shows no ROP reading', () => {
    const none = imageWith('seed-i', {}, {
      modelVersion: 'severity-effb3-2026.10.01',
      demoMode: false,
      severity: { probs: { normal: 0.9, preplus: 0.08, plus: 0.02 } },
      decision: { code: 'NO_REFERRAL', reasons: ['No referral signs'] },
    });
    const view = renderWithProviders(<ImageResultView image={none} index={0} />);
    const rop = screen.getByTestId('rop-measure');
    expect(within(rop).getByText('Signs of ROP: unknown')).toBeInTheDocument();
    expect(within(rop).getByTestId('rop-stage')).toHaveTextContent('No reading from this model');
    view.unmount();

    renderWithProviders(<ImageResultView image={imageWith('seed-c', { qualityFail: true })} index={0} />);
    const retake = screen.getByTestId('rop-measure');
    expect(retake).toHaveTextContent('Not read: the photo must be retaken first.');
    expect(within(retake).queryByText(/Signs of ROP/)).not.toBeInTheDocument();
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
