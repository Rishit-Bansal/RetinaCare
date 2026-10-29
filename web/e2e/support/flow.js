/**
 * Shared e2e steps for the mock and real-stack flows (RetinaCare):
 * sign in -> dashboard -> new screening (register baby) -> screening workspace (add / run / review several photos for
 * the same baby without leaving the page) -> finish -> baby record -> saved session -> report / PDF.
 */
import { expect } from '@playwright/test';
import { expectNoSeriousA11yViolations } from './a11y.js';

export const DISCLAIMER = 'Screening support only. Not a diagnosis.';

/** The visible "Main" navigation (sidebar; a drawer opened from the top bar below 1024 px). */
export function mainNav(page) {
  return page.locator('nav[aria-label="Main"]');
}

/** Click a sidebar item, opening the drawer first on narrow screens. */
export async function goTo(page, name) {
  const menu = page.getByRole('button', { name: 'Open menu' });
  if (await menu.isVisible()) await menu.click();
  await mainNav(page).getByRole('link', { name, exact: true }).click();
}

export async function signIn(page, email, password, a11y = true) {
  await page.goto('/');
  await expect(page.getByRole('heading', { level: 1, name: 'Sign in' })).toBeVisible();
  await expect(page.getByTestId('footer-disclaimer')).toHaveText(DISCLAIMER);
  if (a11y) await expectNoSeriousA11yViolations(page, 'sign in');
  await page.getByLabel('Email').fill(email);
  await page.getByLabel('Password').fill(password);
  await page.getByRole('button', { name: 'Sign in' }).click();
  await expect(page.getByRole('heading', { level: 1, name: 'Dashboard' })).toBeVisible();
}

/** New screening -> register a new baby -> lands in that baby's screening workspace. */
export async function registerBabyAndOpenWorkspace(page, babyCode) {
  await goTo(page, 'New screening');
  await expect(page.getByRole('heading', { level: 1, name: 'New screening' })).toBeVisible();
  await expectNoSeriousA11yViolations(page, 'new screening: choose baby');
  await page.getByLabel('Baby code', { exact: true }).fill(babyCode);
  await page.getByLabel(/Gestational age at birth/).fill('28');
  await page.getByLabel(/Birth weight/).fill('1000');
  await page.getByRole('button', { name: 'Register and start screening' }).click();
  await expect(page.getByRole('heading', { level: 1, name: `Screening · ${babyCode}` })).toBeVisible();
  await expect(page.getByTestId('photo-dropzone')).toBeVisible();
}

/** Optional visit details (only before the first photo is saved). */
export async function fillVisitDetails(page, { pmaWeeks, camera }) {
  await page.getByRole('button', { name: 'Visit details (optional)' }).click();
  if (pmaWeeks) await page.getByLabel(/PMA today/).fill(String(pmaWeeks));
  if (camera) await page.getByLabel('Camera').selectOption(camera);
}

/**
 * Add one photo to the workspace and run it; waits for its saved result. `photo` is a file path or
 * { name, mimeType, buffer }. The first photo uses the page's file input, later ones "Add another image".
 */
export async function addAndRunPhoto(page, photo, { first = false } = {}) {
  if (first) {
    await page.getByTestId('photo-input').setInputFiles(photo);
  } else {
    const [chooser] = await Promise.all([page.waitForEvent('filechooser'), page.getByTestId('add-another-image').click()]);
    await chooser.setFiles(photo);
  }
  await expect(page.getByTestId('pending-photo')).toBeVisible();
  const run = page.getByTestId('run-screening');
  await expect(run).toBeEnabled();
  await run.click();
  await expect(page.getByTestId('saved-photo')).toBeVisible({ timeout: 120_000 });
}

/** Number of photos saved in the current session (queue items marked completed). */
export function completedItems(page) {
  return page.getByTestId('image-queue').locator('[data-testid="queue-item"][data-state="completed"]');
}

/** Result checks on the selected saved photo: decision, VSI meter (or no-score message), overlays, details. */
export async function checkResult(page) {
  const panel = page.getByTestId('saved-photo');
  await expect(panel.getByTestId('decision-badge')).toBeVisible();
  await expect(panel.getByTestId('disclaimer')).toHaveText(DISCLAIMER);
  const meter = panel.getByRole('meter', { name: /vascular severity index/i }).first();
  if ((await meter.count()) > 0) {
    const now = Number(await meter.getAttribute('aria-valuenow'));
    expect(now).toBeGreaterThanOrEqual(1);
    expect(now).toBeLessThanOrEqual(9);
    await expect(meter).toHaveAttribute('aria-valuemin', '1');
    await expect(meter).toHaveAttribute('aria-valuemax', '9');
  } else {
    await expect(panel.getByText(/No score/)).toBeVisible();
  }
  const vessels = panel.getByRole('radio', { name: 'Vessels', exact: true });
  if (await vessels.isEnabled()) {
    await vessels.click();
    await expect(panel.getByTestId('overlay-viewer')).toHaveAttribute('data-view', 'vessels');
  }
  await panel.getByRole('button', { name: 'Why this result?' }).click();
  await expect(panel.getByTestId('vessel-table')).toBeVisible();
  await expect(panel.getByTestId('probability-table')).toBeVisible();
  await expect(panel.getByTestId('result-flags')).toBeVisible();
  await expectNoSeriousA11yViolations(page, 'workspace result (details open)');
}

/** Finish the session and land on the baby's record with `sessions` screening sessions listed. */
export async function finishAndCheckRecord(page, babyCode, sessions = 1) {
  await page.getByRole('button', { name: 'Finish screening' }).first().click();
  await expect(page.getByRole('heading', { level: 1, name: babyCode })).toBeVisible();
  await expect(page.getByTestId('screening-list').getByRole('listitem').filter({ has: page.getByRole('link', { name: /Open screening/ }) })).toHaveCount(sessions);
  await expectNoSeriousA11yViolations(page, 'baby record');
}

/** From the baby record: open the saved session, then the report, and download the PDF; returns its file name. */
export async function checkSavedSessionReportAndPdf(page, babyCode) {
  await page.getByRole('link', { name: /Open screening/ }).first().click();
  await expect(page.getByRole('heading', { level: 1, name: `Screening · ${babyCode}` })).toBeVisible();
  await expect(completedItems(page).first()).toBeVisible();
  await page.getByRole('link', { name: 'View report' }).click();
  await expect(page.getByRole('heading', { level: 1, name: 'Report preview' })).toBeVisible();
  await expect(page.getByTestId('report-preview')).toContainText(DISCLAIMER);
  await expectNoSeriousA11yViolations(page, 'report preview');
  const link = page.getByTestId('download-pdf');
  await expect(link).toHaveAttribute('href', /\/api\/screenings\/[^/]+\/report\.pdf$/);
  const [download] = await Promise.all([page.waitForEvent('download'), link.click()]);
  const name = download.suggestedFilename();
  expect(name).toMatch(/\.pdf$/);
  expect(await download.path()).toBeTruthy();
  return name;
}

export async function checkModelsAndSettings(page, expectUntrained) {
  await goTo(page, 'Models');
  await expect(page.getByRole('heading', { level: 1, name: 'Models' })).toBeVisible();
  if (expectUntrained) await expect(page.getByText('Not trained yet')).toBeVisible();
  await expectNoSeriousA11yViolations(page, 'models');

  await goTo(page, 'Settings');
  await expect(page.getByRole('heading', { level: 1, name: 'Settings' })).toBeVisible();
  await expectNoSeriousA11yViolations(page, 'settings (light)');
  await page.getByRole('radio', { name: 'Dark', exact: true }).check();
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');
  await expectNoSeriousA11yViolations(page, 'settings (dark)');
  await page.getByRole('radio', { name: 'Large', exact: true }).check();
  await expect(page.locator('html')).toHaveAttribute('data-text-size', 'large');
}
