/**
 * Shared e2e steps for the mock and real-stack flows:
 * sign in -> new screening (baby -> visit -> photos) -> quality/retake -> result -> history -> report/PDF.
 */
import { expect, type Locator, type Page } from '@playwright/test';
import { expectNoSeriousA11yViolations } from './a11y';

export const DISCLAIMER = 'Screening support only. Not a diagnosis.';

export interface PhotoInput {
  name: string;
  mimeType: string;
  buffer: Buffer;
}

/** The visible "Main" navigation (bottom bar on phones, header nav from 768 px). */
export function mainNav(page: Page): Locator {
  return page.locator('nav[aria-label="Main"]:visible');
}

export async function signIn(page: Page, email: string, password: string, a11y = true): Promise<void> {
  await page.goto('/');
  await expect(page.getByRole('heading', { level: 1, name: 'Sign in' })).toBeVisible();
  await expect(page.getByTestId('footer-disclaimer')).toHaveText(DISCLAIMER);
  if (a11y) await expectNoSeriousA11yViolations(page, 'sign in');
  await page.getByLabel('Email').fill(email);
  await page.getByLabel('Password').fill(password);
  await page.getByRole('button', { name: 'Sign in' }).click();
  await expect(page.getByRole('link', { name: 'New screening' })).toBeVisible();
}

export async function createBabyAndVisit(page: Page, babyCode: string, camera: string): Promise<void> {
  await page.getByRole('link', { name: 'New screening' }).click();
  await expect(page.getByRole('heading', { name: 'Which baby?' })).toBeVisible();
  await expectNoSeriousA11yViolations(page, 'new screening: baby');
  await page.getByRole('button', { name: 'Add a new baby' }).click();
  await page.getByLabel('Baby code', { exact: true }).fill(babyCode);
  await page.getByLabel(/Gestational age at birth/).fill('28');
  await page.getByLabel(/Birth weight/).fill('1000');
  await page.getByRole('button', { name: 'Save baby' }).click();
  await expect(page.getByText(`Selected: ${babyCode}`)).toBeVisible();
  await page.getByRole('button', { name: 'Continue' }).click();

  await expect(page.getByRole('heading', { name: 'About this visit' })).toBeVisible();
  await page.getByLabel(/Post-menstrual age/).fill('34');
  await page.getByLabel('Camera').selectOption(camera);
  await expectNoSeriousA11yViolations(page, 'new screening: visit');
  await page.getByRole('button', { name: 'Continue' }).click();
  await expect(page.getByRole('heading', { name: 'Add photos' })).toBeVisible();
}

export async function addPhotosAndAnalyse(page: Page, photos: Array<PhotoInput | string>): Promise<void> {
  await page.getByTestId('photo-input').setInputFiles(photos as Parameters<Locator['setInputFiles']>[0]);
  await expect(page.getByRole('list', { name: 'Selected photos' }).getByRole('listitem')).toHaveCount(photos.length);
  await expectNoSeriousA11yViolations(page, 'new screening: photos');
  await page.getByRole('button', { name: 'Analyse photos' }).click();
  await expect(page.getByTestId('analysis-progress')).toBeVisible();
  await expect(page.getByTestId('analysis-progress')).toContainText('Checking photo');
}

/** Result screen checks: VSI meter (or the no-score message), decision badge, overlays, "Why this result?". */
export async function checkResult(page: Page, babyCode: string): Promise<void> {
  await expect(page.getByRole('heading', { level: 1, name: `Result for ${babyCode}` })).toBeVisible();
  await expect(page.getByTestId('disclaimer')).toHaveText(DISCLAIMER);
  const panel = (await page.getByRole('tabpanel').count()) > 0 ? page.getByRole('tabpanel') : page.locator('main');
  await expect(panel.getByTestId('decision-badge').first()).toBeVisible();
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
  await expectNoSeriousA11yViolations(page, 'result (details open)');
}

export async function checkHistory(page: Page, babyCode: string): Promise<void> {
  await page.getByRole('link', { name: `${babyCode} history` }).click();
  await expect(page.getByRole('heading', { level: 1, name: babyCode })).toBeVisible();
  await expect(page.getByTestId('screening-list').getByRole('listitem')).toHaveCount(1);
  await expectNoSeriousA11yViolations(page, 'baby history');
}

/** Opens the report and downloads the PDF; returns the suggested file name. */
export async function checkReportAndPdf(page: Page): Promise<string> {
  await page.getByTestId('screening-list').getByRole('link').first().click();
  await page.getByRole('link', { name: 'View report' }).click();
  await expect(page.getByRole('heading', { level: 1, name: 'Report preview' })).toBeVisible();
  await expect(page.getByTestId('report-preview')).toContainText(DISCLAIMER);
  await expectNoSeriousA11yViolations(page, 'report preview');
  const link = page.getByTestId('download-pdf');
  await expect(link).toHaveAttribute('href', /\/api\/screenings\/[^/]+\/report\.pdf$/);
  const [download] = await Promise.all([page.waitForEvent('download'), link.click()]);
  const name = download.suggestedFilename();
  expect(name).toMatch(/\.pdf$/);
  const path = await download.path();
  expect(path).toBeTruthy();
  return name;
}

export async function checkAboutAndSettings(page: Page, expectUntrained: boolean): Promise<void> {
  await mainNav(page).getByRole('link', { name: /About/ }).click();
  await expect(page.getByRole('heading', { level: 1, name: 'About the model' })).toBeVisible();
  if (expectUntrained) await expect(page.getByText('Not trained yet')).toBeVisible();
  await expectNoSeriousA11yViolations(page, 'about the model');

  await mainNav(page).getByRole('link', { name: 'Settings' }).click();
  await expect(page.getByRole('heading', { level: 1, name: 'Settings' })).toBeVisible();
  await expectNoSeriousA11yViolations(page, 'settings (light)');
  await page.getByRole('radio', { name: 'Dark', exact: true }).check();
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');
  await expectNoSeriousA11yViolations(page, 'settings (dark)');
  await page.getByRole('radio', { name: 'Large', exact: true }).check();
  await expect(page.locator('html')).toHaveAttribute('data-text-size', 'large');
}
