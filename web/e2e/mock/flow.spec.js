/**
 * Full flow against the in-memory mock API at 360 / 768 / 1280 px (projects in playwright.mock.config.js), with axe
 * on every screen. The mock fails the quality check for files named "*blurry*", so the retake path is exercised.
 */
import { expect, test } from '@playwright/test';
import { expectNoSeriousA11yViolations } from '../support/a11y.js';
import {
  addPhotosAndAnalyse,
  checkAboutAndSettings,
  checkHistory,
  checkReportAndPdf,
  checkResult,
  createBabyAndVisit,
  signIn,
} from '../support/flow.js';
import { fundusPng } from '../support/images.js';

test('sign in → new screening → upload → quality/retake → result → history → report/PDF', async ({ page }, testInfo) => {
  const babyCode = `E2E-${testInfo.project.name}`.toUpperCase();

  await signIn(page, 'worker@demo.local', 'Demo#2026');
  await expect(page.getByTestId('demo-banner')).toContainText('Demo mode — not trained');
  await expect(page.getByTestId('screening-list')).toBeVisible();
  await expectNoSeriousA11yViolations(page, 'home');

  await createBabyAndVisit(page, babyCode, 'neo');
  await addPhotosAndAnalyse(page, [
    { name: 'fundus-od.png', mimeType: 'image/png', buffer: fundusPng(1) },
    { name: 'blurry-os.png', mimeType: 'image/png', buffer: fundusPng(2) },
  ]);

  // Quality feedback: the blurry photo needs a retake.
  await expect(page.getByRole('heading', { level: 1, name: '1 photo needs a retake' })).toBeVisible({ timeout: 20_000 });
  const card = page.getByTestId('retake-card');
  await expect(card).toContainText('Photo quality too low to read');
  await expect(card.getByRole('button', { name: 'Retake photo' })).toBeVisible();
  await expectNoSeriousA11yViolations(page, 'quality feedback');
  await page.getByTestId('retake-input-1').setInputFiles({ name: 'fundus-os-second.png', mimeType: 'image/png', buffer: fundusPng(3) });
  await expect(page.getByRole('heading', { level: 1, name: 'Photos are readable' })).toBeVisible({ timeout: 20_000 });
  await page.getByRole('link', { name: 'See result' }).click();

  // Result with VSI, evidence and decision.
  await checkResult(page, babyCode);
  await expect(page.getByRole('tab')).toHaveCount(2);
  await expect(page.getByText('Demo result — models not trained')).toBeVisible();

  await checkHistory(page, babyCode);
  const pdfName = await checkReportAndPdf(page);
  expect(pdfName).toContain(babyCode);

  await checkAboutAndSettings(page, true);
});

test('layout fits the viewport without horizontal scrolling', async ({ page }) => {
  await signIn(page, 'worker@demo.local', 'Demo#2026', false);
  for (const path of ['/', '/screenings/new', '/screenings/s-3', '/babies/p-1', '/screenings/s-3/report', '/about', '/settings']) {
    await page.goto(path);
    await expect(page.locator('h1')).toBeVisible();
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
    expect(overflow, `horizontal overflow on ${path}`).toBeLessThanOrEqual(0);
  }
});

test('touch targets are at least 44 px on the result screen', async ({ page }) => {
  await signIn(page, 'worker@demo.local', 'Demo#2026', false);
  await page.goto('/screenings/s-3');
  await expect(page.getByRole('meter')).toBeVisible();
  const small = await page.evaluate(() =>
    [...document.querySelectorAll('main button, main a, main [role="tab"], main [role="radio"]')]
      .filter((el) => el.offsetParent !== null)
      .map((el) => ({ el, r: el.getBoundingClientRect() }))
      .filter(({ el, r }) => (r.height < 44 || r.width < 44) && !el.closest('p'))
      .map(({ el, r }) => `${el.tagName} "${(el.textContent ?? '').trim().slice(0, 30)}" ${Math.round(r.width)}x${Math.round(r.height)}`),
  );
  expect(small).toEqual([]);
});

test('the result keeps working with the keyboard: tabs, image view and "Why this result?"', async ({ page }) => {
  await signIn(page, 'worker@demo.local', 'Demo#2026', false);
  await page.goto('/screenings/s-3');
  const tabs = page.getByRole('tab');
  await expect(tabs).toHaveCount(2);
  await tabs.first().focus();
  await page.keyboard.press('ArrowRight');
  await expect(tabs.nth(1)).toHaveAttribute('aria-selected', 'true');
  await expect(tabs.nth(1)).toBeFocused();
  const panel = page.getByRole('tabpanel');
  await expect(panel).toHaveAccessibleName(/Photo 2/);
  await panel.getByRole('radio', { name: 'Original', exact: true }).focus();
  await page.keyboard.press('ArrowRight');
  await expect(panel.getByTestId('overlay-viewer')).toHaveAttribute('data-view', 'vessels');
  const why = panel.getByRole('button', { name: 'Why this result?' });
  await why.focus();
  await page.keyboard.press('Enter');
  await expect(why).toHaveAttribute('aria-expanded', 'true');
  await expect(panel.getByTestId('vessel-table')).toBeVisible();
});

test('create account: sign-in link → form checks → new account lands on Home', async ({ page }, testInfo) => {
  await page.goto('/signin');
  await page.getByRole('link', { name: 'Create an account' }).click();
  await expect(page.getByRole('heading', { level: 1, name: 'Create account' })).toBeVisible();
  await expectNoSeriousA11yViolations(page, 'create account');

  // Empty form: every field gets its own message, nothing is sent.
  await page.getByRole('button', { name: 'Create account' }).click();
  await expect(page.getByText('Enter your name.')).toBeVisible();
  await expectNoSeriousA11yViolations(page, 'create account with errors');

  await page.getByLabel('Name').fill('E2E Nurse');
  await page.getByLabel('Email').fill(`e2e-${testInfo.project.name}@example.org`);
  await page.getByLabel('Password', { exact: true }).fill('longenough1');
  await page.getByLabel('Confirm password').fill('longenough1');
  await page.getByRole('button', { name: 'Create account' }).click();
  await expect(page.getByRole('heading', { level: 1, name: 'Hello, E2E' })).toBeVisible();
});
