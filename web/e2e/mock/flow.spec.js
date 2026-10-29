/**
 * RetinaCare against the in-memory mock API at 360 / 768 / 1280 px (projects in playwright.mock.config.js), with axe
 * on every screen. The mock fails the quality check for files named "*blurry*", so the retake path is exercised.
 */
import { expect, test } from '@playwright/test';
import { expectNoSeriousA11yViolations } from '../support/a11y.js';
import {
  addAndRunPhoto,
  checkModelsAndSettings,
  checkResult,
  checkSavedSessionReportAndPdf,
  completedItems,
  fillVisitDetails,
  finishAndCheckRecord,
  registerBabyAndOpenWorkspace,
  signIn,
} from '../support/flow.js';
import { fundusPng } from '../support/images.js';

test('several photos for one baby in one workspace: add → run → add another → retake → finish → record → report', async ({ page }, testInfo) => {
  const babyCode = `E2E-${testInfo.project.name}`.toUpperCase();

  await signIn(page, 'worker@demo.local', 'Demo#2026');
  await expect(page.getByTestId('demo-banner')).toContainText('Demo mode — not trained');
  await expectNoSeriousA11yViolations(page, 'dashboard');

  await registerBabyAndOpenWorkspace(page, babyCode);
  await fillVisitDetails(page, { pmaWeeks: 34, camera: 'neo' });
  await expectNoSeriousA11yViolations(page, 'workspace: empty');

  // Photo 1.
  await addAndRunPhoto(page, { name: 'fundus-od.png', mimeType: 'image/png', buffer: fundusPng(1) }, { first: true });
  await expect(page).toHaveURL(/\/patients\/[^/]+\/screen\?session=/);
  await expect(page.getByTestId('selected-photo-name')).toHaveText('fundus-od.png');
  await checkResult(page);
  await expect(page.getByText('Demo result — models not trained')).toBeVisible();

  // Photo 2 is blurry: its result asks for a retake, done right here.
  await addAndRunPhoto(page, { name: 'blurry-os.png', mimeType: 'image/png', buffer: fundusPng(2) });
  await expect(page.getByTestId('selected-photo-name')).toHaveText('blurry-os.png');
  await expect(page.getByTestId('saved-photo').getByTestId('decision-badge')).toHaveAttribute('data-decision', 'RETAKE');
  await page.getByTestId('retake-input').setInputFiles({ name: 'fundus-os-second.png', mimeType: 'image/png', buffer: fundusPng(3) });
  await expect(page.getByTestId('selected-photo-name')).toHaveText('fundus-os-second.png', { timeout: 20_000 });
  await expect(page.getByTestId('saved-photo').getByTestId('decision-badge')).not.toHaveAttribute('data-decision', 'RETAKE');

  // Photo 3, still without leaving the page.
  await addAndRunPhoto(page, { name: 'fundus-third.png', mimeType: 'image/png', buffer: fundusPng(4) });
  await expect(completedItems(page)).toHaveCount(3);
  await expect(page.getByTestId('photo-counter')).toContainText('3 of 12');

  // Earlier results stay attached to their own photos.
  await completedItems(page).first().getByRole('button').click();
  await expect(page.getByTestId('selected-photo-name')).toHaveText('fundus-od.png');
  await expect(page.getByTestId('saved-photo').getByTestId('decision-badge')).toBeVisible();
  await completedItems(page).nth(2).getByRole('button').click();
  await expect(page.getByTestId('selected-photo-name')).toHaveText('fundus-third.png');
  await expect(page.getByTestId('session-summary')).toContainText('most urgent of 3 photos');

  await finishAndCheckRecord(page, babyCode, 1);
  const pdfName = await checkSavedSessionReportAndPdf(page, babyCode);
  expect(pdfName).toContain('.pdf');

  await checkModelsAndSettings(page, true);
});

test('wrong file types are refused with a message; a queued photo can be removed before running', async ({ page }) => {
  await signIn(page, 'worker@demo.local', 'Demo#2026', false);
  await page.goto('/patients/p-3/screen');
  await expect(page.getByRole('heading', { level: 1, name: 'Screening · BABY-003' })).toBeVisible();

  await page.getByTestId('photo-input').setInputFiles({ name: 'notes.txt', mimeType: 'text/plain', buffer: Buffer.from('x') });
  await expect(page.getByTestId('file-messages')).toContainText('notes.txt');
  await expect(page.getByTestId('queue-item')).toHaveCount(0);

  await page.getByTestId('photo-input').setInputFiles({ name: 'fundus-a.png', mimeType: 'image/png', buffer: fundusPng(5) });
  await expect(page.getByTestId('queue-item')).toHaveCount(1);
  await page.getByTestId('pending-photo').getByRole('button', { name: 'Remove' }).click();
  await expect(page.getByTestId('queue-item')).toHaveCount(0);
  await expect(page.getByTestId('photo-dropzone')).toBeVisible();
});

/** Layout at the six target viewports: no horizontal page scroll; full-page screenshots kept for review. */
const VIEWPORTS = [
  [390, 844],
  [768, 1024],
  [1024, 768],
  [1366, 768],
  [1440, 900],
  [1920, 1080],
];
const PAGES = ['/', '/patients', '/patients/p-1', '/screenings/new', '/patients/p-3/screen', '/screenings/s-3', '/history', '/screenings/s-3/report', '/models', '/settings'];

test('every page fits 390–1920 px wide without horizontal scrolling', async ({ page }, testInfo) => {
  test.skip(testInfo.project.name !== 'desktop-1280', 'the viewports are set inside this test');
  test.setTimeout(180_000);
  await signIn(page, 'worker@demo.local', 'Demo#2026', false);
  const problems = [];
  for (const [w, h] of VIEWPORTS) {
    await page.setViewportSize({ width: w, height: h });
    for (const path of PAGES) {
      await page.goto(path);
      await expect(page.locator('h1')).toBeVisible();
      await page.waitForLoadState('networkidle');
      const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
      if (overflow > 0) problems.push(`${w}x${h} ${path}: ${overflow}px`);
      const slug = path === '/' ? 'dashboard' : path.replace(/[^a-z0-9]+/gi, '-').replace(/^-|-$/g, '');
      await page.screenshot({ path: testInfo.outputPath(`${w}x${h}-${slug}.png`), fullPage: true });
    }
  }
  expect(problems, 'pages with horizontal overflow').toEqual([]);
});

test('touch targets are large enough on the workspace result (44 px touch, 40 px mouse)', async ({ page }) => {
  await signIn(page, 'worker@demo.local', 'Demo#2026', false);
  await page.goto('/screenings/s-3');
  await expect(page.getByRole('meter')).toBeVisible();
  const small = await page.evaluate(() => {
    const min = window.matchMedia('(hover: hover) and (pointer: fine)').matches ? 40 : 44;
    return [...document.querySelectorAll('main button, main a, main [role="radio"]')]
      .filter((el) => el.offsetParent !== null && !el.closest('p, li.breadcrumb, nav[aria-label="Breadcrumb"], td, dd'))
      .map((el) => ({ el, r: el.getBoundingClientRect() }))
      .filter(({ r }) => r.height < min - 0.5)
      .map(({ el, r }) => `${el.tagName} "${(el.textContent ?? '').trim().slice(0, 30)}" ${Math.round(r.width)}x${Math.round(r.height)}`);
  });
  expect(small).toEqual([]);
});

test('the workspace works with the keyboard: photo list, image view and "Why this result?"', async ({ page }) => {
  await signIn(page, 'worker@demo.local', 'Demo#2026', false);
  await page.goto('/screenings/s-3');
  const items = completedItems(page);
  await expect(items).toHaveCount(2);
  await items.first().getByRole('button').focus();
  await page.keyboard.press('Enter');
  const panel = page.getByTestId('saved-photo');
  await expect(panel).toContainText('Photo 1 of 2');
  await items.nth(1).getByRole('button').focus();
  await page.keyboard.press('Enter');
  await expect(panel).toContainText('Photo 2 of 2');
  await panel.getByRole('radio', { name: 'Original', exact: true }).focus();
  await page.keyboard.press('ArrowRight');
  await expect(panel.getByTestId('overlay-viewer')).toHaveAttribute('data-view', 'vessels');
  const why = panel.getByRole('button', { name: 'Why this result?' });
  await why.focus();
  await page.keyboard.press('Enter');
  await expect(why).toHaveAttribute('aria-expanded', 'true');
  await expect(panel.getByTestId('vessel-table')).toBeVisible();
});

test('create account: sign-in link → form checks → new account lands on the dashboard', async ({ page }, testInfo) => {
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
  await expect(page.getByRole('heading', { level: 1, name: 'Dashboard' })).toBeVisible();
});

test('history filters, registry search and the dashboard work together', async ({ page }) => {
  await signIn(page, 'worker@demo.local', 'Demo#2026', false);
  await page.goto('/history');
  await expect(page.getByRole('heading', { level: 1, name: 'Screening history' })).toBeVisible();
  await expectNoSeriousA11yViolations(page, 'history');
  await page.getByLabel('Baby code').fill('BABY-002');
  await expect(page.getByText(/Showing 1–1 of 1/)).toBeVisible();
  await page.getByRole('link', { name: /^Open session/ }).first().click();
  await expect(page.getByRole('heading', { level: 1, name: 'Screening · BABY-002' })).toBeVisible();

  await page.goto('/patients');
  await expect(page.getByRole('heading', { level: 1, name: 'Babies' })).toBeVisible();
  await expectNoSeriousA11yViolations(page, 'babies registry');
  await page.getByLabel('Search by baby code').fill('BABY-003');
  await expect(page.getByRole('link', { name: 'BABY-003', exact: true })).toBeVisible();
  await expect(page.getByRole('link', { name: 'BABY-001', exact: true })).toHaveCount(0);
});
