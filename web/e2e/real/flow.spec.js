/**
 * Full flow against the running stack (web :5173 → API :4000 → ML :8000). Needs E2E_IMAGE (path to a fundus
 * JPEG/PNG, e.g. one of the demo seed images); skipped with a clear message when it is not set.
 *
 * Each run creates a baby "E2E-<project>-<time>". The API has no delete endpoint, so the test cannot remove it: clean
 * test leftovers (E2E-* / REVIEW-* patients, their screenings and stored files, and the @e2e.test accounts made by the
 * sign-up test) with `npm --prefix api run db:clean-test`.
 */
import { existsSync } from 'node:fs';
import { expect, test } from '@playwright/test';
import { addPhotosAndAnalyse, checkHistory, checkReportAndPdf, checkResult, createBabyAndVisit, signIn } from '../support/flow.js';

const IMAGE = process.env.E2E_IMAGE;
const EMAIL = process.env.E2E_EMAIL ?? 'worker@demo.local';
const PASSWORD = process.env.E2E_PASSWORD ?? 'Demo#2026';

test.skip(!IMAGE, 'Set E2E_IMAGE=/path/to/fundus.jpg (and start the stack: python scripts/run.py serve) to run the real-stack e2e flow.');

test('real stack: sign in → new screening → upload → quality → result → history → report/PDF', async ({ page }, testInfo) => {
  expect(IMAGE && existsSync(IMAGE), `E2E_IMAGE does not exist: ${IMAGE}`).toBeTruthy();
  const babyCode = `E2E-${testInfo.project.name}-${Date.now().toString(36)}`.toUpperCase();

  await signIn(page, EMAIL, PASSWORD);
  await createBabyAndVisit(page, babyCode, 'retcam3');
  await addPhotosAndAnalyse(page, [IMAGE]);

  // Either the quality screen (photo needs a retake) or the result appears.
  const quality = page.getByRole('heading', { level: 1, name: /needs? a retake/ });
  const result = page.getByRole('heading', { level: 1, name: `Result for ${babyCode}` });
  await expect(quality.or(result)).toBeVisible({ timeout: 120_000 });
  if (await quality.isVisible()) {
    await expect(page.getByTestId('retake-card').getByRole('button', { name: 'Retake photo' })).toBeVisible();
    await page.getByRole('link', { name: /Skip and see the result/ }).click();
  }

  await checkResult(page, babyCode);
  await checkHistory(page, babyCode);
  await checkReportAndPdf(page);

  // The PDF endpoint itself (cookie-authenticated request in the same browser context).
  const screeningPath = new URL(page.url()).pathname.replace(/\/report$/, '');
  const res = await page.request.get(`/api${screeningPath}/report.pdf`);
  expect(res.status()).toBe(200);
  expect(res.headers()['content-type']).toContain('application/pdf');
});

test('real stack: create account → signed in on Home → sign out → sign in with the new account', async ({ page }, testInfo) => {
  const email = `signup-${testInfo.project.name}-${Date.now().toString(36)}@e2e.test`;
  await page.goto('/signup');
  await expect(page.getByRole('heading', { level: 1, name: 'Create account' })).toBeVisible();
  await page.getByLabel('Name').fill('Test Nurse');
  await page.getByLabel('Email').fill(email);
  await page.getByLabel('Password', { exact: true }).fill('longenough1');
  await page.getByLabel('Confirm password').fill('longenough1');
  await page.getByRole('button', { name: 'Create account' }).click();
  await expect(page.getByRole('heading', { level: 1, name: 'Hello, Test' })).toBeVisible();

  // The same e-mail cannot be registered twice.
  const again = await page.request.post('/api/auth/register', { data: { name: 'Dup', email, password: 'longenough1' } });
  expect(again.status()).toBe(409);

  await page.getByRole('button', { name: /sign out/i }).first().click();
  // Wait until sign-out has finished (the app returns to the sign-in page) before opening another page,
  // otherwise the navigation can cancel the logout request and the old session survives.
  await expect(page.getByRole('heading', { level: 1, name: 'Sign in' })).toBeVisible();
  await signIn(page, email, 'longenough1', false);
  await expect(page.getByRole('heading', { level: 1, name: 'Hello, Test' })).toBeVisible();
});
