/** Self-service sign-up: POST /api/auth/register (WORKER role only, signs in, audit, duplicates, validation, limits). */
import request from 'supertest';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { loadConfig } from '../src/config.js';
import { DISCLAIMER } from '../src/constants.js';
import { auditEntries, count, createTestContext, createUser, resetDb } from './helpers/context.js';

let ctx;

beforeAll(async () => {
  ctx = await createTestContext();
  resetDb(ctx.db);
  await createUser(ctx.db, 'WORKER', 'taken@test.local');
});

afterAll(async () => {
  await ctx.close();
});

function setCookieHeader(res) {
  const raw = res.headers['set-cookie'];
  return Array.isArray(raw) ? raw.join('\n') : String(raw ?? '');
}

describe('POST /api/auth/register', () => {
  it('creates a WORKER account, signs it in and the session works', async () => {
    const agent = request.agent(ctx.app);
    const res = await agent
      .post('/api/auth/register')
      .send({ name: '  Rishit Bansal ', email: 'New.User@Test.local ', password: 'longenough1' });
    expect(res.status).toBe(201);
    expect(res.body).toEqual({
      user: { id: expect.any(String), email: 'new.user@test.local', name: 'Rishit Bansal', role: 'WORKER', createdAt: expect.any(String) },
      disclaimer: DISCLAIMER,
    });
    expect(res.headers['x-disclaimer']).toBe(DISCLAIMER);
    const cookie = setCookieHeader(res);
    expect(cookie).toMatch(/rop_token=[^;]+/);
    expect(cookie).toMatch(/HttpOnly/i);
    const me = await agent.get('/api/me');
    expect(me.status).toBe(200);
    expect(me.body.user.email).toBe('new.user@test.local');
    // The password is stored hashed, never in plain text.
    const row = ctx.db.prepare('SELECT passwordHash FROM "User" WHERE email = ?').get('new.user@test.local');
    expect(row.passwordHash).not.toContain('longenough1');
    expect(row.passwordHash).toMatch(/^\$2[aby]\$/);
    // The new account can sign in again with its password.
    const login = await request(ctx.app).post('/api/auth/login').send({ email: 'new.user@test.local', password: 'longenough1' });
    expect(login.status).toBe(200);
    expect(auditEntries(ctx.db, 'auth.register', 'userId = ?', res.body.user.id)).toHaveLength(1);
  });

  it('never grants a role from the request body', async () => {
    const res = await request(ctx.app)
      .post('/api/auth/register')
      .send({ name: 'Sneaky', email: 'sneaky@test.local', password: 'longenough1', role: 'ADMIN' });
    expect(res.status).toBe(201);
    expect(res.body.user.role).toBe('WORKER');
  });

  it('rejects an e-mail that already has an account with 409 EMAIL_TAKEN (case-insensitive)', async () => {
    const before = count(ctx.db, 'User');
    const res = await request(ctx.app).post('/api/auth/register').send({ name: 'Dup', email: 'TAKEN@test.local', password: 'longenough1' });
    expect(res.status).toBe(409);
    expect(res.body).toEqual({
      error: { code: 'EMAIL_TAKEN', message: 'An account with this e-mail already exists. Sign in instead.' },
      disclaimer: DISCLAIMER,
    });
    expect(setCookieHeader(res)).not.toMatch(/rop_token=[^;]+/);
    expect(count(ctx.db, 'User')).toBe(before);
  });

  it('validates name, e-mail and password (at least 8 characters) and lists every problem', async () => {
    const res = await request(ctx.app).post('/api/auth/register').send({ name: ' ', email: 'not-an-email', password: 'short' });
    expect(res.status).toBe(400);
    expect(res.body.error.code).toBe('VALIDATION_ERROR');
    expect(res.body.error.details.map((d) => d.path)).toEqual(['name', 'email', 'password']);
    expect(res.body.error.details.find((d) => d.path === 'password').message).toBe('Use at least 8 characters');
  });

  it('health reports that sign-up is enabled', async () => {
    const res = await request(ctx.app).get('/api/health');
    expect(res.body.signupEnabled).toBe(true);
  });
});

describe('sign-up switched off (ALLOW_SIGNUP=false)', () => {
  it('returns 403 SIGNUP_DISABLED, creates nothing, and health says so', async () => {
    const off = await createTestContext({ allowSignup: false });
    try {
      const before = count(off.db, 'User');
      const res = await request(off.app).post('/api/auth/register').send({ name: 'A', email: 'a@test.local', password: 'longenough1' });
      expect(res.status).toBe(403);
      expect(res.body.error.code).toBe('SIGNUP_DISABLED');
      expect(count(off.db, 'User')).toBe(before);
      expect((await request(off.app).get('/api/health')).body.signupEnabled).toBe(false);
    } finally {
      await off.close();
    }
  });
});

describe('sign-up rate limiting', () => {
  it('blocks further sign-ups from one client after the limit (successful ones count too)', async () => {
    const limited = await createTestContext({ loginRateLimitMax: 2 });
    try {
      for (let i = 0; i < 2; i += 1) {
        const ok = await request(limited.app).post('/api/auth/register').send({ name: `U${i}`, email: `u${i}@test.local`, password: 'longenough1' });
        expect(ok.status).toBe(201);
      }
      const blocked = await request(limited.app).post('/api/auth/register').send({ name: 'U9', email: 'u9@test.local', password: 'longenough1' });
      expect(blocked.status).toBe(429);
      expect(blocked.body.error.code).toBe('RATE_LIMITED');
    } finally {
      await limited.close();
    }
  });
});

describe('ALLOW_SIGNUP environment variable', () => {
  it('defaults to on and can be switched off', () => {
    expect(loadConfig({ NODE_ENV: 'test' }).allowSignup).toBe(true);
    expect(loadConfig({ NODE_ENV: 'test', ALLOW_SIGNUP: 'false' }).allowSignup).toBe(false);
  });
});
