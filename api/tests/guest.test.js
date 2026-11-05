/** "Continue as guest": POST /api/auth/guest (shared WORKER account, signs in, audit, unreachable by password, switch). */
import request from 'supertest';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { loadConfig } from '../src/config.js';
import { DISCLAIMER, GUEST_EMAIL } from '../src/constants.js';
import { auditEntries, count, createTestContext, resetDb } from './helpers/context.js';

let ctx;

beforeAll(async () => {
  ctx = await createTestContext();
  resetDb(ctx.db);
});

afterAll(async () => {
  await ctx.close();
});

describe('POST /api/auth/guest', () => {
  it('signs in the guest account as a health worker and the session works', async () => {
    const agent = request.agent(ctx.app);
    const res = await agent.post('/api/auth/guest').send({});
    expect(res.status).toBe(200);
    expect(res.body).toEqual({
      user: { id: expect.any(String), email: GUEST_EMAIL, name: 'Guest', role: 'WORKER', createdAt: expect.any(String) },
      disclaimer: DISCLAIMER,
    });
    expect(String(res.headers['set-cookie'])).toMatch(/rop_token=[^;]+/);
    const me = await agent.get('/api/me');
    expect(me.status).toBe(200);
    expect(me.body.user.email).toBe(GUEST_EMAIL);
    expect(auditEntries(ctx.db, 'auth.guest', 'userId = ?', res.body.user.id)).toHaveLength(1);
  });

  it('reuses one shared account and never takes a role from the request body', async () => {
    const before = count(ctx.db, 'User');
    const a = await request(ctx.app).post('/api/auth/guest').send({ role: 'ADMIN' });
    const b = await request(ctx.app).post('/api/auth/guest').send({});
    expect(a.status).toBe(200);
    expect(b.body.user.id).toBe(a.body.user.id);
    expect(a.body.user.role).toBe('WORKER');
    expect(count(ctx.db, 'User')).toBe(before);
  });

  it('cannot be reached with a password or claimed with sign-up', async () => {
    const row = ctx.db.prepare('SELECT passwordHash FROM "User" WHERE email = ?').get(GUEST_EMAIL);
    expect(row.passwordHash).toMatch(/^\$2[aby]\$/);
    const login = await request(ctx.app).post('/api/auth/login').send({ email: GUEST_EMAIL, password: 'anything' });
    expect(login.status).toBe(400); // not a valid e-mail address
    const reg = await request(ctx.app).post('/api/auth/register').send({ name: 'X', email: GUEST_EMAIL, password: 'longenough1' });
    expect(reg.status).toBe(400);
  });

  it('is advertised by the health check', async () => {
    expect((await request(ctx.app).get('/api/health')).body.guestEnabled).toBe(true);
  });

  it('refuses a cross-site form post (login CSRF): JSON only, no cookie', async () => {
    const res = await request(ctx.app)
      .post('/api/auth/guest')
      .set('Origin', 'https://evil.example')
      .type('form')
      .send('x=1');
    expect(res.status).toBe(415);
    expect(res.body.error.code).toBe('JSON_REQUIRED');
    expect(res.headers['set-cookie']).toBeUndefined();
    const empty = await request(ctx.app).post('/api/auth/guest'); // no body at all
    expect(empty.status).toBe(415);
  });
});

describe('guest sign-in rate limiting', () => {
  it('counts successful guest sign-ins too', async () => {
    const limited = await createTestContext({ loginRateLimitMax: 2 });
    try {
      for (let i = 0; i < 2; i += 1) expect((await request(limited.app).post('/api/auth/guest').send({})).status).toBe(200);
      const blocked = await request(limited.app).post('/api/auth/guest').send({});
      expect(blocked.status).toBe(429);
      expect(blocked.body.error.code).toBe('RATE_LIMITED');
      expect(auditEntries(limited.db, 'auth.guest')).toHaveLength(2);
    } finally {
      await limited.close();
    }
  });
});

describe('guest access switched off (ALLOW_GUEST=false)', () => {
  it('returns 403 GUEST_DISABLED, creates nothing, and health says so', async () => {
    const off = await createTestContext({ allowGuest: false });
    try {
      const before = count(off.db, 'User');
      const res = await request(off.app).post('/api/auth/guest').send({});
      expect(res.status).toBe(403);
      expect(res.body.error.code).toBe('GUEST_DISABLED');
      expect(res.headers['set-cookie']).toBeUndefined();
      expect(count(off.db, 'User')).toBe(before);
      expect((await request(off.app).get('/api/health')).body.guestEnabled).toBe(false);
    } finally {
      await off.close();
    }
  });

  it('defaults to on, except in production, and can be switched either way', () => {
    expect(loadConfig({ NODE_ENV: 'test' }).allowGuest).toBe(true);
    expect(loadConfig({ NODE_ENV: 'development' }).allowGuest).toBe(true);
    expect(loadConfig({ NODE_ENV: 'test', ALLOW_GUEST: 'false' }).allowGuest).toBe(false);
    const prod = { NODE_ENV: 'production', JWT_SECRET: 'a-production-secret-long-enough' };
    expect(loadConfig(prod).allowGuest).toBe(false);
    expect(loadConfig({ ...prod, ALLOW_GUEST: 'true' }).allowGuest).toBe(true);
  });
});
