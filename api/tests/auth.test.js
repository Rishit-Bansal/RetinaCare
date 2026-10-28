/** Auth: login / logout / me, cookie flags, auth required everywhere, roles, audit, login rate limiting. */
import request from 'supertest';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { DISCLAIMER } from '../src/constants.js';
import { auditEntries, count, createTestContext, createUser, loginAgent, resetDb, TEST_PASSWORD } from './helpers/context.js';

let ctx;
let worker;
let admin;

beforeAll(async () => {
  ctx = await createTestContext();
  resetDb(ctx.db);
  worker = await createUser(ctx.db, 'WORKER', 'worker@test.local');
  admin = await createUser(ctx.db, 'ADMIN', 'admin@test.local');
});

afterAll(async () => {
  await ctx.close();
});

function setCookieHeader(res) {
  const raw = res.headers['set-cookie'];
  return Array.isArray(raw) ? raw.join('\n') : String(raw ?? '');
}

describe('POST /api/auth/login', () => {
  it('signs in with valid credentials and sets an httpOnly, sameSite=lax rop_token cookie', async () => {
    const res = await request(ctx.app).post('/api/auth/login').send({ email: 'Worker@Test.local ', password: TEST_PASSWORD });
    expect(res.status).toBe(200);
    expect(res.body.user).toMatchObject({ id: worker.id, email: 'worker@test.local', role: 'WORKER' });
    expect(res.body.user.passwordHash).toBeUndefined();
    expect(Object.keys(res.body.user).sort()).toEqual(['createdAt', 'email', 'id', 'name', 'role']);
    expect(res.body.user.createdAt).toMatch(/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$/);
    const cookie = setCookieHeader(res);
    expect(cookie).toMatch(/rop_token=[^;]+/);
    expect(cookie).toMatch(/HttpOnly/i);
    expect(cookie).toMatch(/SameSite=Lax/i);
    expect(cookie).not.toMatch(/Secure/i); // secure only in production
  });

  it('rejects a wrong password and an unknown e-mail with 401 and no cookie', async () => {
    for (const body of [
      { email: 'worker@test.local', password: 'wrong-password' },
      { email: 'nobody@test.local', password: TEST_PASSWORD },
    ]) {
      const res = await request(ctx.app).post('/api/auth/login').send(body);
      expect(res.status).toBe(401);
      expect(res.body.error.code).toBe('INVALID_CREDENTIALS');
      expect(res.headers['set-cookie']).toBeUndefined();
    }
  });

  it('validates the body', async () => {
    const res = await request(ctx.app).post('/api/auth/login').send({ email: 'not-an-email' });
    expect(res.status).toBe(400);
    expect(res.body.error.code).toBe('VALIDATION_ERROR');
    // Every problem is listed: the e-mail format and the missing password.
    expect(res.body.error.details.map((d) => d.path)).toEqual(['email', 'password']);
  });

  it('rejects a body that is not valid JSON with 400 INVALID_JSON', async () => {
    const res = await request(ctx.app).post('/api/auth/login').set('Content-Type', 'application/json').send('{"email": ');
    expect(res.status).toBe(400);
    expect(res.body).toEqual({ error: { code: 'INVALID_JSON', message: expect.any(String) }, disclaimer: DISCLAIMER });
  });

  it('writes audit entries for successful and failed sign-ins', async () => {
    const ok = auditEntries(ctx.db, 'auth.login', 'userId = ?', worker.id);
    expect(ok.length).toBeGreaterThanOrEqual(1);
    expect(ok[0].ip).toBeTruthy();
    const failed = auditEntries(ctx.db, 'auth.login_failed');
    expect(failed.length).toBeGreaterThanOrEqual(2);
  });
});

describe('session', () => {
  it('GET /api/me returns the signed-in user', async () => {
    const agent = await loginAgent(ctx.app, worker.email);
    const res = await agent.get('/api/me');
    expect(res.status).toBe(200);
    expect(res.body.user).toMatchObject({ id: worker.id, role: 'WORKER' });
    expect((await agent.get('/api/auth/me')).status).toBe(200);
  });

  it('accepts a Bearer token and rejects a tampered one', async () => {
    const login = await request(ctx.app).post('/api/auth/login').send({ email: worker.email, password: TEST_PASSWORD });
    const token = /rop_token=([^;]+)/.exec(setCookieHeader(login))[1];
    expect((await request(ctx.app).get('/api/me').set('Authorization', `Bearer ${token}`)).status).toBe(200);
    const tampered = `${token.slice(0, -2)}xx`;
    const res = await request(ctx.app).get('/api/me').set('Cookie', `rop_token=${tampered}`);
    expect(res.status).toBe(401);
    expect(res.body).toEqual({ error: { code: 'UNAUTHORIZED', message: expect.any(String) }, disclaimer: DISCLAIMER });
  });

  it('logout clears the cookie; afterwards the session is gone', async () => {
    const agent = await loginAgent(ctx.app, worker.email);
    const res = await agent.post('/api/auth/logout');
    expect(res.status).toBe(200);
    expect(res.body).toEqual({ ok: true });
    expect(setCookieHeader(res)).toMatch(/rop_token=;.*Expires=Thu, 01 Jan 1970/i);
    expect((await agent.get('/api/me')).status).toBe(401);
    expect(count(ctx.db, 'AuditLog', 'action = ? AND userId = ?', 'auth.logout', worker.id)).toBe(1);
  });

  it('a deleted user loses the session immediately', async () => {
    const temp = await createUser(ctx.db, 'WORKER');
    const agent = await loginAgent(ctx.app, temp.email);
    expect((await agent.get('/api/me')).status).toBe(200);
    ctx.db.prepare('DELETE FROM "User" WHERE id = ?').run(temp.id);
    expect((await agent.get('/api/me')).status).toBe(401);
  });
});

describe('auth required', () => {
  it.each([
    ['get', '/api/me'],
    ['get', '/api/patients'],
    ['post', '/api/patients'],
    ['get', '/api/patients/some-id'],
    ['get', '/api/screenings'],
    ['post', '/api/screenings'],
    ['get', '/api/screenings/some-id'],
    ['post', '/api/screenings/some-id/images/img/retake'],
    ['get', '/api/screenings/some-id/report.pdf'],
    ['get', '/api/images/some-id'],
    ['get', '/api/images/some-id/overlays/vessels'],
    ['get', '/api/model-card'],
    ['get', '/api/audit'],
  ])('%s %s -> 401 without a session', async (method, url) => {
    const res = await request(ctx.app)[method](url);
    expect(res.status).toBe(401);
    expect(res.body.error.code).toBe('UNAUTHORIZED');
  });

  it('health is public', async () => {
    expect((await request(ctx.app).get('/api/health')).status).toBe(200);
  });

  it('unknown routes return the JSON error shape', async () => {
    const res = await request(ctx.app).get('/api/nope');
    expect(res.status).toBe(404);
    expect(res.body.error.code).toBe('NOT_FOUND');
  });
});

describe('disclaimer on every response (CLAUDE.md B0.9)', () => {
  it('sets the X-Disclaimer header on success, error, 404, health and auth responses', async () => {
    const agent = await loginAgent(ctx.app, worker.email);
    const responses = [
      await request(ctx.app).get('/api/health'),
      await request(ctx.app).get('/api/nope'),
      await request(ctx.app).get('/nope-outside-api'),
      await request(ctx.app).get('/api/patients'),
      await request(ctx.app).post('/api/auth/login').send({ email: worker.email, password: 'wrong-password' }),
      await request(ctx.app).post('/api/auth/logout'),
      await agent.get('/api/me'),
      await agent.get('/api/patients'),
    ];
    for (const res of responses) expect(res.headers['x-disclaimer']).toBe(DISCLAIMER);
  });

  it('includes a disclaimer field in error bodies, login and /api/me', async () => {
    const notFound = await request(ctx.app).get('/api/nope');
    expect(notFound.body).toEqual({ error: { code: 'NOT_FOUND', message: expect.any(String) }, disclaimer: DISCLAIMER });
    const invalid = await request(ctx.app).post('/api/auth/login').send({ email: 'not-an-email' });
    expect(invalid.body.disclaimer).toBe(DISCLAIMER);
    const login = await request(ctx.app).post('/api/auth/login').send({ email: worker.email, password: TEST_PASSWORD });
    expect(login.status).toBe(200);
    expect(login.body.disclaimer).toBe(DISCLAIMER);
    const agent = await loginAgent(ctx.app, worker.email);
    const me = await agent.get('/api/me');
    expect(me.body).toEqual({ user: expect.objectContaining({ id: worker.id }), disclaimer: DISCLAIMER });
  });
});

describe('roles', () => {
  it('the audit log is ADMIN-only', async () => {
    const asWorker = await loginAgent(ctx.app, worker.email);
    expect((await asWorker.get('/api/audit')).status).toBe(403);
    const asAdmin = await loginAgent(ctx.app, admin.email);
    const res = await asAdmin.get('/api/audit?action=auth.login');
    expect(res.status).toBe(200);
    expect(res.body.entries.length).toBeGreaterThan(0);
    expect(res.body.entries.every((e) => e.action === 'auth.login')).toBe(true);
  });

  it('audit entries keep their shape: parsed meta and the user summary', async () => {
    const asAdmin = await loginAgent(ctx.app, admin.email);
    const res = await asAdmin.get('/api/audit?limit=1&action=auth.login');
    expect(res.status).toBe(200);
    expect(res.body.entries).toHaveLength(1);
    const [entry] = res.body.entries;
    expect(Object.keys(entry).sort()).toEqual(['action', 'createdAt', 'entity', 'entityId', 'id', 'ip', 'meta', 'user', 'userId']);
    expect(entry).toMatchObject({
      action: 'auth.login',
      entity: 'User',
      userId: admin.id,
      meta: { email: admin.email, role: 'ADMIN' },
      user: { id: admin.id, email: admin.email, role: 'ADMIN', name: expect.any(String) },
    });
    const failed = await asAdmin.get('/api/audit?action=auth.login_failed');
    const unknownUser = failed.body.entries.find((e) => e.meta.email === 'nobody@test.local');
    expect(unknownUser).toMatchObject({ userId: null, user: null });
    expect((await asAdmin.get('/api/audit?limit=0')).status).toBe(400);
  });
});

describe('login rate limiting', () => {
  let limited;
  beforeAll(async () => {
    limited = await createTestContext({ loginRateLimitMax: 3 }, { db: ctx.db });
  });
  afterAll(async () => {
    await limited.close();
  });

  it('blocks further sign-in attempts after too many failures', async () => {
    for (let i = 0; i < 3; i += 1) {
      const res = await request(limited.app).post('/api/auth/login').send({ email: worker.email, password: 'bad' });
      expect(res.status).toBe(401);
    }
    const blocked = await request(limited.app).post('/api/auth/login').send({ email: worker.email, password: TEST_PASSWORD });
    expect(blocked.status).toBe(429);
    expect(blocked.body.error.code).toBe('RATE_LIMITED');
    expect(blocked.headers['ratelimit-policy'] ?? blocked.headers.ratelimit).toBeDefined();
  });

  it('cannot be bypassed by sending a different X-Forwarded-For header on each attempt', async () => {
    // Regression: with `trust proxy: loopback` any local client (or anything behind the Vite /api proxy,
    // which forwards client headers unchanged) chose its own rate-limit key via X-Forwarded-For.
    const fresh = await createTestContext({ loginRateLimitMax: 3 }, { db: ctx.db });
    try {
      for (let i = 0; i < 3; i += 1) {
        const res = await request(fresh.app)
          .post('/api/auth/login')
          .set('X-Forwarded-For', `198.51.100.${i + 1}`)
          .send({ email: worker.email, password: 'bad' });
        expect(res.status).toBe(401);
      }
      const blocked = await request(fresh.app)
        .post('/api/auth/login')
        .set('X-Forwarded-For', '198.51.100.99')
        .send({ email: worker.email, password: 'bad' });
      expect(blocked.status).toBe(429);
    } finally {
      await fresh.close();
    }
  });

  it('behind a configured proxy (TRUST_PROXY=1) limits per real client, ignoring spoofed left-most entries', async () => {
    const proxied = await createTestContext({ loginRateLimitMax: 2, trustProxy: 1 }, { db: ctx.db });
    try {
      // nginx appends the real peer address; the client controls only the entries before it.
      for (let i = 0; i < 2; i += 1) {
        const res = await request(proxied.app)
          .post('/api/auth/login')
          .set('X-Forwarded-For', `10.9.9.${i}, 203.0.113.10`)
          .send({ email: worker.email, password: 'bad' });
        expect(res.status).toBe(401);
      }
      const sameClient = await request(proxied.app)
        .post('/api/auth/login')
        .set('X-Forwarded-For', '10.9.9.77, 203.0.113.10')
        .send({ email: worker.email, password: 'bad' });
      expect(sameClient.status).toBe(429);
      const otherClient = await request(proxied.app)
        .post('/api/auth/login')
        .set('X-Forwarded-For', '203.0.113.11')
        .send({ email: worker.email, password: TEST_PASSWORD });
      expect(otherClient.status).toBe(200);
    } finally {
      await proxied.close();
    }
  });

  it('successful sign-ins do not count towards the limit', async () => {
    const fresh = await createTestContext({ loginRateLimitMax: 2 }, { db: ctx.db });
    try {
      for (let i = 0; i < 4; i += 1) {
        const res = await request(fresh.app).post('/api/auth/login').send({ email: worker.email, password: TEST_PASSWORD });
        expect(res.status).toBe(200);
      }
    } finally {
      await fresh.close();
    }
  });
});
