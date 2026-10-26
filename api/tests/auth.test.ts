/** Auth: login / logout / me, cookie flags, auth required everywhere, roles, audit, login rate limiting. */
import request from 'supertest';
import { DISCLAIMER } from '../src/constants';
import { createTestContext, createUser, loginAgent, resetDb, TEST_PASSWORD, type TestContext, type TestUser } from './helpers/context';

let ctx: TestContext;
let worker: TestUser;
let admin: TestUser;

beforeAll(async () => {
  ctx = await createTestContext();
  await resetDb(ctx.prisma);
  worker = await createUser(ctx.prisma, 'WORKER', 'worker@test.local');
  admin = await createUser(ctx.prisma, 'ADMIN', 'admin@test.local');
});

afterAll(async () => {
  await ctx.close();
});

function setCookieHeader(res: request.Response): string {
  const raw = res.headers['set-cookie'] as unknown;
  return Array.isArray(raw) ? raw.join('\n') : String(raw ?? '');
}

describe('POST /api/auth/login', () => {
  it('signs in with valid credentials and sets an httpOnly, sameSite=lax rop_token cookie', async () => {
    const res = await request(ctx.app).post('/api/auth/login').send({ email: 'Worker@Test.local ', password: TEST_PASSWORD });
    expect(res.status).toBe(200);
    expect(res.body.user).toMatchObject({ id: worker.id, email: 'worker@test.local', role: 'WORKER' });
    expect(res.body.user.passwordHash).toBeUndefined();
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
  });

  it('writes audit entries for successful and failed sign-ins', async () => {
    const ok = await ctx.prisma.auditLog.findMany({ where: { action: 'auth.login', userId: worker.id } });
    expect(ok.length).toBeGreaterThanOrEqual(1);
    expect(ok[0]!.ip).toBeTruthy();
    const failed = await ctx.prisma.auditLog.findMany({ where: { action: 'auth.login_failed' } });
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
    const token = /rop_token=([^;]+)/.exec(setCookieHeader(login))![1]!;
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
    expect(setCookieHeader(res)).toMatch(/rop_token=;.*Expires=Thu, 01 Jan 1970/i);
    expect((await agent.get('/api/me')).status).toBe(401);
    expect(await ctx.prisma.auditLog.count({ where: { action: 'auth.logout', userId: worker.id } })).toBe(1);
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
  ] as const)('%s %s -> 401 without a session', async (method, url) => {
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
    expect(res.body.entries.every((e: { action: string }) => e.action === 'auth.login')).toBe(true);
  });
});

describe('login rate limiting', () => {
  let limited: TestContext;
  beforeAll(async () => {
    limited = await createTestContext({ loginRateLimitMax: 3 });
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
    const fresh = await createTestContext({ loginRateLimitMax: 3 });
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
    const proxied = await createTestContext({ loginRateLimitMax: 2, trustProxy: 1 });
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
    const fresh = await createTestContext({ loginRateLimitMax: 2 });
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
