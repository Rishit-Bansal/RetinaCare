/** Model card proxy + fallbacks, and the health endpoint. */
import fs from 'node:fs';
import path from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import request from 'supertest';
import { afterAll, beforeAll, beforeEach, describe, expect, it } from 'vitest';
import { DISCLAIMER } from '../src/constants.js';
import { createTestContext, createUser, loginAgent, resetDb } from './helpers/context.js';

let ctx;
let agent;
let user;

beforeAll(async () => {
  ctx = await createTestContext();
  resetDb(ctx.db);
  user = await createUser(ctx.db, 'SPECIALIST');
  agent = await loginAgent(ctx.app, user.email);
});

beforeEach(() => {
  ctx.fakeMl.reset();
  fs.rmSync(ctx.config.modelCardPath, { force: true });
});

afterAll(async () => {
  await ctx.close();
});

describe('GET /api/model-card', () => {
  it('proxies the ML service card', async () => {
    ctx.fakeMl.state.modelCard = { model_version: 'severity-effb3-2026.10.01', metrics: { from: 'eval script' } };
    const res = await agent.get('/api/model-card');
    expect(res.status).toBe(200);
    expect(res.headers['x-model-card-source']).toBe('ml');
    expect(res.body).toEqual({ model_version: 'severity-effb3-2026.10.01', metrics: { from: 'eval script' }, disclaimer: DISCLAIMER });
  });

  it('falls back to models/model_card.json when the ML service has no card', async () => {
    fs.writeFileSync(ctx.config.modelCardPath, JSON.stringify({ model_version: 'from-file', trained: true }));
    const res = await agent.get('/api/model-card');
    expect(res.headers['x-model-card-source']).toBe('file');
    expect(res.body).toMatchObject({ model_version: 'from-file', trained: true, disclaimer: DISCLAIMER });
  });

  it('prefers the file over an ML "not trained yet" answer', async () => {
    ctx.fakeMl.state.modelCard = { trained: false, message: 'not trained yet' };
    fs.writeFileSync(ctx.config.modelCardPath, JSON.stringify({ model_version: 'from-file' }));
    const res = await agent.get('/api/model-card');
    expect(res.body.model_version).toBe('from-file');
  });

  it('says "not trained yet" when there is no card anywhere (and ignores an invalid file)', async () => {
    fs.writeFileSync(ctx.config.modelCardPath, '{ not json');
    const res = await agent.get('/api/model-card');
    expect(res.status).toBe(200);
    expect(res.headers['x-model-card-source']).toBe('none');
    expect(res.body).toEqual({ trained: false, message: 'not trained yet', disclaimer: DISCLAIMER });
  });

  it('says "not trained yet" when the ML service is down and no file exists', async () => {
    const down = await createTestContext({ mlUrl: 'http://127.0.0.1:1' }, { db: ctx.db });
    try {
      const a = await loginAgent(down.app, user.email);
      const res = await a.get('/api/model-card');
      expect(res.body).toMatchObject({ trained: false, message: 'not trained yet' });
    } finally {
      await down.close();
    }
  });
});

describe('GET /api/health', () => {
  it('reports database and ML reachability', async () => {
    const res = await request(ctx.app).get('/api/health');
    expect(res.status).toBe(200);
    expect(res.body).toMatchObject({
      status: 'ok',
      db: { ok: true },
      ml: { reachable: true, mode: 'real', model_version: 'severity-effb3-2026.10.01' },
      mode: 'real',
      demoMode: false,
      disclaimer: DISCLAIMER,
    });
    expect(res.body.ml.components).toMatchObject({ severity: true, bleeding: false });
    expect(Number.isNaN(Date.parse(res.body.time))).toBe(false);
  });

  it('flags demo mode when the ML service runs stub models', async () => {
    ctx.fakeMl.state.modelVersion = 'STUB';
    const res = await request(ctx.app).get('/api/health');
    expect(res.body).toMatchObject({ mode: 'stub', modelVersion: 'STUB', demoMode: true });
  });

  it('is degraded (but 200) when the ML service is down', async () => {
    const down = await createTestContext({ mlUrl: 'http://127.0.0.1:1' }, { db: ctx.db });
    try {
      const res = await request(down.app).get('/api/health');
      expect(res.status).toBe(200);
      expect(res.body.status).toBe('degraded');
      expect(res.body.ml).toEqual({ reachable: false, error: 'unreachable' });
      expect(res.body.mode).toBe('unknown');
    } finally {
      await down.close();
    }
  });

  it('is 503 when the database is down', async () => {
    const closed = new DatabaseSync(':memory:');
    closed.close();
    const noDb = await createTestContext({}, { db: closed });
    try {
      const res = await request(noDb.app).get('/api/health');
      expect(res.status).toBe(503);
      expect(res.body.status).toBe('error');
      expect(res.body.db.ok).toBe(false);
      // Public endpoint: the driver's error text stays in the server log.
      expect(JSON.stringify(res.body)).not.toMatch(/not open|sqlite/i);
      expect(res.body.db.error).toBe('unreachable');
    } finally {
      await noDb.close();
    }
  });

  it('does not reveal database error details (e.g. the file path) when the database file is unreadable', async () => {
    const file = path.join(ctx.tmpDir, 'secret-folder', 'not-a-database.sqlite');
    fs.mkdirSync(path.dirname(file), { recursive: true });
    fs.writeFileSync(file, 'this is not an SQLite database file, just some text that is long enough to be read');
    const broken = new DatabaseSync(file);
    const badDb = await createTestContext({}, { db: broken });
    try {
      const res = await request(badDb.app).get('/api/health');
      expect(res.status).toBe(503);
      expect(JSON.stringify(res.body)).not.toMatch(/secret-folder|not-a-database|file is not a database/i);
      expect(res.body.db).toEqual({ ok: false, error: 'unreachable' });
      // Requests that need the database fail with the generic 500 error shape, without details.
      const login = await request(badDb.app).post('/api/auth/login').send({ email: user.email, password: 'whatever' });
      expect(login.status).toBe(500);
      expect(login.body).toEqual({
        error: { code: 'INTERNAL', message: 'Something went wrong on the server.' },
        disclaimer: DISCLAIMER,
      });
    } finally {
      await badDb.close();
      broken.close();
    }
  });

  it('applies security headers and CORS for the web origin', async () => {
    const res = await request(ctx.app).get('/api/health').set('Origin', 'http://localhost:5173');
    expect(res.headers['access-control-allow-origin']).toBe('http://localhost:5173');
    expect(res.headers['access-control-allow-credentials']).toBe('true');
    expect(res.headers['x-content-type-options']).toBe('nosniff');
    expect(res.headers['x-powered-by']).toBeUndefined();
    expect(res.headers['access-control-expose-headers']).toContain('X-Model-Card-Source');
    const other = await request(ctx.app).get('/api/health').set('Origin', 'http://evil.example');
    expect(other.headers['access-control-allow-origin']).toBeUndefined();
  });
});
