import { describe, expect, it } from 'vitest';
import { http, HttpResponse } from 'msw';
import { ApiError, buildScreeningForm, createScreening, getMe, login, reportPdfPath } from './client';
import { server, session } from '../test/server';

describe('API client', () => {
  it('builds the multipart screening form exactly as INTERFACES §7 expects', () => {
    const a = new File(['a'], 'a.jpg', { type: 'image/jpeg' });
    const b = new File(['b'], 'b.png', { type: 'image/png' });
    const form = buildScreeningForm({
      patientId: 'p-1',
      pmaWeeks: 34.5,
      camera: 'neo',
      date: '2026-10-20',
      photos: [
        { file: a, eye: 'OD' },
        { file: b, eye: 'OS' },
      ],
    });
    expect(form.get('patientId')).toBe('p-1');
    expect(form.get('pmaWeeks')).toBe('34.5');
    expect(form.get('camera')).toBe('neo');
    expect(form.get('date')).toBe('2026-10-20');
    expect(form.get('eyes')).toBe('["OD","OS"]');
    const images = form.getAll('images') as File[];
    expect(images.map((f) => f.name)).toEqual(['a.jpg', 'b.png']);
  });

  it('omits optional fields that were not given', () => {
    const form = buildScreeningForm({ patientId: 'p', photos: [{ file: new File(['a'], 'a.jpg', { type: 'image/jpeg' }), eye: 'OS' }] });
    expect(form.has('pmaWeeks')).toBe(false);
    expect(form.has('camera')).toBe(false);
  });

  it('refuses 0 photos before calling the API', async () => {
    await expect(createScreening({ patientId: 'p', photos: [] })).rejects.toMatchObject({ code: 'PHOTO_COUNT' });
  });

  it('turns JSON error bodies into ApiError with status, code and message', async () => {
    const attempt = login({ email: 'x@y.z', password: 'nope' });
    await expect(attempt).rejects.toBeInstanceOf(ApiError);
    await expect(login({ email: 'x@y.z', password: 'nope' })).rejects.toMatchObject({
      status: 401,
      code: 'INVALID_CREDENTIALS',
      message: 'Email or password is not correct.',
    });
  });

  it('uses a friendly message when the error body is not JSON', async () => {
    server.use(http.get('*/api/me', () => new HttpResponse('oops', { status: 503 })));
    await expect(getMe()).rejects.toMatchObject({ status: 503, code: 'HTTP_503' });
  });

  it('getMe returns null when signed out and the user when signed in', async () => {
    expect(await getMe()).toBeNull();
    session.setSignedIn(true);
    expect((await getMe())?.email).toBe('worker@demo.local');
  });

  it('builds the report PDF path', () => {
    expect(reportPdfPath('s 1')).toBe('/api/screenings/s%201/report.pdf');
  });
});
