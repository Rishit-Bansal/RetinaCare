/**
 * A tiny Express server that imitates the FastAPI ML service (docs/INTERFACES.md section 6):
 * GET /health, GET /model-card, POST /v1/analyze (multipart "image" + optional fields).
 * Behaviour is controlled through the mutable `state` object.
 */
import type { AddressInfo } from 'node:net';
import type { Server } from 'node:http';
import express from 'express';
import multer from 'multer';
import { decisionFromName, fixtureResponse, FIXTURE_MODEL_VERSION } from './fixtures';

export interface AnalyzeCall {
  filename: string;
  mime: string;
  size: number;
  fields: Record<string, string>;
}

export interface FakeMlState {
  /** ok: fixture response; error500: HTTP 500; garbage: 200 with a body that breaks the contract. */
  mode: 'ok' | 'error500' | 'garbage';
  /** When set, only the N-th analyze call (1-based, counted from the last reset) fails with HTTP 500. */
  failOnCall: number | null;
  modelVersion: string;
  /** Body for GET /model-card; null -> 404. */
  modelCard: Record<string, unknown> | null;
  calls: AnalyzeCall[];
}

export interface FakeMl {
  url: string;
  state: FakeMlState;
  reset(): void;
  close(): Promise<void>;
}

const initialState = (): FakeMlState => ({
  mode: 'ok',
  failOnCall: null,
  modelVersion: FIXTURE_MODEL_VERSION,
  modelCard: null,
  calls: [],
});

export async function startFakeMl(): Promise<FakeMl> {
  const state = initialState();
  const app = express();
  const upload = multer({ storage: multer.memoryStorage() });

  app.get('/health', (_req, res) => {
    res.json({
      status: 'ok',
      mode: state.modelVersion === 'STUB' ? 'stub' : 'real',
      model_version: state.modelVersion,
      providers: ['CPUExecutionProvider'],
      components: { severity: true, vessel: true, disc: true, ridge: true, ood: true, bleeding: false },
    });
  });

  app.get('/model-card', (_req, res) => {
    if (state.modelCard === null) {
      res.status(404).json({ detail: 'not found' });
      return;
    }
    res.json(state.modelCard);
  });

  app.post('/v1/analyze', upload.single('image'), (req, res) => {
    const file = req.file;
    const fields: Record<string, string> = {};
    for (const [k, v] of Object.entries(req.body ?? {})) fields[k] = String(v);
    state.calls.push({ filename: file?.originalname ?? '', mime: file?.mimetype ?? '', size: file?.size ?? 0, fields });
    if (!file) {
      res.status(422).json({ detail: 'image is required' });
      return;
    }
    if (file.originalname.toUpperCase().includes('CORRUPT')) {
      res.status(422).json({ detail: 'cannot decode image' });
      return;
    }
    if (state.mode === 'error500' || (state.failOnCall !== null && state.calls.length === state.failOnCall)) {
      res.status(500).json({ detail: 'model crashed' });
      return;
    }
    if (state.mode === 'garbage') {
      res.json({ model_version: state.modelVersion, unexpected: true });
      return;
    }
    res.json(fixtureResponse(decisionFromName(file.originalname), state.modelVersion));
  });

  const server: Server = await new Promise((resolve) => {
    const s = app.listen(0, '127.0.0.1', () => resolve(s));
  });
  const { port } = server.address() as AddressInfo;
  return {
    url: `http://127.0.0.1:${port}`,
    state,
    reset() {
      Object.assign(state, initialState());
    },
    close: () =>
      new Promise<void>((resolve) => {
        server.closeAllConnections?.();
        server.close(() => resolve());
      }),
  };
}
