/**
 * A tiny Express server that imitates the FastAPI ML service (docs/INTERFACES.md section 6):
 * GET /health, GET /model-card, POST /v1/analyze (multipart "image" + optional fields).
 * Behaviour is controlled through the mutable `state` object:
 *   mode        'ok' (fixture response) | 'error500' (HTTP 500) | 'garbage' (200 with a body that breaks the contract)
 *   failOnCall  when set, only the N-th analyze call (1-based, counted from the last reset) fails with HTTP 500
 *   modelVersion, modelCard (body for GET /model-card; null -> 404), calls (every analyze call received)
 */
import express from 'express';
import multer from 'multer';
import { decisionFromName, fixtureResponse, FIXTURE_MODEL_VERSION, variantFromName } from './fixtures.js';

const initialState = () => ({
  mode: 'ok',
  failOnCall: null,
  modelVersion: FIXTURE_MODEL_VERSION,
  modelCard: null,
  calls: [],
});

/** Start the fake service on a free port: `{ url, state, reset(), close() }`. */
export async function startFakeMl() {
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
    const fields = {};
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
    res.json(fixtureResponse(decisionFromName(file.originalname), state.modelVersion, variantFromName(file.originalname)));
  });

  const server = await new Promise((resolve) => {
    const s = app.listen(0, '127.0.0.1', () => resolve(s));
  });
  const { port } = server.address();
  return {
    url: `http://127.0.0.1:${port}`,
    state,
    reset() {
      Object.assign(state, initialState());
    },
    close: () =>
      new Promise((resolve) => {
        server.closeAllConnections?.();
        server.close(() => resolve());
      }),
  };
}
