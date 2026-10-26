/**
 * Client for the FastAPI ML service (docs/INTERFACES.md section 6, response contract CLAUDE.md B8).
 * Uses Node's built-in fetch/FormData; every call has a timeout. Errors are typed so routes can map
 * them to 502 responses without leaking internals.
 */
import { z } from 'zod';
import { DECISION_CODES } from '../constants';

const num = z.number().nullable();

/** Validates the B8 response. Unknown extra keys are kept (e.g. severity.stage_probs, timing_ms). */
export const MlAnalyzeResponseSchema = z.looseObject({
  model_version: z.string().min(1),
  quality: z.looseObject({
    ok: z.boolean(),
    reasons: z.array(z.string()),
    scores: z.record(z.string(), num),
  }),
  ood: z.looseObject({ flag: z.boolean(), distance: num, threshold: num }),
  severity: z.looseObject({
    vsi: num,
    probs: z.looseObject({ normal: num, preplus: num, plus: num }),
    label: z.string(),
    confidence: num,
    calibrated: z.boolean(),
  }),
  bleeding: z.looseObject({ prob: num, available: z.boolean() }),
  decision: z.looseObject({ code: z.enum(DECISION_CODES), reasons: z.array(z.string()) }),
  evidence: z.looseObject({
    vessel_features: z.record(z.string(), z.union([z.number(), z.boolean(), z.null()])),
    overlays: z.looseObject({
      vessels_png: z.string().nullable().optional(),
      ridge_png: z.string().nullable().optional(),
      gradcam_png: z.string().nullable().optional(),
    }),
    disc: z.looseObject({ x: num, y: num, diameter_px: num }),
  }),
  disclaimer: z.string(),
});

export type MlAnalyzeResponse = z.infer<typeof MlAnalyzeResponseSchema>;

export type MlErrorCode = 'ML_UNAVAILABLE' | 'ML_TIMEOUT' | 'ML_ERROR' | 'ML_BAD_RESPONSE';

export class MlError extends Error {
  readonly code: MlErrorCode;
  readonly upstreamStatus?: number;

  constructor(code: MlErrorCode, message: string, upstreamStatus?: number) {
    super(message);
    this.name = 'MlError';
    this.code = code;
    this.upstreamStatus = upstreamStatus;
  }
}

export interface AnalyzeInput {
  buffer: Buffer;
  filename: string;
  mime: string;
}

export interface AnalyzeFields {
  ga_weeks?: number | null;
  bw_grams?: number | null;
  pma_weeks?: number | null;
  camera?: string | null;
}

export interface MlHealth {
  reachable: boolean;
  status?: string;
  mode?: string;
  model_version?: string;
  components?: Record<string, boolean>;
  error?: string;
}

export interface MlService {
  analyze(input: AnalyzeInput, fields: AnalyzeFields): Promise<MlAnalyzeResponse>;
  health(): Promise<MlHealth>;
  modelCard(): Promise<unknown | null>;
}

function isAbort(err: unknown): boolean {
  const name = (err as { name?: string })?.name;
  return name === 'TimeoutError' || name === 'AbortError';
}

export class HttpMlClient implements MlService {
  constructor(
    readonly baseUrl: string,
    readonly timeoutMs: number,
    private readonly fetchImpl: typeof fetch = fetch,
  ) {}

  async analyze(input: AnalyzeInput, fields: AnalyzeFields): Promise<MlAnalyzeResponse> {
    const form = new FormData();
    const bytes = new Uint8Array(input.buffer.buffer as ArrayBuffer, input.buffer.byteOffset, input.buffer.byteLength);
    form.append('image', new Blob([bytes], { type: input.mime }), input.filename);
    for (const [k, v] of Object.entries(fields)) {
      if (v !== undefined && v !== null && v !== '') form.append(k, String(v));
    }
    let res: Response;
    try {
      res = await this.fetchImpl(`${this.baseUrl}/v1/analyze`, {
        method: 'POST',
        body: form,
        signal: AbortSignal.timeout(this.timeoutMs),
      });
    } catch (err) {
      if (isAbort(err)) throw new MlError('ML_TIMEOUT', `The analysis service did not answer within ${this.timeoutMs} ms.`);
      throw new MlError('ML_UNAVAILABLE', 'The analysis service is not reachable.');
    }
    let body: unknown;
    try {
      body = await res.json();
    } catch {
      body = undefined;
    }
    if (!res.ok) {
      const detail = (body as { detail?: unknown; error?: { message?: string } } | undefined) ?? {};
      const msg =
        typeof detail.detail === 'string'
          ? detail.detail
          : typeof detail.error?.message === 'string'
            ? detail.error.message
            : `HTTP ${res.status}`;
      throw new MlError('ML_ERROR', `The analysis service could not analyse the image (${msg}).`, res.status);
    }
    const parsed = MlAnalyzeResponseSchema.safeParse(body);
    if (!parsed.success) {
      const first = parsed.error.issues[0];
      throw new MlError(
        'ML_BAD_RESPONSE',
        `The analysis service returned an unexpected response${first ? ` (${first.path.join('.')}: ${first.message})` : ''}.`,
      );
    }
    return parsed.data;
  }

  async health(): Promise<MlHealth> {
    try {
      const res = await this.fetchImpl(`${this.baseUrl}/health`, { signal: AbortSignal.timeout(3000) });
      if (!res.ok) return { reachable: false, error: `HTTP ${res.status}` };
      const body = (await res.json()) as Record<string, unknown>;
      return {
        reachable: true,
        status: typeof body.status === 'string' ? body.status : undefined,
        mode: typeof body.mode === 'string' ? body.mode : undefined,
        model_version: typeof body.model_version === 'string' ? body.model_version : undefined,
        components:
          body.components && typeof body.components === 'object'
            ? (body.components as Record<string, boolean>)
            : undefined,
      };
    } catch (err) {
      return { reachable: false, error: isAbort(err) ? 'timeout' : 'unreachable' };
    }
  }

  async modelCard(): Promise<unknown | null> {
    try {
      const res = await this.fetchImpl(`${this.baseUrl}/model-card`, { signal: AbortSignal.timeout(5000) });
      if (!res.ok) return null;
      const body: unknown = await res.json();
      return body && typeof body === 'object' ? body : null;
    } catch {
      return null;
    }
  }
}
