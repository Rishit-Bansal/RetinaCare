/**
 * Synthetic test fixtures: tiny real PNG files (generated, no dataset images) and a fixture ML response
 * that follows the CLAUDE.md B8 contract. All numbers here are test fixtures, never shown to users.
 */
import zlib from 'node:zlib';
import type { DecisionCode } from '../../src/constants';

function chunk(type: string, data: Buffer): Buffer {
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length);
  const typeBuf = Buffer.from(type, 'ascii');
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(zlib.crc32(Buffer.concat([typeBuf, data])) >>> 0);
  return Buffer.concat([len, typeBuf, data, crc]);
}

/** A valid 8-bit RGB PNG of size w x h filled with a gradient derived from `seed`. */
export function makePng(w = 16, h = 16, seed = 1): Buffer {
  const signature = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(w, 0);
  ihdr.writeUInt32BE(h, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 2; // colour type RGB
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;
  const raw = Buffer.alloc((w * 3 + 1) * h);
  for (let y = 0; y < h; y += 1) {
    const row = y * (w * 3 + 1);
    raw[row] = 0; // filter: none
    for (let x = 0; x < w; x += 1) {
      raw[row + 1 + x * 3] = (x * 16 + seed * 37) & 0xff;
      raw[row + 2 + x * 3] = (y * 16 + seed * 11) & 0xff;
      raw[row + 3 + x * 3] = (seed * 53) & 0xff;
    }
  }
  return Buffer.concat([
    signature,
    chunk('IHDR', ihdr),
    chunk('IDAT', zlib.deflateSync(raw)),
    chunk('IEND', Buffer.alloc(0)),
  ]);
}

/** Bytes that start with the JPEG magic number (enough for upload validation; not decodable). */
export function makeFakeJpeg(size = 256): Buffer {
  const buf = Buffer.alloc(size, 0x11);
  buf[0] = 0xff;
  buf[1] = 0xd8;
  buf[2] = 0xff;
  buf[3] = 0xe0;
  return buf;
}

export const FIXTURE_MODEL_VERSION = 'severity-effb3-2026.10.01';

/** Fixture VSI per decision (test values only). */
export const FIXTURE_VSI: Record<DecisionCode, number> = {
  NO_REFERRAL: 2.2,
  RETAKE: 3.1,
  NOT_SURE: 4.4,
  REFER_REVIEW: 5.6,
  REFER_URGENT: 8.3,
};

/** Decision encoded in the uploaded file name, e.g. "urgent-1.png" -> REFER_URGENT. */
export function decisionFromName(name: string): DecisionCode {
  const n = name.toUpperCase();
  if (n.includes('URGENT')) return 'REFER_URGENT';
  if (n.includes('REVIEW')) return 'REFER_REVIEW';
  if (n.includes('NOTSURE')) return 'NOT_SURE';
  if (n.includes('RETAKE')) return 'RETAKE';
  return 'NO_REFERRAL';
}

export const OVERLAY_PNG = makePng(8, 8, 7);

export function fixtureResponse(decision: DecisionCode, modelVersion = FIXTURE_MODEL_VERSION): Record<string, unknown> {
  const vsi = FIXTURE_VSI[decision];
  // Probabilities consistent with the VSI: VSI = 1 + 4 * (p1 + 2 * p2).
  // e.g. NO_REFERRAL: p = (0.80, 0.10, 0.10) -> 1 + 4 * (0.10 + 0.20) = 2.2.
  const probs: Record<DecisionCode, [number, number, number]> = {
    NO_REFERRAL: [0.8, 0.1, 0.1], // 1 + 4 * (0.10 + 0.20) = 2.2
    RETAKE: [0.6, 0.275, 0.125], // 1 + 4 * (0.275 + 0.25) = 3.1
    NOT_SURE: [0.45, 0.25, 0.3], // 1 + 4 * (0.25 + 0.60) = 4.4
    REFER_REVIEW: [0.2, 0.45, 0.35], // 1 + 4 * (0.45 + 0.70) = 5.6
    REFER_URGENT: [0.05, 0.075, 0.875], // 1 + 4 * (0.075 + 1.75) = 8.3
  };
  const [p0, p1, p2] = probs[decision];
  return {
    model_version: modelVersion,
    quality: {
      ok: decision !== 'RETAKE',
      reasons: decision === 'RETAKE' ? ['Photo is blurred'] : [],
      scores: { blur: 120.5, brightness: 98.2, glare: 0.01 },
    },
    ood: { flag: decision === 'NOT_SURE', distance: decision === 'NOT_SURE' ? 31.5 : 8.2, threshold: 20.4 },
    severity: {
      vsi,
      probs: { normal: p0, preplus: p1, plus: p2 },
      label: p2 >= p1 && p2 >= p0 ? 'plus' : p1 >= p0 ? 'preplus' : 'normal',
      confidence: Math.max(p0, p1, p2),
      calibrated: true,
      stage_probs: [0.7, 0.2, 0.05, 0.05],
    },
    bleeding: { prob: null, available: false, reason: 'fewer than 50 positive babies' },
    decision: {
      code: decision,
      reasons: decision === 'NO_REFERRAL' ? [] : [`fixture reason for ${decision}`],
    },
    evidence: {
      vessel_features: {
        tortuosity_top10: 1.234,
        tortuosity_median: 1.056,
        width_top20_px: 5.4,
        density: 0.081,
        branches: 42,
        roi_px: 120000,
        disc_found: true,
      },
      overlays: {
        vessels_png: OVERLAY_PNG.toString('base64'),
        ridge_png: '',
        gradcam_png: OVERLAY_PNG.toString('base64'),
      },
      disc: { x: 210.5, y: 220.1, diameter_px: 54.2, found: true },
    },
    disclaimer: 'Screening support only. Not a diagnosis.',
    timing_ms: 12,
  };
}
