/**
 * Mock fixtures for development, unit tests and the e2e:mock Playwright project.
 *
 * Everything here imitates the API's STUB mode (docs/INTERFACES.md §6-7): results carry
 * `modelVersion: "STUB"` and `demoMode: true`, so the UI labels them "Demo mode — not trained". The numbers are
 * deterministic placeholders derived from a hash of the input (like the ML stub), never presented as real results.
 */
export const MOCK_DISCLAIMER = 'Screening support only. Not a diagnosis.';
export const MOCK_MODEL_VERSION = 'STUB';

export const MOCK_USER = {
  id: 'u-worker',
  email: 'worker@demo.local',
  name: 'Asha Worker',
  role: 'WORKER',
  createdAt: '2026-09-01T08:00:00.000Z',
};

/** The seed account (same as the API seed). */
export const MOCK_PASSWORD = 'Demo#2026';

/** FNV-1a 32-bit hash. */
export function fnv1a(s) {
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h >>> 0;
}

/** mulberry32 PRNG: deterministic floats in [0, 1). */
export function prng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const round = (v, d = 3) => Math.round(v * 10 ** d) / 10 ** d;

/** Placeholder quality reasons (wording like the ML service's rule-based quality check). */
const QUALITY_REASONS = [
  'image is blurry: vessels are not sharp enough',
  'image is too dark inside the field of view',
  'strong glare covers part of the retina',
];

/** An SVG document as an `<img src>` (data URI). */
export function svgDataUri(svg) {
  return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`;
}

/**
 * Deterministic STUB result in the API's stored-result shape (api/src/services/serialize `serializeResult`).
 * Mock-only decision rule (no tuned thresholds exist yet): the plus rules of CLAUDE.md B5.6 with placeholder cut-offs.
 * Like the ML service's STUB mode there is no ROP-signs rule: `rop_threshold` / `rop_flag` are null and the app shows
 * "Demo mode: no ROP reading". `opts`: { imageId, qualityFail? (force RETAKE) }.
 */
export function stubResult(seed, opts) {
  const rand = prng(fnv1a(seed));
  // CORN-style probabilities from two sigmoids (CLAUDE.md B5.1): p = (1-a, a-ab, ab).
  const a = 0.1 + 0.85 * rand();
  const b = 0.05 + 0.9 * rand();
  const probs = { normal: round(1 - a), preplus: round(a - a * b), plus: round(a * b) };
  const vsi = round(1 + 4 * (probs.preplus + 2 * probs.plus), 2);
  const confidence = Math.max(probs.normal, probs.preplus, probs.plus);
  const label = confidence === probs.normal ? 'normal' : confidence === probs.preplus ? 'preplus' : 'plus';
  const qualityOk = !opts.qualityFail;
  const quality = {
    ok: qualityOk,
    reasons: qualityOk ? [] : [QUALITY_REASONS[Math.floor(rand() * QUALITY_REASONS.length)] ?? QUALITY_REASONS[0]],
    scores: {
      blur: round(qualityOk ? 120 + 200 * rand() : 10 + 20 * rand(), 1),
      brightness: round(60 + 80 * rand(), 1),
      glare: round(0.02 * rand(), 4),
    },
  };
  // Placeholder stage-evidence numbers (demo only). Like the ML service's STUB mode, no review threshold or flag is
  // sent and the decision ignores them, so the app shows "Demo mode: no ROP reading".
  const ropProb = round(Math.min(1, a * 1.1));
  let code;
  let reasons;
  if (!qualityOk) {
    code = 'RETAKE';
    reasons = [...quality.reasons];
  } else if (confidence < 0.45) {
    code = 'NOT_SURE';
    reasons = ['the model is not confident about this photo'];
  } else if (probs.plus >= 0.5 || vsi >= 7) {
    code = 'REFER_URGENT';
    reasons = [`plus probability ${Math.round(probs.plus * 100)}%`, `VSI ${vsi.toFixed(1)} is in the plus zone`];
  } else if (probs.preplus + probs.plus >= 0.5) {
    code = 'REFER_REVIEW';
    reasons = [`pre-plus or plus probability ${Math.round((probs.preplus + probs.plus) * 100)}%`];
  } else {
    code = 'NO_REFERRAL';
    reasons = ['vessels look closest to normal'];
  }
  const base = `/api/images/${encodeURIComponent(opts.imageId)}/overlays`;
  return {
    id: `r-${opts.imageId}`,
    modelVersion: MOCK_MODEL_VERSION,
    demoMode: true,
    vsi,
    probs,
    decision: { code, reasons },
    severity: {
      vsi, probs, label, confidence: round(confidence), calibrated: false,
      rop_prob: ropProb, rop_threshold: null, rop_flag: null,
      stage_probs: { none: round(1 - a), stage1: round(a * 0.4), stage2: round(a * 0.4), stage3: round(a * 0.2) },
    },
    quality,
    ood: { flag: false, distance: round(5 + 10 * rand(), 2), threshold: 20 },
    bleeding: { prob: null, available: false, reason: 'not enough positive babies; folded into the unusual-image check' },
    evidence: {
      vessel_features: {
        tortuosity_top10: round(1.05 + 0.35 * rand()),
        tortuosity_median: round(1.01 + 0.08 * rand()),
        width_top20_px: round(5 + 5 * rand(), 2),
        density: round(0.06 + 0.1 * rand(), 4),
        branches: Math.floor(20 + 60 * rand()),
        roi_px: 90000,
        disc_found: rand() > 0.2,
      },
      disc: { x: 320, y: 300, diameter_px: 72, found: true },
      // Storage URLs as the API serializer writes them; no ridge overlay in stub mode.
      overlays: { vessels: `${base}/vessels`, ridge: null, gradcam: `${base}/gradcam` },
    },
    stub_components: ['severity', 'vessel', 'disc', 'ridge', 'ood', 'bleeding'],
    createdAt: '2026-10-01T09:00:00.000Z',
  };
}

/** A stylised fundus placeholder (SVG) for seeded mock images — clearly labelled as a demo image. */
export function fundusSvg(seed, label = 'Demo image') {
  const rand = prng(fnv1a(seed));
  const vessels = Array.from({ length: 8 }, (_, i) => {
    const ang = (i / 8) * Math.PI * 2 + rand() * 0.4;
    const x2 = 320 + Math.cos(ang) * 260;
    const y2 = 320 + Math.sin(ang) * 260;
    const cx = 320 + Math.cos(ang + 0.5) * 140;
    const cy = 320 + Math.sin(ang + 0.5) * 140;
    return `<path d="M320 320 Q${cx.toFixed(0)} ${cy.toFixed(0)} ${x2.toFixed(0)} ${y2.toFixed(0)}" stroke="#8b1e1e" stroke-width="${(3 + rand() * 4).toFixed(1)}" fill="none" stroke-linecap="round"/>`;
  }).join('');
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 640"><rect width="640" height="640" fill="#000"/><defs><radialGradient id="g" cx="50%" cy="50%" r="50%"><stop offset="0" stop-color="#f0a35e"/><stop offset="1" stop-color="#9c4a1c"/></radialGradient></defs><circle cx="320" cy="320" r="290" fill="url(#g)"/>${vessels}<circle cx="320" cy="320" r="36" fill="#fbe3b0"/><text x="320" y="610" font-family="sans-serif" font-size="22" fill="#fff" text-anchor="middle">${label}</text></svg>`;
}

/** Placeholder overlay (SVG) — labelled so nobody mistakes it for model output. */
export function overlaySvg(kind) {
  const color = kind === 'gradcam' ? '#f59e0b' : '#2dd4bf';
  const body =
    kind === 'gradcam'
      ? '<circle cx="320" cy="320" r="200" fill="#f59e0b" fill-opacity="0.35"/><circle cx="320" cy="320" r="110" fill="#ef4444" fill-opacity="0.45"/>'
      : Array.from({ length: 10 }, (_, i) => {
          const ang = (i / 10) * Math.PI * 2;
          return `<path d="M320 320 L${(320 + Math.cos(ang) * 270).toFixed(0)} ${(320 + Math.sin(ang) * 270).toFixed(0)}" stroke="${color}" stroke-width="5"/>`;
        }).join('');
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 640"><rect width="640" height="640" fill="#111"/><circle cx="320" cy="320" r="290" fill="#3a2a20"/>${body}<text x="320" y="610" font-family="sans-serif" font-size="22" fill="#fff" text-anchor="middle">Demo overlay (${kind}) — not a model output</text></svg>`;
}

/** Minimal valid one-page PDF (Helvetica text lines), used for the mock report download. */
export function minimalPdf(lines) {
  const esc = (s) => s.replace(/[^\x20-\x7e]/g, '-').replace(/([()\\])/g, '\\$1');
  const text = lines.map((l, i) => `BT /F1 ${i === 0 ? 16 : 11} Tf 56 ${780 - i * 22} Td (${esc(l)}) Tj ET`).join('\n');
  const objects = [
    '<< /Type /Catalog /Pages 2 0 R >>',
    '<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
    '<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>',
    `<< /Length ${text.length} >>\nstream\n${text}\nendstream`,
    '<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>',
  ];
  let out = '%PDF-1.4\n';
  const offsets = [];
  objects.forEach((o, i) => {
    offsets.push(out.length);
    out += `${i + 1} 0 obj\n${o}\nendobj\n`;
  });
  const xref = out.length;
  out += `xref\n0 ${objects.length + 1}\n0000000000 65535 f \n`;
  out += offsets.map((o) => `${String(o).padStart(10, '0')} 00000 n \n`).join('');
  out += `trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xref}\n%%EOF\n`;
  return new TextEncoder().encode(out);
}
