/**
 * PDF screening report (pdfkit, A4, one page per screening).
 *
 * Layout: header (project name, disclaimer box, demo banner when the stub model produced the results,
 * baby / visit details, summary decision) -> one block per photo (decision badge in words + colour +
 * symbol, VSI gauge 1-9 with normal / pre-plus / plus zones, class probabilities, confidence, quality /
 * unusual-image / bleeding flags with reasons, vessel measurements, thumbnails of the photo and the vessel
 * overlay) -> footer (model version, demo-mode note, generation time, disclaimer again).
 *
 * Every number printed is a stored model output for that photo; no metric is computed or invented here.
 * Text uses the bundled DejaVu Sans TTF (npm `dejavu-fonts-ttf`) so Unicode renders correctly.
 */
import fs from 'node:fs';
import PDFDocument from 'pdfkit';
import {
  DECISION_DISPLAY,
  DISCLAIMER,
  PROJECT_NAME,
  STUB_MODEL_VERSION,
  VSI_MAX,
  VSI_MIN,
  VSI_ZONES,
  type DecisionCode,
} from '../constants';
import type { Storage } from '../storage';
import { isDecisionCode } from './decision';
import { overlayKeys, screeningModelVersions, type ImageWithResult, type ScreeningFull } from './serialize';

type Doc = PDFKit.PDFDocument;
type Json = Record<string, unknown>;

const PAGE_W = 595.28;
const PAGE_H = 841.89;
const M = 36;
const CONTENT_W = PAGE_W - 2 * M;
const FOOTER_TOP = PAGE_H - 62;

const COLORS = {
  text: '#1F2933',
  muted: '#5B6670',
  primary: '#0F766E',
  border: '#D9D4CC',
  surface: '#F7F5F2',
  danger: '#C53030',
  dangerBg: '#FFF5F5',
  demoBg: '#FEFCBF',
  demoText: '#744210',
} as const;

export const CAMERA_LABELS: Readonly<Record<string, string>> = {
  retcam3: 'RetCam 3',
  retcam_envision: 'RetCam Envision',
  retcam_shuttle: 'RetCam Shuttle',
  retcam: 'RetCam',
  phoenix_icon: 'Phoenix ICON',
  neo: '3nethra Neo',
  unknown: 'Not recorded',
};

const EYE_LABELS: Readonly<Record<string, string>> = {
  OD: 'Right eye (OD)',
  OS: 'Left eye (OS)',
  UNKNOWN: 'Eye not recorded',
};

interface Fonts {
  regular: string;
  bold: string;
  /** False when the TTF could not be found and the built-in Helvetica is used (ASCII symbols only). */
  unicode: boolean;
}

let fontPaths: { regular: string; bold: string } | null | undefined;

/** Locate the bundled DejaVu Sans TTFs. */
export function resolveFontPaths(): { regular: string; bold: string } | null {
  if (fontPaths !== undefined) return fontPaths;
  try {
    const regular = require.resolve('dejavu-fonts-ttf/ttf/DejaVuSans.ttf');
    const bold = require.resolve('dejavu-fonts-ttf/ttf/DejaVuSans-Bold.ttf');
    fontPaths = fs.existsSync(regular) && fs.existsSync(bold) ? { regular, bold } : null;
  } catch {
    fontPaths = null;
  }
  return fontPaths;
}

function setupFonts(doc: Doc): Fonts {
  const paths = resolveFontPaths();
  if (paths) {
    doc.registerFont('Body', paths.regular);
    doc.registerFont('Body-Bold', paths.bold);
    return { regular: 'Body', bold: 'Body-Bold', unicode: true };
  }
  return { regular: 'Helvetica', bold: 'Helvetica-Bold', unicode: false };
}

const asObj = (v: unknown): Json => (v && typeof v === 'object' && !Array.isArray(v) ? (v as Json) : {});
const asNum = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null);
const asStrings = (v: unknown): string[] => (Array.isArray(v) ? v.filter((x): x is string => typeof x === 'string') : []);

export function fmt(v: unknown, digits = 2, suffix = ''): string {
  const n = asNum(v);
  return n === null ? 'n/a' : `${n.toFixed(digits)}${suffix}`;
}

export function pct(v: unknown): string {
  const n = asNum(v);
  return n === null ? 'n/a' : `${Math.round(n * 100)}%`;
}

export function vsiZoneLabel(vsi: number): string {
  const zone = VSI_ZONES.find((z) => vsi < z.to) ?? VSI_ZONES[VSI_ZONES.length - 1];
  return zone.label.toLowerCase();
}

function isoDate(d: Date): string {
  return d.toISOString().slice(0, 10);
}

function isoMinute(d: Date): string {
  return `${d.toISOString().slice(0, 16).replace('T', ' ')} UTC`;
}

class PageWriter {
  constructor(
    readonly doc: Doc,
    readonly fonts: Fonts,
  ) {}

  sym(s: string): string {
    if (this.fonts.unicode) return s;
    const ascii: Record<string, string> = { '▲': '!', '●': '*', '✓': 'OK', '↻': '<>', '—': '-', '·': '-', '–': '-' };
    return s.replace(/[▲●✓↻—·–]/g, (c) => ascii[c] ?? '');
  }

  /**
   * Write text clipped to `maxLines` lines (with an ellipsis) and return its rendered height.
   * Positions are absolute, so pdfkit never adds pages on its own.
   */
  text(
    s: string,
    x: number,
    y: number,
    width: number,
    opts: { size?: number; bold?: boolean; color?: string; maxLines?: number; align?: 'left' | 'center' | 'right' } = {},
  ): number {
    const size = opts.size ?? 8;
    const lineGap = size * 0.2;
    const str = this.sym(s);
    this.doc
      .font(opts.bold ? this.fonts.bold : this.fonts.regular)
      .fontSize(size)
      .fillColor(opts.color ?? COLORS.text);
    // pdfkit advances each line by the font's line height plus lineGap.
    const lineH = this.doc.currentLineHeight(true) + lineGap;
    const maxH = lineH * (opts.maxLines ?? 1) + 0.5;
    const needed = this.doc.heightOfString(str, { width, lineGap });
    const h = Math.min(needed, maxH);
    this.doc.text(str, x, y, {
      width,
      height: maxH,
      ellipsis: true,
      lineGap,
      align: opts.align ?? 'left',
      lineBreak: (opts.maxLines ?? 1) > 1,
    });
    return h;
  }

  badge(code: string, x: number, y: number, size = 8): number {
    const d = isDecisionCode(code) ? DECISION_DISPLAY[code] : DECISION_DISPLAY.NOT_SURE;
    const label = this.sym(`${d.symbol}  ${d.label}`);
    this.doc.font(this.fonts.bold).fontSize(size);
    const w = this.doc.widthOfString(label) + 12;
    const h = size + 8;
    this.doc.save().roundedRect(x, y, w, h, 3).fill(d.color).restore();
    this.doc.fillColor(d.textColor).text(label, x + 6, y + 4, { width: w - 12, lineBreak: false });
    return w;
  }

  /** VSI gauge bar: zones normal / pre-plus / plus over 1-9 with a marker at the value. Returns height used. */
  gauge(vsi: number | null, x: number, y: number, width: number): number {
    const { doc } = this;
    const value = vsi === null ? 'not available' : `${vsi.toFixed(1)} of ${VSI_MAX} (${vsiZoneLabel(vsi)} zone)`;
    this.text(`Vascular Severity Index (VSI): ${value}`, x, y, width, { size: 7.5, bold: true });
    const barY = y + 15;
    const barH = 7;
    const span = VSI_MAX - VSI_MIN;
    const px = (v: number) => x + ((Math.min(Math.max(v, VSI_MIN), VSI_MAX) - VSI_MIN) / span) * width;
    for (const z of VSI_ZONES) {
      doc.save().rect(px(z.from), barY, px(z.to) - px(z.from), barH).fill(z.color).restore();
    }
    doc.save().lineWidth(0.5).rect(x, barY, width, barH).stroke(COLORS.border).restore();
    for (let t = VSI_MIN; t <= VSI_MAX; t += 1) {
      doc.save().lineWidth(0.4).moveTo(px(t), barY + barH).lineTo(px(t), barY + barH + 2).stroke(COLORS.muted).restore();
    }
    if (vsi !== null) {
      const mx = px(vsi);
      doc.save().lineWidth(1.6).moveTo(mx, barY - 2).lineTo(mx, barY + barH + 2).stroke(COLORS.text).restore();
      doc
        .save()
        .moveTo(mx - 3, barY - 4)
        .lineTo(mx + 3, barY - 4)
        .lineTo(mx, barY - 1)
        .fill(COLORS.text)
        .restore();
    }
    const labelY = barY + barH + 2.5;
    for (const z of VSI_ZONES) {
      const zx = px(z.from);
      const zw = px(z.to) - zx;
      this.text(`${z.label} (${z.from}–${z.to})`, zx, labelY, zw, { size: 5.5, color: COLORS.muted, align: 'center' });
    }
    return labelY + 8 - y;
  }

  async thumbnail(storage: Storage, key: string | null, x: number, y: number, size: number, caption: string, missing: string) {
    const { doc } = this;
    let drawn = false;
    if (key) {
      try {
        const buf = await storage.get(key);
        doc.save().rect(x, y, size, size).fill('#000000').restore();
        doc.image(buf, x, y, { fit: [size, size], align: 'center', valign: 'center' });
        drawn = true;
      } catch {
        drawn = false;
      }
    }
    if (!drawn) {
      doc.save().rect(x, y, size, size).fill(COLORS.surface).restore();
      this.text(missing, x + 4, y + size / 2 - 8, size - 8, { size: 6, color: COLORS.muted, align: 'center', maxLines: 2 });
    }
    doc.save().lineWidth(0.5).rect(x, y, size, size).stroke(COLORS.border).restore();
    this.text(caption, x, y + size + 2, size, { size: 6, color: COLORS.muted, align: 'center' });
  }
}

function qualityLine(q: Json): string {
  if (q.ok === true) return 'Photo quality: acceptable';
  const reasons = asStrings(q.reasons);
  return `Photo quality: not acceptable${reasons.length ? ` — ${reasons.join('; ')}` : ''}`;
}

function oodLine(o: Json): string {
  const detail =
    asNum(o.distance) !== null && asNum(o.threshold) !== null
      ? ` (distance ${fmt(o.distance, 1)}, threshold ${fmt(o.threshold, 1)})`
      : '';
  return `Unusual image: ${o.flag === true ? 'FLAGGED — please refer' : 'not flagged'}${detail}`;
}

function bleedingLine(b: Json): string {
  if (b.available !== true) return 'Bleeding: probe not available — covered by the unusual-image flag';
  return `Bleeding probability: ${pct(b.prob)}`;
}

function vesselLine(features: Json): string {
  if (Object.keys(features).length === 0) return 'Vessel measurements: not available';
  const branches = asNum(features.branches);
  return (
    `Vessels: tortuosity top-10 ${fmt(features.tortuosity_top10, 3)}, median ${fmt(features.tortuosity_median, 3)}` +
    ` · width top-20% ${fmt(features.width_top20_px, 1, ' px')} · density ${fmt(features.density, 3)}` +
    ` · branches ${branches === null ? 'n/a' : String(Math.round(branches))}` +
    (features.disc_found === false ? ' · optic disc not found (centre estimate used)' : '')
  );
}

async function drawImageBlock(
  w: PageWriter,
  storage: Storage,
  img: ImageWithResult,
  index: number,
  y: number,
  h: number,
  textSize: number,
): Promise<void> {
  const { doc } = w;
  doc.save().lineWidth(0.6).roundedRect(M, y, CONTENT_W, h, 4).stroke(COLORS.border).restore();
  const pad = 8;
  const r = img.result;
  const thumbTop = y + pad + 18;
  const thumb = Math.max(40, Math.min(h - pad * 2 - 28, 96));
  const colX = M + pad + 2 * thumb + 18;
  const colW = M + CONTENT_W - pad - colX;

  const title = `Photo ${index + 1} · ${EYE_LABELS[img.eye] ?? img.eye}`;
  w.text(title, M + pad, y + pad + 1, colX - M - pad - 6, { size: 9, bold: true });
  if (r) w.badge(r.decision, colX, y + pad - 2, 8.5);
  else w.text('Not analysed', colX, y + pad + 1, colW, { size: 8.5, color: COLORS.danger, bold: true });

  const keys = r ? overlayKeys(r.evidence) : { vessels: null, ridge: null, gradcam: null };
  await w.thumbnail(storage, img.path, M + pad, thumbTop, thumb, 'Photo', 'Photo not available');
  await w.thumbnail(storage, keys.vessels, M + pad + thumb + 6, thumbTop, thumb, 'Vessel map', 'No vessel map from this model');

  let cy = thumbTop;
  if (!r) {
    w.text('No result is stored for this photo.', colX, cy, colW, { size: 7.5 });
    return;
  }
  const severity = asObj(r.severity);
  const probs = asObj(r.probs);
  cy += w.gauge(asNum(r.vsi), colX, cy, colW) + 3;
  const calibrated = severity.calibrated === true ? 'calibrated' : 'not calibrated';
  const lineH = textSize * 1.4;
  const bottom = y + h - pad;
  const rows: Array<{ text: string; bold?: boolean; color?: string; lines?: number }> = [
    {
      text:
        `Normal ${pct(probs.normal)} · pre-plus ${pct(probs.preplus)} · plus ${pct(probs.plus)}` +
        ` · confidence ${pct(severity.confidence)} (${calibrated})`,
      lines: 2,
    },
    { text: qualityLine(asObj(r.quality)), color: asObj(r.quality).ok === true ? COLORS.text : COLORS.danger, lines: 2 },
    { text: oodLine(asObj(r.ood)), color: asObj(r.ood).flag === true ? COLORS.danger : COLORS.text },
    { text: bleedingLine(asObj(r.bleeding)) },
    { text: `Why this result: ${asStrings(r.reasons).join('; ') || 'no extra reasons given'}`, lines: 2 },
    { text: vesselLine(asObj(asObj(r.evidence).vessel_features)), lines: 2 },
  ];
  for (const row of rows) {
    const maxLines = Math.max(1, Math.min(row.lines ?? 1, Math.floor((bottom - cy) / lineH)));
    if (bottom - cy < lineH - 1) break;
    cy += w.text(row.text, colX, cy, colW, { size: textSize, color: row.color, bold: row.bold, maxLines }) + 1.6;
  }
}

function summaryCode(s: ScreeningFull): DecisionCode {
  return isDecisionCode(s.summaryDecision) ? s.summaryDecision : 'NOT_SURE';
}

async function drawScreeningPage(doc: Doc, fonts: Fonts, storage: Storage, s: ScreeningFull, generatedAt: Date) {
  doc.addPage({ size: 'A4', margin: 0 });
  const w = new PageWriter(doc, fonts);
  const versions = screeningModelVersions(s);
  const demo = versions.includes(STUB_MODEL_VERSION);

  // Header
  w.text(PROJECT_NAME, M, 26, CONTENT_W, { size: 9, bold: true, color: COLORS.primary });
  w.text('ROP screening report', M, 39, CONTENT_W, { size: 16, bold: true });
  let y = 64;
  doc.save().lineWidth(1).roundedRect(M, y, CONTENT_W, 24, 4).fillAndStroke(COLORS.dangerBg, COLORS.danger).restore();
  w.text(DISCLAIMER, M, y + 6, CONTENT_W, { size: 11, bold: true, color: COLORS.danger, align: 'center' });
  y += 30;
  if (demo) {
    doc.save().roundedRect(M, y, CONTENT_W, 18, 3).fill(COLORS.demoBg).restore();
    w.text('DEMO MODE — NOT TRAINED: these results come from stub models, not from a trained model.', M, y + 4.5, CONTENT_W, {
      size: 8,
      bold: true,
      color: COLORS.demoText,
      align: 'center',
    });
    y += 24;
  }

  const p = s.patient;
  const cells: Array<[string, string]> = [
    ['Baby code', p.babyCode],
    ['Gestational age', p.gaWeeks === null ? 'not recorded' : `${fmt(p.gaWeeks, 1)} weeks`],
    ['Birth weight', p.bwGrams === null ? 'not recorded' : `${Math.round(p.bwGrams)} g`],
    ['Postmenstrual age', s.pmaWeeks === null ? 'not recorded' : `${fmt(s.pmaWeeks, 1)} weeks`],
    ['Screening date', isoDate(s.date)],
    ['Operator', s.operator?.name ?? 'unknown'],
    ['Camera', s.camera ? (CAMERA_LABELS[s.camera] ?? s.camera) : 'not recorded'],
    ['Photos', String(s.images.length)],
  ];
  const cellW = CONTENT_W / 4;
  cells.forEach(([label, value], i) => {
    const cx = M + (i % 4) * cellW;
    const cy = y + Math.floor(i / 4) * 26;
    w.text(label, cx, cy, cellW - 6, { size: 6.5, color: COLORS.muted });
    w.text(value, cx, cy + 9, cellW - 6, { size: 9.5, bold: i === 0 });
  });
  y += 54;
  w.text('Summary for this visit:', M, y + 3, 120, { size: 9, bold: true });
  w.badge(summaryCode(s), M + 122, y, 9);
  w.text('(highest-priority decision among the photos)', M + 300, y + 4, CONTENT_W - 300, { size: 7, color: COLORS.muted });
  y += 24;

  // Photo blocks
  const n = Math.max(1, s.images.length);
  const gap = 6;
  const available = FOOTER_TOP - 8 - y;
  const blockH = Math.min((available - gap * (n - 1)) / n, 190);
  const textSize = n <= 2 ? 8 : 7;
  for (let i = 0; i < s.images.length; i += 1) {
    await drawImageBlock(w, storage, s.images[i]!, i, y + i * (blockH + gap), blockH, textSize);
  }
  if (s.images.length === 0) w.text('No photos are stored for this screening.', M, y, CONTENT_W, { size: 9 });

  // Footer
  doc.save().lineWidth(0.5).moveTo(M, FOOTER_TOP).lineTo(M + CONTENT_W, FOOTER_TOP).stroke(COLORS.border).restore();
  const versionText = versions.length ? [...new Set(versions)].join(', ') : 'n/a';
  w.text(`Model version: ${versionText}`, M, FOOTER_TOP + 6, CONTENT_W / 2, { size: 7.5, bold: true });
  if (demo) {
    w.text('DEMO MODE — NOT TRAINED', M + CONTENT_W / 2, FOOTER_TOP + 6, CONTENT_W / 2, {
      size: 7.5,
      bold: true,
      color: COLORS.danger,
      align: 'right',
    });
  }
  w.text(`Generated ${isoMinute(generatedAt)} · Screening ${s.id}`, M, FOOTER_TOP + 17, CONTENT_W, { size: 6.5, color: COLORS.muted });
  w.text(DISCLAIMER, M, FOOTER_TOP + 30, CONTENT_W, { size: 9, bold: true, color: COLORS.danger, align: 'center' });
}

export interface ReportOptions {
  generatedAt?: Date;
}

/** Render the report (one A4 page per screening) into a PDF buffer. */
export async function renderScreeningReport(
  screenings: readonly ScreeningFull[],
  storage: Storage,
  opts: ReportOptions = {},
): Promise<Buffer> {
  const generatedAt = opts.generatedAt ?? new Date();
  const first = screenings[0];
  const doc = new PDFDocument({
    autoFirstPage: false,
    size: 'A4',
    margin: 0,
    info: {
      Title: first ? `ROP screening report ${first.patient.babyCode} ${isoDate(first.date)}` : 'ROP screening report',
      Author: PROJECT_NAME,
      Subject: DISCLAIMER,
      Keywords: 'ROP screening support',
      CreationDate: generatedAt,
    },
  });
  const chunks: Buffer[] = [];
  const done = new Promise<Buffer>((resolve, reject) => {
    doc.on('data', (c: Buffer) => chunks.push(c));
    doc.on('end', () => resolve(Buffer.concat(chunks)));
    doc.on('error', reject);
  });
  const fonts = setupFonts(doc);
  try {
    for (const s of screenings) await drawScreeningPage(doc, fonts, storage, s, generatedAt);
    if (screenings.length === 0) {
      doc.addPage({ size: 'A4', margin: 0 });
      new PageWriter(doc, fonts).text(DISCLAIMER, M, M, CONTENT_W, { size: 11, bold: true });
    }
  } finally {
    doc.end();
  }
  return done;
}
