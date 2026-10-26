/**
 * Model card lookup. `models/model_card.json` (written by scripts/make_model_card.py from evaluation
 * outputs) is the ONLY source of numbers shown in the app. Order: ML service `/model-card`, then the file
 * on disk, then `{"trained": false, "message": "not trained yet"}`. Nothing is ever made up here.
 */
import fs from 'node:fs/promises';
import type { MlService } from './ml';

export const NOT_TRAINED_CARD = Object.freeze({ trained: false, message: 'not trained yet' });

export type ModelCardSource = 'ml' | 'file' | 'none';

export interface ModelCardLookup {
  card: Record<string, unknown>;
  source: ModelCardSource;
}

const isPlainObject = (v: unknown): v is Record<string, unknown> =>
  typeof v === 'object' && v !== null && !Array.isArray(v);

/** Read and parse a JSON object file; null when missing or invalid. */
export async function readJsonObject(file: string): Promise<Record<string, unknown> | null> {
  try {
    const parsed: unknown = JSON.parse(await fs.readFile(file, 'utf8'));
    return isPlainObject(parsed) ? parsed : null;
  } catch {
    return null;
  }
}

export async function getModelCard(ml: MlService, modelCardPath: string): Promise<ModelCardLookup> {
  const fromMl = await ml.modelCard();
  if (isPlainObject(fromMl) && fromMl.trained !== false) return { card: fromMl, source: 'ml' };
  // ML unreachable, or it has no card of its own: the file written by the evaluation scripts wins.
  const fromFile = await readJsonObject(modelCardPath);
  if (fromFile) return { card: fromFile, source: 'file' };
  if (isPlainObject(fromMl)) return { card: fromMl, source: 'ml' };
  return { card: { ...NOT_TRAINED_CARD }, source: 'none' };
}
