/**
 * Model card lookup. `models/model_card.json` (written by scripts/make_model_card.py from evaluation
 * outputs) is the ONLY source of numbers shown in the app. Order: ML service `/model-card`, then the file
 * on disk, then `{"trained": false, "message": "not trained yet"}`. Nothing is ever made up here.
 */
import fs from 'node:fs/promises';

export const NOT_TRAINED_CARD = Object.freeze({ trained: false, message: 'not trained yet' });

const isPlainObject = (v) => typeof v === 'object' && v !== null && !Array.isArray(v);

/** Read and parse a JSON object file; null when missing or invalid. */
export async function readJsonObject(file) {
  try {
    const parsed = JSON.parse(await fs.readFile(file, 'utf8'));
    return isPlainObject(parsed) ? parsed : null;
  } catch {
    return null;
  }
}

/** Returns `{ card, source }` with source 'ml' | 'file' | 'none'. */
export async function getModelCard(ml, modelCardPath) {
  const fromMl = await ml.modelCard();
  if (isPlainObject(fromMl) && fromMl.trained !== false) return { card: fromMl, source: 'ml' };
  // ML unreachable, or it has no card of its own: the file written by the evaluation scripts wins.
  const fromFile = await readJsonObject(modelCardPath);
  if (fromFile) return { card: fromFile, source: 'file' };
  if (isPlainObject(fromMl)) return { card: fromMl, source: 'ml' };
  return { card: { ...NOT_TRAINED_CARD }, source: 'none' };
}
