/**
 * GET /api/stats: counts for the dashboard, computed from the database on every request (no cached or typed numbers).
 * { patients, screenings, images, screeningsLast7Days, byDecision: { REFER_URGENT, REFER_REVIEW, NOT_SURE, RETAKE,
 *   NO_REFERRAL }, lastScreeningAt }  -- `images` counts current photos (retaken photos are not counted twice);
 * `byDecision` counts screenings by their summary decision (most urgent photo).
 */
import { DECISION_CODES, DISCLAIMER } from '../constants.js';

export function statsHandler({ db }) {
  return (_req, res) => {
    const one = (sql, ...params) => db.prepare(sql).get(...params).n;
    const byDecision = Object.fromEntries(DECISION_CODES.map((c) => [c, 0]));
    for (const row of db.prepare('SELECT summaryDecision AS code, COUNT(*) AS n FROM "Screening" GROUP BY summaryDecision').all()) {
      if (row.code in byDecision) byDecision[row.code] = row.n;
    }
    const since = new Date(Date.now() - 7 * 24 * 3600 * 1000).toISOString();
    const last = db.prepare('SELECT MAX(date) AS d FROM "Screening"').get().d ?? null;
    res.json({
      patients: one('SELECT COUNT(*) AS n FROM "Patient"'),
      screenings: one('SELECT COUNT(*) AS n FROM "Screening"'),
      images: one('SELECT COUNT(*) AS n FROM "Image" WHERE replacedAt IS NULL'),
      screeningsLast7Days: one('SELECT COUNT(*) AS n FROM "Screening" WHERE date >= ?', since),
      byDecision,
      lastScreeningAt: last,
      disclaimer: DISCLAIMER,
    });
  };
}
