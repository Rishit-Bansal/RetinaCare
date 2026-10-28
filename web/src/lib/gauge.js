/** SVG geometry of the VSI gauge (pure functions, unit-tested). */
// Geometry: a half circle from VSI 1 (left) over the top to VSI 9 (right).
export const CX = 120;
export const CY = 120;
export const R = 96;
export const STROKE = 18;

/** Point on the arc for a fraction f in [0, 1] (0 = left end, 1 = right end). */
export function arcPoint(f, r = R) {
  const theta = Math.PI - f * Math.PI;
  return { x: CX + r * Math.cos(theta), y: CY - r * Math.sin(theta) };
}

export function arcPath(f1, f2) {
  const a = arcPoint(f1);
  const b = arcPoint(f2);
  return `M ${a.x.toFixed(2)} ${a.y.toFixed(2)} A ${R} ${R} 0 0 1 ${b.x.toFixed(2)} ${b.y.toFixed(2)}`;
}

/**
 * The needle is drawn pointing at VSI 1 (left) and turned clockwise around the centre by CSS:
 * 0 degrees at VSI 1, 90 at VSI 5, 180 at VSI 9.
 */
export function needleAngle(f) {
  return Math.min(1, Math.max(0, f)) * 180;
}
