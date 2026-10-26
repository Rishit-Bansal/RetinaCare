/** SVG geometry of the VSI gauge (pure functions, unit-tested). */
// Geometry: a half circle from VSI 1 (left) over the top to VSI 9 (right).
export const CX = 120;
export const CY = 120;
export const R = 96;
export const STROKE = 18;

/** Point on the arc for a fraction f in [0, 1] (0 = left end, 1 = right end). */
export function arcPoint(f: number, r = R): { x: number; y: number } {
  const theta = Math.PI - f * Math.PI;
  return { x: CX + r * Math.cos(theta), y: CY - r * Math.sin(theta) };
}

export function arcPath(f1: number, f2: number): string {
  const a = arcPoint(f1);
  const b = arcPoint(f2);
  return `M ${a.x.toFixed(2)} ${a.y.toFixed(2)} A ${R} ${R} 0 0 1 ${b.x.toFixed(2)} ${b.y.toFixed(2)}`;
}
