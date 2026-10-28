import { describe, expect, it } from 'vitest';
import { clampVsi, vsiFraction, vsiZone, VSI_ZONES } from './vsi';
import { arcPath, arcPoint, CX, CY, needleAngle, R } from './gauge';

describe('VSI zones (definitional: anchors 1 / 5 / 9, boundaries at expected rank 0.5 and 1.5)', () => {
  it('zone boundaries are 1 + 4*0.5 = 3 and 1 + 4*1.5 = 7', () => {
    expect(VSI_ZONES.map((z) => [z.from, z.to])).toEqual([
      [1, 3],
      [3, 7],
      [7, 9],
    ]);
  });

  it('assigns half-open zones [1,3) normal, [3,7) pre-plus, [7,9] plus', () => {
    expect(vsiZone(1).key).toBe('normal');
    expect(vsiZone(2.99).key).toBe('normal');
    expect(vsiZone(3).key).toBe('preplus');
    expect(vsiZone(6.99).key).toBe('preplus');
    expect(vsiZone(7).key).toBe('plus');
    expect(vsiZone(9).key).toBe('plus');
  });

  it('maps zones to the three status colours', () => {
    expect(VSI_ZONES.map((z) => z.status)).toEqual(['ok', 'warn', 'danger']);
  });

  it('clamps out-of-range values', () => {
    expect(clampVsi(0)).toBe(1);
    expect(clampVsi(12)).toBe(9);
    expect(vsiZone(-3).key).toBe('normal');
    expect(vsiZone(42).key).toBe('plus');
  });

  it('fraction along the scale: (v - 1) / 8', () => {
    expect(vsiFraction(1)).toBe(0);
    expect(vsiFraction(5)).toBe(0.5); // (5 - 1) / 8
    expect(vsiFraction(7)).toBe(0.75); // (7 - 1) / 8
    expect(vsiFraction(9)).toBe(1);
  });
});

describe('gauge geometry (half circle, centre (120,120), radius 96)', () => {
  it('places VSI 1 on the left, 5 at the top and 9 on the right', () => {
    // f=0: theta = pi -> (CX - R, CY) = (24, 120)
    const left = arcPoint(0);
    expect(left.x).toBeCloseTo(CX - R, 10);
    expect(left.y).toBeCloseTo(CY, 10);
    // f=0.5: theta = pi/2 -> (CX, CY - R) = (120, 24)
    const top = arcPoint(0.5);
    expect(top.x).toBeCloseTo(120, 10);
    expect(top.y).toBeCloseTo(24, 10);
    // f=1: theta = 0 -> (CX + R, CY) = (216, 120)
    const right = arcPoint(1);
    expect(right.x).toBeCloseTo(216, 10);
    expect(right.y).toBeCloseTo(120, 10);
  });

  it('builds an SVG arc path between two fractions', () => {
    expect(arcPath(0, 1)).toBe('M 24.00 120.00 A 96 96 0 0 1 216.00 120.00');
  });

  it('turns the needle clockwise from VSI 1: 0° at 1, 90° at 5, 135° at 7, 180° at 9 (clamped)', () => {
    // angle = f * 180, f = (VSI - 1) / 8: VSI 7 -> 0.75 * 180 = 135
    expect(needleAngle(0)).toBe(0);
    expect(needleAngle(0.5)).toBe(90);
    expect(needleAngle(0.75)).toBe(135);
    expect(needleAngle(1)).toBe(180);
    expect(needleAngle(1.2)).toBe(180);
    expect(needleAngle(-0.1)).toBe(0);
  });
});
