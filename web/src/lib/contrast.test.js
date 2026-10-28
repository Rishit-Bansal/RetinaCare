import { describe, expect, it } from 'vitest';
import { channelToLinear, contrastRatio, parseHex, relativeLuminance } from './contrast';

describe('WCAG contrast maths', () => {
  it('parses #RGB and #RRGGBB', () => {
    expect(parseHex('#fff')).toEqual([255, 255, 255]);
    expect(parseHex('#0F766E')).toEqual([15, 118, 110]);
    expect(() => parseHex('teal')).toThrow();
  });

  it('linearises channels on both sides of the 0.03928 knee', () => {
    // 10/255 = 0.0392157 <= 0.03928 -> linear part: 0.0392157 / 12.92 = 0.0030353
    expect(channelToLinear(10)).toBeCloseTo(0.0030353, 6);
    // 255 -> ((1 + 0.055) / 1.055)^2.4 = 1
    expect(channelToLinear(255)).toBeCloseTo(1, 10);
  });

  it('white on black is 21:1 and is symmetric', () => {
    // (1 + 0.05) / (0 + 0.05) = 21
    expect(contrastRatio('#FFFFFF', '#000000')).toBeCloseTo(21, 10);
    expect(contrastRatio('#000000', '#FFFFFF')).toBeCloseTo(21, 10);
    expect(contrastRatio('#123456', '#123456')).toBeCloseTo(1, 10);
  });

  it('#777777 on white is just below AA (4.48:1)', () => {
    // c = 119/255 = 0.466667; ((c + 0.055) / 1.055)^2.4 = 0.494471^2.4 = 0.184475 = L (grey: all channels equal)
    // ratio = 1.05 / (0.184475 + 0.05) = 4.478
    expect(relativeLuminance('#777777')).toBeCloseTo(0.184475, 5);
    expect(contrastRatio('#777777', '#FFFFFF')).toBeCloseTo(4.478, 2);
  });

  it('primary #0F766E on white is 5.47:1', () => {
    // R 15 -> 0.004776, G 118 -> 0.181166, B 110 -> 0.156376
    // L = 0.2126*0.004776 + 0.7152*0.181166 + 0.0722*0.156376 = 0.141875; ratio = 1.05 / 0.191875 = 5.472
    expect(relativeLuminance('#0F766E')).toBeCloseTo(0.141875, 4);
    expect(contrastRatio('#0F766E', '#FFFFFF')).toBeCloseTo(5.472, 2);
  });
});
