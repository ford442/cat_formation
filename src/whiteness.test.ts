import { describe, expect, it } from 'vitest';
import {
  DEFAULT_CONFIG,
  computeSampleRegion,
  computeWhiteness,
  resolveConfig,
  type ImageDataLike,
} from './whiteness';

type RGB = [number, number, number];
const WHITE: RGB = [255, 255, 255];
const BLACK: RGB = [0, 0, 0];

/** Build a synthetic crop; `fill(x, y)` returns the colour of each pixel. */
function makeCrop(width: number, height: number, fill: (x: number, y: number) => RGB): ImageDataLike {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const [r, g, b] = fill(x, y);
      const i = (y * width + x) * 4;
      data[i] = r;
      data[i + 1] = g;
      data[i + 2] = b;
      data[i + 3] = 255;
    }
  }
  return { data, width, height };
}

const flat = { rowWeights: [1], centerBias: 0, frontSideBoost: 0 };

describe('computeWhiteness', () => {
  it('scores all-white near 1 and all-black near 0', () => {
    expect(computeWhiteness(makeCrop(10, 10, () => WHITE)).score).toBeCloseTo(1, 5);
    expect(computeWhiteness(makeCrop(10, 10, () => BLACK)).score).toBeCloseTo(0, 5);
  });

  it('matches the original unweighted formula when weighting is disabled', () => {
    // top half white, bottom half black → lightness 0.5, whiteRatio 0.5
    const crop = makeCrop(10, 10, (_, y) => (y < 5 ? WHITE : BLACK));
    const { score } = computeWhiteness(crop, flat);
    expect(score).toBeCloseTo(0.5 * 0.4 + 0.5 * 0.6, 5);
  });

  it('weighting the lower band favours a white-bottomed crop', () => {
    const whiteBottom = makeCrop(12, 12, (_, y) => (y >= 6 ? WHITE : BLACK));
    const whiteTop = makeCrop(12, 12, (_, y) => (y < 6 ? WHITE : BLACK));
    const lower = { rowWeights: [0.5, 1.5], centerBias: 0, frontSideBoost: 0 };
    expect(computeWhiteness(whiteBottom, lower).score).toBeGreaterThan(
      computeWhiteness(whiteTop, lower).score,
    );
    const upper = { rowWeights: [1.5, 0.5], centerBias: 0, frontSideBoost: 0 };
    expect(computeWhiteness(whiteTop, upper).score).toBeGreaterThan(
      computeWhiteness(whiteBottom, upper).score,
    );
  });

  it('centre bias downweights a bright strip at the side edges', () => {
    const edges = makeCrop(20, 10, (x) => (x < 3 || x >= 17 ? WHITE : BLACK));
    const noBias = computeWhiteness(edges, { ...flat, centerBias: 0 }).score;
    const biased = computeWhiteness(edges, { ...flat, centerBias: 1 }).score;
    expect(biased).toBeLessThan(noBias);
  });

  it('guesses the brighter half as the front side', () => {
    const whiteRight = makeCrop(20, 10, (x) => (x >= 10 ? WHITE : BLACK));
    const whiteLeft = makeCrop(20, 10, (x) => (x < 10 ? WHITE : BLACK));
    const r = computeWhiteness(whiteRight, { rowWeights: [1], centerBias: 0 });
    const l = computeWhiteness(whiteLeft, { rowWeights: [1], centerBias: 0 });
    expect(r.frontSide).toBe('right');
    expect(r.gradient).toBeGreaterThan(0);
    expect(l.frontSide).toBe('left');
    expect(l.gradient).toBeLessThan(0);
  });

  it('reports no front side for symmetric crops and when disabled', () => {
    const uniform = makeCrop(20, 10, () => [128, 128, 128]);
    expect(computeWhiteness(uniform).frontSide).toBe('none');

    const whiteRight = makeCrop(20, 10, (x) => (x >= 10 ? WHITE : BLACK));
    expect(computeWhiteness(whiteRight, { frontSideBoost: 0 }).frontSide).toBe('none');
  });

  it('front-side boost raises the score of a lopsided crop', () => {
    const whiteRight = makeCrop(20, 10, (x) => (x >= 10 ? WHITE : BLACK));
    const base = { rowWeights: [1], centerBias: 0 };
    const off = computeWhiteness(whiteRight, { ...base, frontSideBoost: 0 }).score;
    const on = computeWhiteness(whiteRight, { ...base, frontSideBoost: 1 }).score;
    expect(on).toBeGreaterThan(off);
  });

  it('is robust to empty crops', () => {
    const empty = { data: new Uint8ClampedArray(0), width: 0, height: 0 };
    expect(computeWhiteness(empty).score).toBe(0);
  });
});

describe('computeSampleRegion', () => {
  it('insets the box by the configured fraction', () => {
    expect(computeSampleRegion([100, 100, 200, 100], 1000, 1000, { inset: 0.1 })).toEqual({
      x: 120,
      y: 110,
      w: 160,
      h: 80,
    });
  });

  it('clamps to image bounds', () => {
    const r = computeSampleRegion([-50, -20, 3000, 3000], 400, 300, { inset: 0 });
    expect(r.x).toBe(0);
    expect(r.y).toBe(0);
    expect(r.x + r.w).toBeLessThanOrEqual(400);
    expect(r.y + r.h).toBeLessThanOrEqual(300);
  });

  it('always returns a region at least 1px in size', () => {
    const r = computeSampleRegion([10, 10, 1, 1], 100, 100, { inset: 0.45 });
    expect(r.w).toBeGreaterThanOrEqual(1);
    expect(r.h).toBeGreaterThanOrEqual(1);
  });
});

describe('resolveConfig', () => {
  it('fills defaults and sanitises bad values', () => {
    expect(resolveConfig()).toEqual(DEFAULT_CONFIG);
    const cfg = resolveConfig({ inset: 5, centerBias: -1, rowWeights: [] });
    expect(cfg.inset).toBeLessThanOrEqual(0.45);
    expect(cfg.centerBias).toBe(0);
    expect(cfg.rowWeights).toEqual(DEFAULT_CONFIG.rowWeights);
  });
});
