/**
 * Front-whiteness scoring for a detected cat bounding box.
 *
 * Everything in this file is pure (no DOM / canvas access) so it can be unit
 * tested with synthetic pixel buffers. `ImageDataLike` is structurally
 * compatible with the browser's `ImageData`.
 *
 * Heuristics (all configurable via `WhitenessConfig`):
 *  1. Inset: shrink the bbox to drop background at the edges.
 *  2. Region weights: horizontal bands (top → bottom) and a centre bias let us
 *     favour the neck / chest area instead of weighting every pixel equally.
 *  3. Front-side guess: compare the left and right halves of the sampled
 *     region. If one is clearly brighter, treat it as the "front" and give it
 *     extra weight.
 */

export type ImageDataLike = {
  data: ArrayLike<number>; // RGBA, row-major
  width: number;
  height: number;
};

export type Box = [number, number, number, number]; // x, y, w, h

export type Rect = { x: number; y: number; w: number; h: number };

export type FrontSide = 'left' | 'right' | 'none';

export type WhitenessConfig = {
  /** Fraction of the box trimmed from each side (0–0.45). */
  inset: number;
  /**
   * Weights for equal-height horizontal bands from top to bottom of the
   * sampled region. Any length ≥ 1. e.g. [0.6, 1, 1.5] favours the lower part
   * (upright sitting cats); [1, 1.5, 0.6] favours the upper-middle.
   */
  rowWeights: number[];
  /**
   * 0 = columns weighted equally, 1 = pixels at the far left/right edge get
   * ~no weight. Reduces background bleed at the sides of the box.
   */
  centerBias: number;
  /** Per-pixel near-white threshold (0–255 on each channel). */
  whiteThreshold: number;
  /** Mix of average lightness vs. near-white pixel ratio (should sum to ~1). */
  lightnessMix: number;
  whiteRatioMix: number;
  /**
   * How much extra weight the guessed front half receives (0 disables the
   * left/right front-side heuristic). 0.5 means the front half counts 1.5×.
   */
  frontSideBoost: number;
  /**
   * Minimum left/right half-score difference (0–1) before we commit to a
   * front side. Below this the box is treated as symmetric ("none").
   */
  gradientThreshold: number;
};

export const DEFAULT_CONFIG: WhitenessConfig = {
  inset: 0.1,
  rowWeights: [0.8, 1.2, 1.0],
  centerBias: 0.3,
  whiteThreshold: 200,
  lightnessMix: 0.4,
  whiteRatioMix: 0.6,
  frontSideBoost: 0.5,
  gradientThreshold: 0.05,
};

export type WhitenessResult = {
  /** Final score in roughly 0–1. */
  score: number;
  /** Weighted average lightness over the whole sampled region. */
  avgLightness: number;
  /** Weighted fraction of near-white pixels over the whole sampled region. */
  whiteRatio: number;
  /** Which half looked brighter / more front-facing. */
  frontSide: FrontSide;
  /** rightScore − leftScore; positive = right half whiter. */
  gradient: number;
};

/** Clamp/merge a partial user config onto the defaults. */
export function resolveConfig(partial: Partial<WhitenessConfig> = {}): WhitenessConfig {
  const cfg = { ...DEFAULT_CONFIG, ...partial };
  cfg.inset = clamp(cfg.inset, 0, 0.45);
  cfg.centerBias = clamp(cfg.centerBias, 0, 1);
  cfg.frontSideBoost = Math.max(0, cfg.frontSideBoost);
  cfg.gradientThreshold = Math.max(0, cfg.gradientThreshold);
  const rows = cfg.rowWeights.filter((w) => Number.isFinite(w) && w >= 0);
  cfg.rowWeights = rows.length > 0 && rows.some((w) => w > 0) ? rows : DEFAULT_CONFIG.rowWeights;
  return cfg;
}

/**
 * The pixel rectangle that will be sampled for a bbox: inset, then clamped to
 * the image bounds. Used both for `getImageData` and for the debug overlay.
 */
export function computeSampleRegion(
  box: Box,
  imageWidth: number,
  imageHeight: number,
  config: Partial<WhitenessConfig> = {},
): Rect {
  const { inset } = resolveConfig(config);
  const [x, y, w, h] = box;
  const x0 = clamp(Math.floor(x + w * inset), 0, Math.max(0, imageWidth - 1));
  const y0 = clamp(Math.floor(y + h * inset), 0, Math.max(0, imageHeight - 1));
  const x1 = clamp(Math.ceil(x + w * (1 - inset)), x0 + 1, imageWidth);
  const y1 = clamp(Math.ceil(y + h * (1 - inset)), y0 + 1, imageHeight);
  return { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
}

/**
 * Score one crop (already the sampled region) for front whiteness.
 */
export function computeWhiteness(
  crop: ImageDataLike,
  config: Partial<WhitenessConfig> = {},
): WhitenessResult {
  const cfg = resolveConfig(config);
  const { data, width, height } = crop;
  if (width <= 0 || height <= 0) {
    return { score: 0, avgLightness: 0, whiteRatio: 0, frontSide: 'none', gradient: 0 };
  }

  const bands = cfg.rowWeights.length;
  const half = width / 2;

  // Per-half accumulators: [left, right]
  const wSum = [0, 0];
  const lightSum = [0, 0];
  const whiteSum = [0, 0];

  for (let y = 0; y < height; y++) {
    const band = Math.min(bands - 1, Math.floor((y / height) * bands));
    const rowW = cfg.rowWeights[band];
    if (rowW === 0) continue;

    for (let x = 0; x < width; x++) {
      const u = (x + 0.5) / width; // 0..1
      const edge = Math.abs(2 * u - 1); // 0 centre → 1 edge
      const colW = Math.max(0.02, 1 - cfg.centerBias * edge * edge);
      const wgt = rowW * colW;
      const side = x < half ? 0 : 1;

      const i = (y * width + x) * 4;
      const r = data[i];
      const g = data[i + 1];
      const b = data[i + 2];
      const lightness = (0.299 * r + 0.587 * g + 0.114 * b) / 255;
      const white = r > cfg.whiteThreshold && g > cfg.whiteThreshold && b > cfg.whiteThreshold;

      wSum[side] += wgt;
      lightSum[side] += wgt * lightness;
      if (white) whiteSum[side] += wgt;
    }
  }

  const mix = (light: number, white: number) =>
    light * cfg.lightnessMix + white * cfg.whiteRatioMix;
  const halfScore = (s: number) =>
    wSum[s] > 0 ? mix(lightSum[s] / wSum[s], whiteSum[s] / wSum[s]) : 0;

  const leftScore = halfScore(0);
  const rightScore = halfScore(1);
  const gradient = rightScore - leftScore;

  let frontSide: FrontSide = 'none';
  if (cfg.frontSideBoost > 0 && wSum[0] > 0 && wSum[1] > 0 && Math.abs(gradient) >= cfg.gradientThreshold) {
    frontSide = gradient > 0 ? 'right' : 'left';
  }

  // Combine halves, boosting the guessed front half.
  const boost = [1, 1];
  if (frontSide === 'left') boost[0] += cfg.frontSideBoost;
  if (frontSide === 'right') boost[1] += cfg.frontSideBoost;

  let totalW = 0;
  let totalLight = 0;
  let totalWhite = 0;
  let plainW = 0;
  let plainLight = 0;
  let plainWhite = 0;
  for (let s = 0; s < 2; s++) {
    totalW += wSum[s] * boost[s];
    totalLight += lightSum[s] * boost[s];
    totalWhite += whiteSum[s] * boost[s];
    plainW += wSum[s];
    plainLight += lightSum[s];
    plainWhite += whiteSum[s];
  }

  const avgLightness = plainW > 0 ? plainLight / plainW : 0;
  const whiteRatio = plainW > 0 ? plainWhite / plainW : 0;
  const score = totalW > 0 ? mix(totalLight / totalW, totalWhite / totalW) : 0;

  return { score, avgLightness, whiteRatio, frontSide, gradient };
}

export type MaskedWhitenessResult = {
  score: number;
  avgLightness: number;
  whiteRatio: number;
  /** Pixels that were inside the mask. */
  pixels: number;
};

/**
 * Score only the pixels where `mask` is non-zero (e.g. the landmark-derived
 * head/neck polygon). The mask is the region, so the box heuristics (row
 * bands, centre bias, front-side guess) are deliberately not applied; the
 * lightness / near-white mix and threshold are the same as `computeWhiteness`.
 * `mask` is `crop.width × crop.height`, row-major.
 */
export function computeMaskedWhiteness(
  crop: ImageDataLike,
  mask: ArrayLike<number>,
  config: Partial<WhitenessConfig> = {},
): MaskedWhitenessResult {
  const cfg = resolveConfig(config);
  const { data, width, height } = crop;
  let n = 0;
  let light = 0;
  let white = 0;
  for (let p = 0; p < width * height; p++) {
    if (!mask[p]) continue;
    const i = p * 4;
    const r = data[i];
    const g = data[i + 1];
    const b = data[i + 2];
    light += (0.299 * r + 0.587 * g + 0.114 * b) / 255;
    if (r > cfg.whiteThreshold && g > cfg.whiteThreshold && b > cfg.whiteThreshold) white++;
    n++;
  }
  if (n === 0) return { score: 0, avgLightness: 0, whiteRatio: 0, pixels: 0 };
  const avgLightness = light / n;
  const whiteRatio = white / n;
  return {
    score: avgLightness * cfg.lightnessMix + whiteRatio * cfg.whiteRatioMix,
    avgLightness,
    whiteRatio,
    pixels: n,
  };
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v));
}
