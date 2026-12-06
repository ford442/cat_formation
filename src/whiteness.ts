export type WhitenessOptions = {
  inset?: number;
  regionWeights?: readonly [number, number, number]; // upper, middle, lower thirds
  centerWeight?: number;
  gradientStrength?: number;
  uprightLowerWeight?: number;
};

type PixelCrop = {
  data: ArrayLike<number>;
  width: number;
  height: number;
};

export function computeWhiteness(
  { data, width, height }: PixelCrop,
  options: WhitenessOptions = {},
): number {
  const {
    inset = 0.1,
    regionWeights = [1, 1.5, 1],
    centerWeight = 2,
    gradientStrength = 0.5,
    uprightLowerWeight = 1.5,
  } = options;

  if (!Number.isInteger(width) || !Number.isInteger(height) || width < 0 || height < 0
    || data.length !== width * height * 4) {
    throw new RangeError('Crop must contain width × height RGBA pixels.');
  }
  if (!Number.isFinite(inset) || inset < 0 || inset >= 0.5
    || regionWeights.length !== 3
    || [...regionWeights, centerWeight, uprightLowerWeight].some(w => !Number.isFinite(w) || w < 0)
    || !Number.isFinite(gradientStrength) || gradientStrength < 0 || gradientStrength > 1) {
    throw new RangeError('Invalid whiteness sampling options.');
  }
  if (width === 0 || height === 0) return 0;

  const left = Math.floor(width * inset);
  const top = Math.floor(height * inset);
  const right = width - left;
  const bottom = height - top;
  const sampleWidth = right - left;
  const sampleHeight = bottom - top;
  const sideTotals = [0, 0];
  const sideCounts = [0, 0];

  function pixelWhiteness(i: number): number {
    const r = data[i];
    const g = data[i + 1];
    const b = data[i + 2];
    const lightness = (0.299 * r + 0.587 * g + 0.114 * b) / 255;
    const nearWhite = r > 200 && g > 200 && b > 200 ? 1 : 0;
    return lightness * 0.4 + nearWhite * 0.6;
  }

  for (let y = top; y < bottom; y++) {
    for (let x = left; x < right; x++) {
      const i = (y * width + x) * 4;
      const offset = x - left + 0.5 - sampleWidth / 2;
      if (offset === 0) continue;
      const side = offset < 0 ? 0 : 1;
      const alpha = data[i + 3] / 255;
      sideTotals[side] += pixelWhiteness(i) * alpha;
      sideCounts[side] += alpha;
    }
  }

  // A weak color/lightness gradient is only a hint, never a hard front/back decision.
  const gradient = sideCounts[0] && sideCounts[1]
    ? sideTotals[1] / sideCounts[1] - sideTotals[0] / sideCounts[0]
    : 0;
  let total = 0;
  let totalWeight = 0;
  for (let y = top; y < bottom; y++) {
    const relativeY = (y - top + 0.5) / sampleHeight;
    const region = Math.min(2, Math.floor(relativeY * 3));
    const uprightWeight = height > width * 1.2 && relativeY >= 0.5 ? uprightLowerWeight : 1;
    for (let x = left; x < right; x++) {
      const relativeX = (x - left + 0.5) / sampleWidth;
      const middleWeight = relativeX >= 1 / 3 && relativeX < 2 / 3 ? centerWeight : 1;
      const side = relativeX < 0.5 ? -1 : relativeX > 0.5 ? 1 : 0;
      const sideWeight = 1 + gradientStrength * gradient * side;
      const i = (y * width + x) * 4;
      const weight = regionWeights[region] * uprightWeight * middleWeight * sideWeight * data[i + 3] / 255;
      total += pixelWhiteness(i) * weight;
      totalWeight += weight;
    }
  }
  return totalWeight > 0 ? total / totalWeight : 0;
}
