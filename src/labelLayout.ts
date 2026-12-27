import type { Box, Rect } from './whiteness';

/** Area shared by two rectangles. */
export function overlapArea(a: Rect, b: Rect): number {
  const w = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x);
  const h = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y);
  return w > 0 && h > 0 ? w * h : 0;
}

/**
 * Pick a spot for each cat's label that covers as little cat as possible.
 *
 * Each label tries the outside edges of its own box first, then the inside
 * corners (for boxes that fill the frame). Covering another label is worst,
 * covering a sampled region is next, covering any cat's box is a mild cost.
 */
export function placeLabels(
  boxes: readonly Box[],
  regions: readonly Rect[],
  sizes: readonly { w: number; h: number }[],
  imageW: number,
  imageH: number,
  gap = 4,
): Rect[] {
  const boxRects = boxes.map(([x, y, w, h]) => ({ x, y, w, h }));
  const placed: Rect[] = [];
  boxRects.forEach((b, i) => {
    const { w, h } = sizes[i];
    const right = b.x + b.w - w;
    const bottom = b.y + b.h;
    const candidates = [
      [b.x, b.y - h - gap],
      [right, b.y - h - gap],
      [b.x, bottom + gap],
      [right, bottom + gap],
      [b.x - w - gap, b.y],
      [b.x + b.w + gap, b.y],
      [b.x + gap, b.y + gap],
      [right - gap, b.y + gap],
      [b.x + gap, bottom - h - gap],
      [right - gap, bottom - h - gap],
    ].map(([x, y]) => ({
      x: Math.max(0, Math.min(x, imageW - w)),
      y: Math.max(0, Math.min(y, imageH - h)),
      w,
      h,
    }));
    const sum = (rects: readonly Rect[], c: Rect) => rects.reduce((s, r) => s + overlapArea(r, c), 0);
    const cost = (c: Rect) => sum(placed, c) * 20 + sum(regions, c) * 3 + sum(boxRects, c);
    placed.push(candidates.reduce((best, c) => (cost(c) < cost(best) ? c : best)));
  });
  return placed;
}
