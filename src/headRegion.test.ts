import { describe, expect, it } from 'vitest';
import {
  MODEL_SIZE,
  alignedWindow,
  assessLandmarks,
  averageLandmarks,
  dist,
  eyeDistance,
  faceFrame,
  faceSquareFromBoxOutput,
  headNeckPolygon,
  landmarkDisagreement,
  parseLandmarks,
  pointInPolygon,
  rasterizePolygon,
  relabelMirrored,
  squareCropAround,
  windowToSource,
  type CatLandmarks,
  type Point,
} from './headRegion';
import { computeMaskedWhiteness, type ImageDataLike } from './whiteness';

/**
 * A plausible upright cat face centred at (cx, cy) with eye distance d, rotated
 * by `roll` radians. Face frame: u → image right, v → down the face.
 */
function makeFace(cx: number, cy: number, d: number, roll = 0): CatLandmarks {
  const f: [number, number][] = [
    [-0.5, 0], // left eye
    [0.5, 0], // right eye
    [0, 1.2], // mouth
    [-1.3, -0.3], // left ear outer base
    [-1.2, -1.5], // left ear tip
    [-0.5, -0.7], // left ear inner base
    [0.5, -0.7], // right ear inner base
    [1.2, -1.5], // right ear tip
    [1.3, -0.3], // right ear outer base
  ];
  const c = Math.cos(roll);
  const s = Math.sin(roll);
  return f.map(([u, v]) => ({
    x: cx + (u * c - v * s) * d,
    y: cy + (u * s + v * c) * d,
  }));
}

const close = (a: Point, b: Point, eps = 1e-6) => expect(dist(a, b)).toBeLessThan(eps);

describe('parseLandmarks', () => {
  it('maps the flat 18-value output through the supplied transform', () => {
    const raw = Array.from({ length: 18 }, (_, i) => i);
    const pts = parseLandmarks(raw, (x, y) => ({ x: x * 2, y: y + 1 }))!;
    expect(pts).toHaveLength(9);
    expect(pts[0]).toEqual({ x: 0, y: 2 });
    expect(pts[8]).toEqual({ x: 32, y: 18 });
  });

  it('rejects short or non-finite output', () => {
    expect(parseLandmarks([1, 2, 3])).toBeNull();
    const raw = Array.from({ length: 18 }, () => 1);
    raw[7] = NaN;
    expect(parseLandmarks(raw)).toBeNull();
  });
});

describe('mirroring', () => {
  it('relabelMirrored is its own inverse', () => {
    const lm = makeFace(100, 100, 40, 0.3);
    const twice = relabelMirrored(relabelMirrored(lm));
    twice.forEach((p, i) => close(p, lm[i]));
  });

  it('maps a mirrored-run result back onto the original labelling', () => {
    const lm = makeFace(100, 100, 40, 0.2);
    // What the model emits for the mirrored image: it labels points by image
    // position, so "left eye" is the (mirrored) original right eye, and x is flipped.
    const modelOutput = relabelMirrored(lm).map((p) => ({ x: 200 - p.x, y: p.y }));
    // What runPass does: un-flip coordinates, then swap labels back.
    const recovered = relabelMirrored(modelOutput.map((p) => ({ x: 200 - p.x, y: p.y })));
    recovered.forEach((p, i) => close(p, lm[i]));
  });

  it('disagreement is 0 for identical runs and grows with offset, in eye distances', () => {
    const lm = makeFace(100, 100, 40);
    expect(landmarkDisagreement(lm, lm)).toBe(0);
    const shifted = lm.map((p) => ({ x: p.x + 20, y: p.y })); // half an eye distance
    expect(landmarkDisagreement(lm, shifted)).toBeCloseTo(0.5, 6);
    const avg = averageLandmarks(lm, shifted);
    close(avg[0], { x: lm[0].x + 10, y: lm[0].y });
  });
});

describe('faceFrame', () => {
  it('points v toward the mouth for an upright face', () => {
    const f = faceFrame(makeFace(100, 100, 40))!;
    expect(f.d).toBeCloseTo(40);
    expect(f.m).toBeCloseTo(48);
    expect(f.u.x).toBeCloseTo(1);
    expect(f.v.y).toBeCloseTo(1);
  });

  it('follows the mouth for an upside-down face', () => {
    const f = faceFrame(makeFace(100, 100, 40, Math.PI))!;
    expect(f.v.y).toBeCloseTo(-1);
    expect(f.m).toBeCloseTo(48);
  });

  it('returns null when the eyes coincide', () => {
    const lm = makeFace(0, 0, 40);
    lm[1] = lm[0];
    expect(faceFrame(lm)).toBeNull();
  });
});

describe('windowToSource / alignedWindow', () => {
  it('maps the window centre to its source centre, and scales by side/224', () => {
    const w = { cx: 100, cy: 50, side: 448, angle: 0, flip: false };
    close(windowToSource(w, 112, 112), { x: 100, y: 50 });
    close(windowToSource(w, 212, 112), { x: 300, y: 50 }); // 100 model px = 200 source px
  });

  it('rotates and mirrors', () => {
    const base = { cx: 0, cy: 0, side: 224, angle: 0, flip: false };
    close(windowToSource({ ...base, angle: Math.PI / 2 }, 122, 112), { x: 0, y: 10 });
    close(windowToSource({ ...base, flip: true }, 122, 112), { x: -10, y: 0 });
  });

  it('frames a face canonically at any roll: eyes level and where the model expects them', () => {
    for (const roll of [0, 0.4, -0.7, 1.2]) {
      const lm = makeFace(300, 200, 50, roll);
      const w = alignedWindow(lm)!;
      const dModel = MODEL_SIZE / (w.side / 50); // eye distance in model pixels
      const eyeY = MODEL_SIZE / 2 - w.side * 0.03 * (MODEL_SIZE / w.side); // 0.03 of the window above centre
      close(windowToSource(w, MODEL_SIZE / 2 - dModel / 2, eyeY), lm[0], 1e-6);
      close(windowToSource(w, MODEL_SIZE / 2 + dModel / 2, eyeY), lm[1], 1e-6);
      close(windowToSource(w, MODEL_SIZE / 2, eyeY + 1.2 * dModel), lm[2], 1e-6); // mouth straight below
    }
  });

  it('the mirrored window sees the same face flipped (left eye lands on the right eye)', () => {
    const lm = makeFace(300, 200, 50, 0.3);
    const w = alignedWindow(lm)!;
    const wm = alignedWindow(lm, true)!;
    const q = { x: MODEL_SIZE / 2 - 20, y: MODEL_SIZE / 2 - 7 };
    const a = windowToSource(w, q.x, q.y);
    const b = windowToSource(wm, q.x, q.y);
    // the two are mirror images across the face's own vertical axis
    const f = faceFrame(lm)!;
    const along = (p: Point) => (p.x - f.origin.x) * f.u.x + (p.y - f.origin.y) * f.u.y;
    expect(along(a)).toBeCloseTo(-along(b), 6);
  });

  it('refuses to align when the mouth is on the wrong side of the eye line', () => {
    const lm = makeFace(300, 200, 50);
    expect(alignedWindow(lm)).not.toBeNull();
    // eye labels swapped while the mouth stays below: the model's layout is inverted
    const inverted = [...lm];
    [inverted[0], inverted[1]] = [lm[1], lm[0]];
    expect(alignedWindow(inverted)).toBeNull();
  });

  it('handles a genuinely upside-down face by rotating the window 180°', () => {
    const w = alignedWindow(makeFace(300, 200, 50, Math.PI))!;
    expect(Math.abs(w.angle)).toBeCloseTo(Math.PI, 6);
  });
});

describe('headNeckPolygon', () => {
  const lm = makeFace(200, 100, 40);
  const poly = headNeckPolygon(lm)!;

  it('covers the muzzle and the throat below the mouth but not the eyes or ears', () => {
    expect(pointInPolygon(200, 100 + 48, poly)).toBe(true); // mouth
    expect(pointInPolygon(200, 100 + 48 + 40, poly)).toBe(true); // throat
    expect(pointInPolygon(200, 100 + 48 + 48 * 1.4, poly)).toBe(true); // chest, near the bottom
    expect(pointInPolygon(lm[0].x, lm[0].y, poly)).toBe(false); // eye line is above the top edge
    expect(pointInPolygon(lm[4].x, lm[4].y, poly)).toBe(false); // ear tip
    expect(pointInPolygon(200, 100 + 48 + 48 * 1.6, poly)).toBe(false); // past the chest
  });

  it('rotates with the head', () => {
    const roll = Math.PI / 2; // face turned 90°: "down the face" is now image-left
    const rolled = makeFace(200, 100, 40, roll);
    const p = headNeckPolygon(rolled)!;
    // mouth + throat now lie to the left of the eyes
    expect(pointInPolygon(rolled[2].x, rolled[2].y, p)).toBe(true);
    expect(pointInPolygon(rolled[2].x - 40, rolled[2].y, p)).toBe(true);
    expect(pointInPolygon(rolled[2].x + 80, rolled[2].y, p)).toBe(false);
  });

  it('is configurable', () => {
    const short = headNeckPolygon(lm, { neckLength: 0 })!;
    expect(pointInPolygon(200, 100 + 48 + 20, short)).toBe(false);
  });
});

describe('rasterizePolygon', () => {
  const square: Point[] = [
    { x: 10, y: 10 },
    { x: 20, y: 10 },
    { x: 20, y: 20 },
    { x: 10, y: 20 },
  ];

  it('rasterises an axis-aligned square exactly', () => {
    const r = rasterizePolygon(square, { x: 0, y: 0, w: 100, h: 100 });
    expect(r.rect).toEqual({ x: 10, y: 10, w: 10, h: 10 });
    expect(r.count).toBe(100);
  });

  it('respects the clip rectangle', () => {
    const r = rasterizePolygon(square, { x: 15, y: 0, w: 100, h: 100 });
    expect(r.rect).toEqual({ x: 15, y: 10, w: 5, h: 10 });
    expect(r.count).toBe(50);
  });

  it('is empty when the polygon is outside the clip', () => {
    const r = rasterizePolygon(square, { x: 50, y: 50, w: 10, h: 10 });
    expect(r.count).toBe(0);
    expect(r.rect.w).toBe(0);
  });

  it('handles a triangle (about half its bounding box)', () => {
    const tri: Point[] = [
      { x: 0, y: 0 },
      { x: 20, y: 0 },
      { x: 0, y: 20 },
    ];
    const r = rasterizePolygon(tri, { x: 0, y: 0, w: 100, h: 100 });
    expect(r.count).toBeGreaterThan(180);
    expect(r.count).toBeLessThan(220);
  });
});

describe('squareCropAround / faceSquareFromBoxOutput', () => {
  it('keeps the square inside the image', () => {
    const r = squareCropAround([0, 0, 50, 100], 200, 120);
    expect(r.x).toBeGreaterThanOrEqual(0);
    expect(r.y).toBeGreaterThanOrEqual(0);
    expect(r.x + r.w).toBeLessThanOrEqual(200);
    expect(r.y + r.h).toBeLessThanOrEqual(120);
  });

  it('is square when the image is big enough, and centred on the box', () => {
    const r = squareCropAround([100, 100, 100, 200], 1000, 1000);
    expect(r.w).toBeCloseTo(r.h);
    expect(r.x + r.w / 2).toBeCloseTo(150);
    expect(r.y + r.h / 2).toBeCloseTo(200);
  });

  it('uses the larger of dx/dy for the face size', () => {
    const sq = faceSquareFromBoxOutput([100, 50, 110, 150], 1.6)!;
    expect(sq.cx).toBe(105);
    expect(sq.cy).toBe(100);
    expect(sq.side).toBeCloseTo(160);
    expect(faceSquareFromBoxOutput([1, 2, 3])).toBeNull();
    expect(faceSquareFromBoxOutput([5, 5, 5, 5])).toBeNull();
  });
});

describe('assessLandmarks', () => {
  const box: [number, number, number, number] = [100, 20, 300, 300];
  const good = makeFace(250, 120, 40);

  it('accepts a plausible face inside the cat box', () => {
    const a = assessLandmarks(good, box, 0.05);
    expect(a.ok).toBe(true);
    expect(a.confidence).toBeGreaterThan(0.8);
  });

  it('accepts a face with no mirrored run to compare', () => {
    expect(assessLandmarks(good, box, null).ok).toBe(true);
  });

  it('rejects when the mirrored run disagrees', () => {
    const a = assessLandmarks(good, box, 0.6);
    expect(a.ok).toBe(false);
    expect(a.reason).toMatch(/disagree/);
    expect(a.confidence).toBeLessThan(0.2);
  });

  it('rejects a face that is far too small or too big for the cat box', () => {
    expect(assessLandmarks(makeFace(250, 120, 5), box, 0).reason).toMatch(/too small/);
    expect(assessLandmarks(makeFace(250, 120, 250), box, 0).reason).toMatch(/too large/);
  });

  it('rejects a face outside the cat box', () => {
    expect(assessLandmarks(makeFace(600, 120, 40), box, 0).reason).toMatch(/outside/);
  });

  it('rejects ears on the same side as the mouth', () => {
    const bad = good.map((p, i) => (i === 4 || i === 7 ? { x: p.x, y: 120 + 100 } : p));
    expect(assessLandmarks(bad, box, 0).reason).toMatch(/ears/);
  });

  it('rejects implausible eye→mouth proportions', () => {
    const bad = [...good];
    bad[2] = { x: good[2].x, y: 120 + 1 };
    expect(assessLandmarks(bad, box, 0).reason).toMatch(/proportions/);
  });

  it('accepts a rolled / upside-down head', () => {
    const upside = makeFace(250, 160, 40, Math.PI);
    expect(assessLandmarks(upside, box, 0.05).ok).toBe(true);
    expect(eyeDistance(upside)).toBeCloseTo(40);
  });
});

describe('computeMaskedWhiteness', () => {
  /** 10×10 image: left half white, right half black. */
  const crop: ImageDataLike = (() => {
    const w = 10;
    const h = 10;
    const data = new Uint8ClampedArray(w * h * 4);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const v = x < 5 ? 255 : 0;
        data.set([v, v, v, 255], (y * w + x) * 4);
      }
    }
    return { data, width: w, height: h };
  })();
  const maskOf = (fn: (x: number, y: number) => boolean) =>
    Uint8Array.from({ length: 100 }, (_, p) => (fn(p % 10, Math.floor(p / 10)) ? 1 : 0));

  it('only scores masked pixels', () => {
    const white = computeMaskedWhiteness(crop, maskOf((x) => x < 5));
    const dark = computeMaskedWhiteness(crop, maskOf((x) => x >= 5));
    expect(white.pixels).toBe(50);
    expect(white.score).toBeCloseTo(1, 5);
    expect(white.whiteRatio).toBe(1);
    expect(dark.score).toBe(0);
  });

  it('averages a mixed mask', () => {
    const r = computeMaskedWhiteness(crop, maskOf(() => true));
    expect(r.pixels).toBe(100);
    expect(r.whiteRatio).toBeCloseTo(0.5);
    expect(r.avgLightness).toBeCloseTo(0.5);
  });

  it('returns zeros for an empty mask', () => {
    expect(computeMaskedWhiteness(crop, new Uint8Array(100))).toEqual({
      score: 0,
      avgLightness: 0,
      whiteRatio: 0,
      pixels: 0,
    });
  });
});
