/**
 * Geometry for the cat face-landmark model (see `catLandmarks.ts` for the
 * TF.js side). Everything here is pure so it can be unit tested without a
 * browser or a model.
 *
 * Landmark layout (the model emits 18 numbers = 9 x/y points, in the 224×224
 * input space; verified against the DanielRapp/cat-filter weights):
 *
 *   0 left eye   1 right eye   2 mouth
 *   3 left ear outer base   4 left ear tip   5 left ear inner base
 *   6 right ear inner base  7 right ear tip  8 right ear outer base
 *
 * "left"/"right" are image-left/right, not the cat's own sides.
 *
 * The model gives no confidence score. We derive one from (a) agreement
 * between a normal run and a mirrored run and (b) geometric sanity checks
 * against the coco-ssd cat box. See `assessLandmarks`.
 */

import type { Box, Rect } from './whiteness';

export type Point = { x: number; y: number };

export const LANDMARK_COUNT = 9;
export const LANDMARK_NAMES = [
  'leftEye',
  'rightEye',
  'mouth',
  'leftEarOuter',
  'leftEarTip',
  'leftEarInner',
  'rightEarInner',
  'rightEarTip',
  'rightEarOuter',
] as const;

/** Index of each landmark's mirror image (left↔right). */
const MIRROR_INDEX = [1, 0, 2, 8, 7, 6, 5, 4, 3];

/** Nine points in image (canvas) coordinates, in the order documented above. */
export type CatLandmarks = Point[];

export const IDX = {
  leftEye: 0,
  rightEye: 1,
  mouth: 2,
  leftEarTip: 4,
  rightEarTip: 7,
} as const;

/** Convert the model's flat [x0,y0,x1,y1,…] output into points via `map`. */
export function parseLandmarks(
  raw: ArrayLike<number>,
  map: (x: number, y: number) => Point = (x, y) => ({ x, y }),
): CatLandmarks | null {
  if (raw.length < LANDMARK_COUNT * 2) return null;
  const pts: Point[] = [];
  for (let i = 0; i < LANDMARK_COUNT; i++) {
    const p = map(raw[2 * i], raw[2 * i + 1]);
    if (!Number.isFinite(p.x) || !Number.isFinite(p.y)) return null;
    pts.push(p);
  }
  return pts;
}

/**
 * Swap labels left↔right. Used on the result of a mirrored run: once its
 * coordinates are mapped back to the unmirrored image, the point the model
 * called "left eye" is really the right eye.
 */
export function relabelMirrored(lm: CatLandmarks): CatLandmarks {
  return MIRROR_INDEX.map((j) => lm[j]);
}

export function averageLandmarks(a: CatLandmarks, b: CatLandmarks): CatLandmarks {
  return a.map((p, i) => ({ x: (p.x + b[i].x) / 2, y: (p.y + b[i].y) / 2 }));
}

export function dist(a: Point, b: Point): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

/** Distance between the eyes — the natural length scale of a face. */
export function eyeDistance(lm: CatLandmarks): number {
  return dist(lm[IDX.leftEye], lm[IDX.rightEye]);
}

/**
 * Mean landmark disagreement between two runs, in units of eye distance
 * (0 = identical). Eye distance is taken from the first argument.
 */
export function landmarkDisagreement(a: CatLandmarks, b: CatLandmarks): number {
  const d = eyeDistance(a);
  if (!(d > 0)) return Infinity;
  let sum = 0;
  for (let i = 0; i < LANDMARK_COUNT; i++) sum += dist(a[i], b[i]);
  return sum / LANDMARK_COUNT / d;
}

/**
 * The face-model "box" stage predicts two corner points in 224×224 space. As in
 * cat-filter we take a square of side `scale × max(|dx|,|dy|)` around their
 * centre (cat-filter's own code intended max(|dx|,|dy|) but a comma-operator
 * slip made it |dx| only).
 */
export function faceSquareFromBoxOutput(
  out: ArrayLike<number>,
  scale = 1.6,
): { cx: number; cy: number; side: number } | null {
  if (out.length < 4 || ![0, 1, 2, 3].every((i) => Number.isFinite(out[i]))) return null;
  const cx = (out[0] + out[2]) / 2;
  const cy = (out[1] + out[3]) / 2;
  const side = Math.max(Math.abs(out[2] - out[0]), Math.abs(out[3] - out[1])) * scale;
  return side > 0 ? { cx, cy, side } : null;
}

/** Square crop of side `side*1.1` around the cat's box, kept inside the image. */
export function squareCropAround(box: Box, imageW: number, imageH: number, pad = 1.1): Rect {
  const [x, y, w, h] = box;
  let side = Math.max(w, h) * pad;
  side = Math.min(side, Math.max(imageW, imageH));
  const w2 = Math.min(side, imageW);
  const h2 = Math.min(side, imageH);
  const cx = x + w / 2;
  const cy = y + h / 2;
  const x0 = clamp(cx - w2 / 2, 0, imageW - w2);
  const y0 = clamp(cy - h2 / 2, 0, imageH - h2);
  return { x: x0, y: y0, w: w2, h: h2 };
}

// ---------------------------------------------------------------------------
// Model-space <-> image-space for an aligned face crop
// ---------------------------------------------------------------------------

export const MODEL_SIZE = 224;

/**
 * A square window onto the source image that is fed to the landmark model:
 * centred on `cx,cy`, `side` source pixels wide, rotated by `angle` radians
 * (the window's x axis points along that direction in the source), and
 * optionally mirrored left↔right.
 */
export type FaceWindow = { cx: number; cy: number; side: number; angle: number; flip: boolean };

/** Map a point in the model's 224×224 input space back to source-image coordinates. */
export function windowToSource(w: FaceWindow, qx: number, qy: number): Point {
  const k = w.side / MODEL_SIZE;
  let a = (qx - MODEL_SIZE / 2) * k;
  const b = (qy - MODEL_SIZE / 2) * k;
  if (w.flip) a = -a;
  const c = Math.cos(w.angle);
  const s = Math.sin(w.angle);
  return { x: w.cx + a * c - b * s, y: w.cy + a * s + b * c };
}

/**
 * Where the model was trained to see the face: eyes ≈ 0.26 of the window wide,
 * eye midpoint a little above the window centre (measured from the models'
 * own outputs on well-framed faces).
 */
export const ALIGN_SIDE_PER_EYE_DISTANCE = 3.85;
const ALIGN_EYE_OFFSET = 0.03; // of the window side, eye midpoint sits this far above centre

/**
 * Window that frames a face canonically, from a first-guess set of landmarks:
 * centred on the eyes, rotated so the eye line is horizontal, scaled by the
 * eye distance. Returns null if the eyes coincide.
 */
export function alignedWindow(lm: CatLandmarks, flip = false): FaceWindow | null {
  const f = faceFrame(lm);
  if (!f) return null;
  // The window's y axis is the eye line rotated +90°. If the mouth is on the
  // other side the model's labelling is inverted; don't build an upside-down window.
  if (-f.u.y * f.v.x + f.u.x * f.v.y < 0) return null;
  const side = f.d * ALIGN_SIDE_PER_EYE_DISTANCE;
  const shift = side * ALIGN_EYE_OFFSET;
  return {
    cx: f.origin.x + f.v.x * shift,
    cy: f.origin.y + f.v.y * shift,
    side,
    angle: Math.atan2(f.u.y, f.u.x),
    flip,
  };
}

// ---------------------------------------------------------------------------
// Face frame + head/neck region
// ---------------------------------------------------------------------------

export type FaceFrame = {
  /** Midpoint between the eyes. */
  origin: Point;
  /** Unit vector along the eye line (left eye → right eye). */
  u: Point;
  /** Unit vector perpendicular to `u`, pointing toward the mouth ("down the face"). */
  v: Point;
  /** Eye distance. */
  d: number;
  /** Distance from the eye line to the mouth, along `v`. */
  m: number;
};

/**
 * Build a face-aligned coordinate frame. Works for any head roll, including a
 * cat that is upside down, because `v` is defined by where the mouth is.
 */
export function faceFrame(lm: CatLandmarks): FaceFrame | null {
  const le = lm[IDX.leftEye];
  const re = lm[IDX.rightEye];
  const mo = lm[IDX.mouth];
  const d = dist(le, re);
  if (!(d > 0)) return null;
  const origin = { x: (le.x + re.x) / 2, y: (le.y + re.y) / 2 };
  const u = { x: (re.x - le.x) / d, y: (re.y - le.y) / d };
  let v = { x: -u.y, y: u.x };
  const m = (mo.x - origin.x) * v.x + (mo.y - origin.y) * v.y;
  if (m < 0) v = { x: -v.x, y: -v.y };
  return { origin, u, v, d, m: Math.abs(m) };
}

export type HeadRegionConfig = {
  /** Top edge below the eye line, as a fraction of the eye→mouth distance (skips eyes/forehead). */
  top: number;
  /** How far the region extends below the mouth, as a multiple of the eye→mouth distance. */
  neckLength: number;
  /** Half-width of the face part, in eye distances. */
  faceHalfWidth: number;
  /** Half-width at the bottom of the neck/chest part, in eye distances. */
  neckHalfWidth: number;
};

export const DEFAULT_HEAD_REGION: HeadRegionConfig = {
  top: 0.25,
  neckLength: 1.5,
  faceHalfWidth: 1.0,
  neckHalfWidth: 1.3,
};

/**
 * The head + neck/chest polygon, in image coordinates: from just below the
 * eyes, across the muzzle, and down the throat and chest. Six vertices (top
 * pair, mouth-level pair, bottom pair), oriented by the face frame so it
 * follows head roll.
 */
export function headNeckPolygon(
  lm: CatLandmarks,
  config: Partial<HeadRegionConfig> = {},
): Point[] | null {
  const cfg = { ...DEFAULT_HEAD_REGION, ...config };
  const f = faceFrame(lm);
  if (!f) return null;
  const at = (uu: number, vv: number): Point => ({
    x: f.origin.x + f.u.x * uu * f.d + f.v.x * vv * f.m,
    y: f.origin.y + f.u.y * uu * f.d + f.v.y * vv * f.m,
  });
  const top = cfg.top;
  const bottom = 1 + cfg.neckLength;
  const fw = cfg.faceHalfWidth;
  const nw = cfg.neckHalfWidth;
  return [at(-fw, top), at(fw, top), at(fw, 1), at(nw, bottom), at(-nw, bottom), at(-fw, 1)];
}

// ---------------------------------------------------------------------------
// Rasterising the polygon
// ---------------------------------------------------------------------------

export type PolygonMask = {
  /** Integer pixel rect (within the clip) that `mask` covers. */
  rect: Rect;
  /** rect.w × rect.h, 1 where the pixel centre is inside the polygon. */
  mask: Uint8Array;
  /** Number of set pixels. */
  count: number;
};

/** Even-odd point-in-polygon. */
export function pointInPolygon(px: number, py: number, poly: Point[]): boolean {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const a = poly[i];
    const b = poly[j];
    if (a.y > py !== b.y > py && px < ((b.x - a.x) * (py - a.y)) / (b.y - a.y) + a.x) {
      inside = !inside;
    }
  }
  return inside;
}

/**
 * Rasterise `poly` over the integer pixels of its bounding box, restricted to
 * the `clip` rectangle (e.g. the image bounds ∩ the cat's detection box).
 */
export function rasterizePolygon(poly: Point[], clip: Rect): PolygonMask {
  const empty: PolygonMask = { rect: { x: 0, y: 0, w: 0, h: 0 }, mask: new Uint8Array(0), count: 0 };
  if (poly.length < 3) return empty;
  const xs = poly.map((p) => p.x);
  const ys = poly.map((p) => p.y);
  const x0 = Math.max(Math.floor(Math.min(...xs)), Math.ceil(clip.x));
  const y0 = Math.max(Math.floor(Math.min(...ys)), Math.ceil(clip.y));
  const x1 = Math.min(Math.ceil(Math.max(...xs)), Math.floor(clip.x + clip.w));
  const y1 = Math.min(Math.ceil(Math.max(...ys)), Math.floor(clip.y + clip.h));
  const w = x1 - x0;
  const h = y1 - y0;
  if (!(w > 0 && h > 0)) return empty;
  const mask = new Uint8Array(w * h);
  let count = 0;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (pointInPolygon(x0 + x + 0.5, y0 + y + 0.5, poly)) {
        mask[y * w + x] = 1;
        count++;
      }
    }
  }
  return { rect: { x: x0, y: y0, w, h }, mask, count };
}

// ---------------------------------------------------------------------------
// Confidence / plausibility
// ---------------------------------------------------------------------------

export type AssessConfig = {
  /** Max mean landmark disagreement between normal and mirrored runs, in eye distances. */
  maxDisagreement: number;
  /** Eye distance bounds as a fraction of the cat box's longer side. */
  minEyeFrac: number;
  maxEyeFrac: number;
  /** Eye→mouth distance bounds in eye distances. */
  minMouthRatio: number;
  maxMouthRatio: number;
  /** Minimum rasterised head/neck pixels. */
  minPixels: number;
};

export const DEFAULT_ASSESS: AssessConfig = {
  maxDisagreement: 0.35,
  minEyeFrac: 0.06,
  maxEyeFrac: 0.6,
  minMouthRatio: 0.4,
  maxMouthRatio: 2.5,
  minPixels: 150,
};

export type Assessment = {
  ok: boolean;
  /** 0–1, from run-to-run agreement (1 = identical). */
  confidence: number;
  /** Why we rejected the landmarks, when `ok` is false. */
  reason?: string;
  disagreement: number;
};

/**
 * Decide whether landmarks are trustworthy enough to score the head/neck.
 * `disagreement` is `landmarkDisagreement` between the normal and mirrored
 * runs (omit if there was no mirrored run).
 */
export function assessLandmarks(
  lm: CatLandmarks,
  catBox: Box,
  disagreement: number | null,
  config: Partial<AssessConfig> = {},
): Assessment {
  const cfg = { ...DEFAULT_ASSESS, ...config };
  const dis = disagreement ?? 0;
  const confidence = clamp(1 - dis / (cfg.maxDisagreement * 2), 0, 1);
  const fail = (reason: string): Assessment => ({ ok: false, confidence, reason, disagreement: dis });

  const f = faceFrame(lm);
  if (!f) return fail('eyes coincide');

  const [bx, by, bw, bh] = catBox;
  const longSide = Math.max(bw, bh);
  const eyeFrac = f.d / longSide;
  if (eyeFrac < cfg.minEyeFrac) return fail('face too small for the cat box');
  if (eyeFrac > cfg.maxEyeFrac) return fail('face too large for the cat box');

  const ratio = f.m / f.d;
  if (ratio < cfg.minMouthRatio || ratio > cfg.maxMouthRatio) return fail('implausible face proportions');

  // The face must sit inside the detected cat (small tolerance for loose boxes).
  const tolX = bw * 0.05;
  const tolY = bh * 0.05;
  for (const i of [IDX.leftEye, IDX.rightEye, IDX.mouth]) {
    const p = lm[i];
    if (p.x < bx - tolX || p.x > bx + bw + tolX || p.y < by - tolY || p.y > by + bh + tolY) {
      return fail('face landmarks fall outside the cat box');
    }
  }

  // Ears should be on the opposite side of the eye line from the mouth.
  for (const i of [IDX.leftEarTip, IDX.rightEarTip]) {
    const p = lm[i];
    const along = (p.x - f.origin.x) * f.v.x + (p.y - f.origin.y) * f.v.y;
    if (along > 0) return fail('ears are on the wrong side of the eyes');
  }

  if (disagreement !== null && dis > cfg.maxDisagreement) return fail('mirrored run disagrees (low confidence)');

  return { ok: true, confidence, disagreement: dis };
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v));
}
