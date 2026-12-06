/**
 * From body keypoints (see `keypoints.ts`) to the "front of the cat": the
 * region whose whiteness the theory is about (face, neck/throat, chest and
 * front legs), plus a few geometric facts about which way the cat is facing.
 *
 * Pure geometry — no DOM, no model — so it is unit tested.
 *
 * What AP-10K can and can't give us (17 keypoints): eyes, nose, neck, root of
 * tail, and shoulder/elbow/paw for each limb. There are NO throat, chest,
 * withers or spine points, so the chest is the hull of neck+shoulders+elbows and
 * every radius below is a proportion of body length, i.e. a heuristic, not a
 * measured anatomy. Thresholds that come from measurements are noted inline.
 */

import type { PolygonMask } from './headRegion';
import { KP, type Keypoint } from './keypoints';
import type { Box, Rect } from './whiteness';

export type Point = { x: number; y: number };

export type FrontRegionConfig = {
  /**
   * Keypoints scoring below this are ignored. On held-out AP-10K (1,272 animals)
   * the PCK@0.10 of keypoints was 0.48 for scores in (0.25,0.5], 0.78 in (0.5,0.75]
   * and 0.99 above 1.0, so 0.5 keeps 93% of keypoints at 94% accuracy.
   */
  minScore: number;
  /** Head radius as a multiple of the eye distance (face half-width ≈ 1.3 × interocular distance). */
  headRadiusPerEyeDist: number;
  /** Front-leg radius as a fraction of body length (neck → tail root). */
  legRadius: number;
  /** Neck capsule radius relative to the head radius. */
  neckRadius: number;
  /** Fallback body length, as a fraction of the cat box's longer side, when neck/tail aren't both reliable. */
  fallbackBodyFrac: number;
  /** Allowed overshoot of head/neck points outside the cat box, as a fraction of its size. */
  boxTolerance: number;
};

export const DEFAULT_FRONT_REGION: FrontRegionConfig = {
  minScore: 0.5,
  headRadiusPerEyeDist: 1.3,
  legRadius: 0.07,
  neckRadius: 0.85,
  fallbackBodyFrac: 0.7,
  boxTolerance: 0.1,
};

export type Capsule = { a: Point; b: Point; r: number };

export type FrontRegion = {
  capsules: Capsule[];
  /** Convex polygons (the chest hull). */
  polygons: Point[][];
  /** Body length used to scale radii, in pixels. */
  bodyLength: number;
  /** What made it in, for display/debugging. */
  parts: { head: boolean; neck: boolean; chest: boolean; frontLegs: number };
};

export type FrontRegionResult =
  | { ok: true; region: FrontRegion }
  | { ok: false; reason: string };

const pt = (k: Keypoint): Point => ({ x: k.x, y: k.y });
const mid = (a: Point, b: Point): Point => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 });
const dist = (a: Point, b: Point) => Math.hypot(a.x - b.x, a.y - b.y);

/** Convex hull (Andrew's monotone chain), counter-clockwise, no repeated end point. */
export function convexHull(points: Point[]): Point[] {
  const p = [...points].sort((a, b) => a.x - b.x || a.y - b.y);
  if (p.length < 3) return p;
  const cross = (o: Point, a: Point, b: Point) => (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
  const lower: Point[] = [];
  for (const q of p) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], q) <= 0) lower.pop();
    lower.push(q);
  }
  const upper: Point[] = [];
  for (let i = p.length - 1; i >= 0; i--) {
    const q = p[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], q) <= 0) upper.pop();
    upper.push(q);
  }
  lower.pop();
  upper.pop();
  return lower.concat(upper);
}

/** Distance from `p` to the segment a–b. */
export function distToSegment(p: Point, a: Point, b: Point): number {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const len2 = dx * dx + dy * dy;
  const t = len2 > 0 ? Math.max(0, Math.min(1, ((p.x - a.x) * dx + (p.y - a.y) * dy) / len2)) : 0;
  return Math.hypot(p.x - (a.x + t * dx), p.y - (a.y + t * dy));
}

/**
 * Build the front region from keypoints, or say why not. A `reason` means the
 * caller should fall back to another method (face landmarks, then the box).
 */
export function buildFrontRegion(
  kps: Keypoint[],
  box: Box,
  config: Partial<FrontRegionConfig> = {},
): FrontRegionResult {
  const cfg = { ...DEFAULT_FRONT_REGION, ...config };
  const get = (i: number): Point | null => (kps[i] && kps[i].score >= cfg.minScore ? pt(kps[i]) : null);
  const [bx, by, bw, bh] = box;
  const longSide = Math.max(bw, bh);

  const leftEye = get(KP.leftEye);
  const rightEye = get(KP.rightEye);
  const nose = get(KP.nose);
  const neck = get(KP.neck);
  const tail = get(KP.tailRoot);
  const shoulders = [get(KP.leftShoulder), get(KP.rightShoulder)];
  const elbows = [get(KP.leftElbow), get(KP.rightElbow)];
  const paws = [get(KP.leftFrontPaw), get(KP.rightFrontPaw)];

  // --- head ---------------------------------------------------------------
  const eyeMid = leftEye && rightEye ? mid(leftEye, rightEye) : (leftEye ?? rightEye);
  if (!eyeMid && !nose) return { ok: false, reason: 'no reliable eyes or nose' };

  const bodyLength = neck && tail ? dist(neck, tail) : cfg.fallbackBodyFrac * longSide;
  if (!(bodyLength > 1)) return { ok: false, reason: 'degenerate body length' };

  const headA = eyeMid ?? nose!;
  const headB = nose ?? eyeMid!;
  const headCenter = mid(headA, headB);
  let headR: number;
  if (leftEye && rightEye) {
    headR = cfg.headRadiusPerEyeDist * dist(leftEye, rightEye);
    if (nose) headR = Math.max(headR, 0.6 * dist(eyeMid!, nose)); // profile views: eyes nearly coincide
  } else if (eyeMid && nose) {
    headR = 1.3 * dist(eyeMid, nose); // one eye + nose: eye→nose spans about half the head
  } else {
    headR = 0.2 * bodyLength; // only one point: guess from body length
  }
  headR = Math.min(Math.max(headR, 0.08 * bodyLength), 0.45 * bodyLength);

  // --- neck / chest anchor --------------------------------------------------
  const shoulderPts = shoulders.filter((s): s is Point => !!s);
  const shoulderMid = shoulderPts.length === 2 ? mid(shoulderPts[0], shoulderPts[1]) : (shoulderPts[0] ?? null);
  const neckPoint = neck ?? shoulderMid;
  if (!neckPoint) return { ok: false, reason: 'no reliable neck or shoulders' };

  // Head and neck must lie inside the cat's box (the model can latch onto a neighbour).
  const tx = bw * cfg.boxTolerance;
  const ty = bh * cfg.boxTolerance;
  for (const p of [headCenter, neckPoint]) {
    if (p.x < bx - tx || p.x > bx + bw + tx || p.y < by - ty || p.y > by + bh + ty) {
      return { ok: false, reason: 'keypoints fall outside the cat box' };
    }
  }

  const capsules: Capsule[] = [];
  const polygons: Point[][] = [];

  capsules.push({ a: headA, b: headB, r: headR }); // face
  capsules.push({ a: headCenter, b: neckPoint, r: cfg.neckRadius * headR }); // throat / neck

  // chest: hull of neck, shoulders and elbows (needs three distinct points)
  const chestPts = [neckPoint, ...shoulderPts, ...elbows.filter((e): e is Point => !!e)];
  let chest = false;
  if (chestPts.length >= 3) {
    const hull = convexHull(chestPts);
    if (hull.length >= 3) {
      polygons.push(hull);
      chest = true;
    }
  }

  // front legs: shoulder → elbow → paw (only the links whose both ends are reliable)
  const legR = Math.max(cfg.legRadius * bodyLength, 2);
  let legs = 0;
  for (let side = 0; side < 2; side++) {
    const chain = [shoulders[side], elbows[side], paws[side]];
    let linked = false;
    for (let i = 0; i + 1 < chain.length; i++) {
      const a = chain[i];
      const b = chain[i + 1];
      if (a && b) {
        capsules.push({ a, b, r: legR });
        linked = true;
      }
    }
    // A reliable paw with no reliable elbow still counts: hang it off the shoulder/neck.
    if (!linked && paws[side]) {
      const anchor = shoulders[side] ?? elbows[side];
      if (anchor) {
        capsules.push({ a: anchor, b: paws[side]!, r: legR });
        linked = true;
      }
    }
    if (linked) legs++;
  }

  return {
    ok: true,
    region: { capsules, polygons, bodyLength, parts: { head: true, neck: !!neck, chest, frontLegs: legs } },
  };
}

/** Is (x, y) inside the region? */
export function inFrontRegion(x: number, y: number, region: FrontRegion): boolean {
  const p = { x, y };
  for (const c of region.capsules) if (distToSegment(p, c.a, c.b) <= c.r) return true;
  for (const poly of region.polygons) if (pointInConvex(p, poly)) return true;
  return false;
}

function pointInConvex(p: Point, hull: Point[]): boolean {
  // hull is counter-clockwise (in a y-up frame); in image coordinates the sign just flips, so accept either winding
  let pos = false;
  let neg = false;
  for (let i = 0; i < hull.length; i++) {
    const a = hull[i];
    const b = hull[(i + 1) % hull.length];
    const c = (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
    if (c > 0) pos = true;
    else if (c < 0) neg = true;
    if (pos && neg) return false;
  }
  return true;
}

/** Bounding rectangle of everything in the region (float). */
export function regionBounds(region: FrontRegion): { x0: number; y0: number; x1: number; y1: number } {
  let x0 = Infinity;
  let y0 = Infinity;
  let x1 = -Infinity;
  let y1 = -Infinity;
  const add = (x: number, y: number) => {
    x0 = Math.min(x0, x);
    y0 = Math.min(y0, y);
    x1 = Math.max(x1, x);
    y1 = Math.max(y1, y);
  };
  for (const c of region.capsules) {
    add(Math.min(c.a.x, c.b.x) - c.r, Math.min(c.a.y, c.b.y) - c.r);
    add(Math.max(c.a.x, c.b.x) + c.r, Math.max(c.a.y, c.b.y) + c.r);
  }
  for (const poly of region.polygons) for (const p of poly) add(p.x, p.y);
  return { x0, y0, x1, y1 };
}

/**
 * Rasterise the region over integer pixels inside `clip` (e.g. image bounds ∩
 * cat box). Same output shape as `rasterizePolygon`, so it feeds
 * `computeMaskedWhiteness` directly.
 */
export function rasterizeFrontRegion(region: FrontRegion, clip: Rect): PolygonMask {
  const empty: PolygonMask = { rect: { x: 0, y: 0, w: 0, h: 0 }, mask: new Uint8Array(0), count: 0 };
  const b = regionBounds(region);
  const x0 = Math.max(Math.floor(b.x0), Math.ceil(clip.x));
  const y0 = Math.max(Math.floor(b.y0), Math.ceil(clip.y));
  const x1 = Math.min(Math.ceil(b.x1), Math.floor(clip.x + clip.w));
  const y1 = Math.min(Math.ceil(b.y1), Math.floor(clip.y + clip.h));
  const w = x1 - x0;
  const h = y1 - y0;
  if (!(w > 0 && h > 0)) return empty;
  const mask = new Uint8Array(w * h);
  let count = 0;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (inFrontRegion(x0 + x + 0.5, y0 + y + 0.5, region)) {
        mask[y * w + x] = 1;
        count++;
      }
    }
  }
  return { rect: { x: x0, y: y0, w, h }, mask, count };
}

// ---------------------------------------------------------------------------
// Orientation
// ---------------------------------------------------------------------------

export type Orientation = {
  /**
   * Image-plane direction of the BODY AXIS in degrees (0 = pointing right,
   * 90 = down, canvas convention): from tail root (or hip midpoint) to nose,
   * falling back to neck → nose. null when none of those pairs is reliable.
   * It says where the rump→nose line points in the picture, not where the face
   * looks. Checked only against cats whose tail root annotators labelled
   * (held-out AP-10K, n=17: median error 1.7°, left/right right 16/17); the
   * tail root is the weakest keypoint (PCK@0.10 0.83) and is sometimes
   * placed on the floor beside a seated cat, so treat this as a hint.
   */
  headingDeg: number | null;
  /** Which way the body axis points in the image, when it is mostly horizontal. */
  pointsToward: 'left' | 'right' | null;
  /** How many eyes were found reliably (0–2): 2 means the face is turned to the camera. */
  eyesVisible: 0 | 1 | 2;
  /**
   * Coarse guess of which side of the cat the viewer sees. HEURISTIC, not
   * validated against ground truth (AP-10K has no such label):
   *  'face' both eyes visible · 'back' no eyes but neck and tail root visible · 'side' otherwise.
   */
  viewerSees: 'face' | 'back' | 'side';
};

export function estimateOrientation(kps: Keypoint[], minScore = DEFAULT_FRONT_REGION.minScore): Orientation {
  const get = (i: number): Point | null => (kps[i] && kps[i].score >= minScore ? pt(kps[i]) : null);
  const nose = get(KP.nose);
  const neck = get(KP.neck);
  const tail = get(KP.tailRoot);
  const hipPts = [get(KP.leftHip), get(KP.rightHip)].filter((p): p is Point => !!p);
  const hipMid = hipPts.length ? hipPts.reduce((m, p) => ({ x: m.x + p.x / hipPts.length, y: m.y + p.y / hipPts.length }), { x: 0, y: 0 }) : null;
  const rear = tail ?? hipMid ?? neck;

  let headingDeg: number | null = null;
  let pointsToward: Orientation['pointsToward'] = null;
  if (nose && rear && dist(nose, rear) > 1) {
    const dx = nose.x - rear.x;
    const dy = nose.y - rear.y;
    headingDeg = (Math.atan2(dy, dx) * 180) / Math.PI;
    // Mostly horizontal (within ~45° of the x axis) → it points left or right in the image.
    if (Math.abs(dx) >= Math.abs(dy)) pointsToward = dx < 0 ? 'left' : 'right';
  }

  const eyesVisible = ((get(KP.leftEye) ? 1 : 0) + (get(KP.rightEye) ? 1 : 0)) as 0 | 1 | 2;
  const viewerSees: Orientation['viewerSees'] = eyesVisible === 2 ? 'face' : eyesVisible === 0 && neck && tail ? 'back' : 'side';
  return { headingDeg, pointsToward, eyesVisible, viewerSees };
}

// ---------------------------------------------------------------------------
// Closeness helpers
// ---------------------------------------------------------------------------

/**
 * Image y of where the cat touches the ground: the lowest reliable paw, else
 * the bottom of its box. Better than the box bottom for depth ordering when a
 * tail hangs down, a paw is lifted or the box is loose. Unvalidated as a depth
 * cue (no depth ground truth here).
 */
export function groundContactY(kps: Keypoint[], box: Box, minScore = DEFAULT_FRONT_REGION.minScore): number {
  let y = -Infinity;
  for (const i of [KP.leftFrontPaw, KP.rightFrontPaw, KP.leftBackPaw, KP.rightBackPaw]) {
    const k = kps[i];
    if (k && k.score >= minScore) y = Math.max(y, k.y);
  }
  return Number.isFinite(y) ? y : box[1] + box[3];
}

/**
 * Do two cats' keypoint sets nearly coincide? With overlapping cats the model
 * can put both skeletons on the same animal. On held-out AP-10K, 8 of 392
 * same-image pairs did so (similarity ≤ 0.048 of the box) while no other pair
 * came below 0.086, so 0.06 separates them. Needs ≥ 4 mutually reliable points.
 */
export function keypointSetsCoincide(
  a: Keypoint[],
  b: Keypoint[],
  boxA: Box,
  boxB: Box,
  threshold = 0.06,
  minScore = DEFAULT_FRONT_REGION.minScore,
): boolean {
  let sum = 0;
  let n = 0;
  for (let i = 0; i < Math.min(a.length, b.length); i++) {
    if (a[i].score >= minScore && b[i].score >= minScore) {
      sum += Math.hypot(a[i].x - b[i].x, a[i].y - b[i].y);
      n++;
    }
  }
  if (n < 4) return false;
  const scale = Math.max(boxA[2], boxA[3], boxB[2], boxB[3]);
  return sum / n / scale < threshold;
}
