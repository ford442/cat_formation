import { describe, expect, it } from 'vitest';
import {
  buildFrontRegion,
  convexHull,
  distToSegment,
  estimateOrientation,
  groundContactY,
  inFrontRegion,
  keypointSetsCoincide,
  rasterizeFrontRegion,
} from './frontRegion';
import { KEYPOINT_COUNT, KP, type Keypoint } from './keypoints';
import type { Box } from './whiteness';

/**
 * A cat in profile facing RIGHT, standing in a 400×200 box at (0,0):
 * tail root at the left, neck/head at the right, legs down.
 */
function profileCat(overrides: Partial<Record<keyof typeof KP, Partial<Keypoint> | null>> = {}): Keypoint[] {
  const base: Record<keyof typeof KP, [number, number]> = {
    leftEye: [330, 50], rightEye: [345, 50], nose: [370, 70], neck: [300, 70], tailRoot: [40, 70],
    leftShoulder: [280, 100], leftElbow: [285, 140], leftFrontPaw: [290, 190],
    rightShoulder: [265, 100], rightElbow: [262, 140], rightFrontPaw: [255, 190],
    leftHip: [70, 100], leftKnee: [75, 140], leftBackPaw: [80, 190],
    rightHip: [55, 100], rightKnee: [52, 140], rightBackPaw: [48, 190],
  };
  const kps: Keypoint[] = new Array(KEYPOINT_COUNT);
  (Object.keys(KP) as (keyof typeof KP)[]).forEach((name) => {
    const [x, y] = base[name];
    const o = overrides[name];
    kps[KP[name]] = o === null ? { x, y, score: 0.1 } : { x, y, score: 1.2, ...o };
  });
  return kps;
}
const BOX: Box = [0, 0, 400, 200];

describe('geometry helpers', () => {
  it('distToSegment: interior, endpoint and degenerate segment', () => {
    expect(distToSegment({ x: 5, y: 3 }, { x: 0, y: 0 }, { x: 10, y: 0 })).toBeCloseTo(3);
    expect(distToSegment({ x: -4, y: 3 }, { x: 0, y: 0 }, { x: 10, y: 0 })).toBeCloseTo(5);
    expect(distToSegment({ x: 3, y: 4 }, { x: 0, y: 0 }, { x: 0, y: 0 })).toBeCloseTo(5);
  });

  it('convexHull drops interior points', () => {
    const hull = convexHull([
      { x: 0, y: 0 }, { x: 10, y: 0 }, { x: 10, y: 10 }, { x: 0, y: 10 }, { x: 5, y: 5 }, { x: 2, y: 3 },
    ]);
    expect(hull).toHaveLength(4);
  });
});

describe('buildFrontRegion', () => {
  it('builds head + neck + chest + two front legs for a clear profile cat', () => {
    const r = buildFrontRegion(profileCat(), BOX);
    expect(r.ok).toBe(true);
    if (!r.ok) return;
    expect(r.region.parts).toEqual({ head: true, neck: true, chest: true, frontLegs: 2 });
    // face, neck, 2×(shoulder→elbow, elbow→paw)
    expect(r.region.capsules).toHaveLength(2 + 4);
    expect(r.region.bodyLength).toBeCloseTo(260, 5); // neck (300) to tail root (40)
  });

  it('covers the face and chest but not the hindquarters or tail', () => {
    const r = buildFrontRegion(profileCat(), BOX);
    if (!r.ok) throw new Error(r.reason);
    expect(inFrontRegion(345, 55, r.region)).toBe(true); // face
    expect(inFrontRegion(285, 110, r.region)).toBe(true); // chest
    expect(inFrontRegion(290, 180, r.region)).toBe(true); // front paw
    expect(inFrontRegion(60, 100, r.region)).toBe(false); // hip
    expect(inFrontRegion(40, 70, r.region)).toBe(false); // tail root
    expect(inFrontRegion(80, 180, r.region)).toBe(false); // back paw
  });

  it('ignores keypoints below the score threshold', () => {
    // right front leg unreliable → only the left front leg is used
    const r = buildFrontRegion(profileCat({ rightShoulder: null, rightElbow: null, rightFrontPaw: null }), BOX);
    if (!r.ok) throw new Error(r.reason);
    expect(r.region.parts.frontLegs).toBe(1);
    expect(inFrontRegion(255, 180, r.region)).toBe(false); // where the right paw was
  });

  it('falls back to the shoulders when the neck is unreliable', () => {
    const r = buildFrontRegion(profileCat({ neck: null }), BOX);
    if (!r.ok) throw new Error(r.reason);
    expect(r.region.parts.neck).toBe(false);
    expect(r.region.parts.head).toBe(true);
  });

  it('works with a single eye and no nose', () => {
    const r = buildFrontRegion(profileCat({ rightEye: null, nose: null }), BOX);
    expect(r.ok).toBe(true);
  });

  it('rejects when there is no head', () => {
    const r = buildFrontRegion(profileCat({ leftEye: null, rightEye: null, nose: null }), BOX);
    expect(r).toEqual({ ok: false, reason: 'no reliable eyes or nose' });
  });

  it('rejects when there is no neck or shoulder anchor', () => {
    const r = buildFrontRegion(
      profileCat({ neck: null, leftShoulder: null, rightShoulder: null }),
      BOX,
    );
    expect(r).toEqual({ ok: false, reason: 'no reliable neck or shoulders' });
  });

  it('rejects a head that sits outside the cat box (keypoints on a neighbour)', () => {
    const r = buildFrontRegion(profileCat({ nose: { x: 900, y: 70 }, leftEye: { x: 880, y: 50 }, rightEye: { x: 895, y: 50 } }), BOX);
    expect(r).toEqual({ ok: false, reason: 'keypoints fall outside the cat box' });
  });

  it('respects a custom score threshold', () => {
    const cat = profileCat();
    cat[KP.leftEye].score = cat[KP.rightEye].score = cat[KP.nose].score = 0.6;
    expect(buildFrontRegion(cat, BOX, { minScore: 0.5 }).ok).toBe(true);
    expect(buildFrontRegion(cat, BOX, { minScore: 0.7 }).ok).toBe(false);
  });
});

describe('rasterizeFrontRegion', () => {
  it('produces a mask whose set pixels are exactly those inFrontRegion accepts', () => {
    const r = buildFrontRegion(profileCat(), BOX);
    if (!r.ok) throw new Error(r.reason);
    const { rect, mask, count } = rasterizeFrontRegion(r.region, { x: 0, y: 0, w: 400, h: 200 });
    expect(count).toBeGreaterThan(1000);
    let n = 0;
    for (let y = 0; y < rect.h; y++) {
      for (let x = 0; x < rect.w; x++) {
        const inside = inFrontRegion(rect.x + x + 0.5, rect.y + y + 0.5, r.region);
        expect(mask[y * rect.w + x]).toBe(inside ? 1 : 0);
        n += mask[y * rect.w + x];
      }
    }
    expect(n).toBe(count);
  });

  it('is clipped to the given rectangle', () => {
    const r = buildFrontRegion(profileCat(), BOX);
    if (!r.ok) throw new Error(r.reason);
    const clip = { x: 250, y: 0, w: 100, h: 100 };
    const { rect } = rasterizeFrontRegion(r.region, clip);
    expect(rect.x).toBeGreaterThanOrEqual(250);
    expect(rect.x + rect.w).toBeLessThanOrEqual(350);
    expect(rect.y + rect.h).toBeLessThanOrEqual(100);
  });

  it('returns an empty mask when the clip misses the region', () => {
    const r = buildFrontRegion(profileCat(), BOX);
    if (!r.ok) throw new Error(r.reason);
    expect(rasterizeFrontRegion(r.region, { x: 2000, y: 2000, w: 10, h: 10 }).count).toBe(0);
  });
});

describe('estimateOrientation', () => {
  it('reads the heading and direction of a cat facing right', () => {
    const o = estimateOrientation(profileCat());
    expect(o.pointsToward).toBe('right');
    expect(o.headingDeg!).toBeGreaterThan(-10);
    expect(o.headingDeg!).toBeLessThan(10);
    expect(o.viewerSees).toBe('face'); // both eyes found
  });

  it('flips for a cat facing left', () => {
    const cat = profileCat().map((k) => ({ ...k, x: 400 - k.x }));
    expect(estimateOrientation(cat).pointsToward).toBe('left');
  });

  it('reports "back" when no eyes are found but neck and tail root are', () => {
    const o = estimateOrientation(profileCat({ leftEye: null, rightEye: null }));
    expect(o.eyesVisible).toBe(0);
    expect(o.viewerSees).toBe('back');
  });

  it('reports "side" with one eye', () => {
    const o = estimateOrientation(profileCat({ rightEye: null }));
    expect(o.eyesVisible).toBe(1);
    expect(o.viewerSees).toBe('side');
  });

  it('has no direction for a cat pointing at/away from the camera (mostly vertical heading)', () => {
    const cat = profileCat({ nose: { x: 305, y: 160 } });
    expect(estimateOrientation(cat).pointsToward).toBe('right'); // |dx| = 265 ≥ |dy|: still horizontal vs tail
    const vertical = profileCat({ tailRoot: { x: 300, y: 10 }, nose: { x: 305, y: 160 } });
    expect(estimateOrientation(vertical).pointsToward).toBeNull();
  });

  it('heading is null when nose and rear are unreliable', () => {
    expect(estimateOrientation(profileCat({ nose: null })).headingDeg).toBeNull();
  });
});

describe('closeness helpers', () => {
  it('groundContactY uses the lowest reliable paw, not the box bottom', () => {
    const cat = profileCat({ leftBackPaw: { y: 150 }, rightBackPaw: { y: 150 }, leftFrontPaw: { y: 160 }, rightFrontPaw: { y: 155 } });
    expect(groundContactY(cat, [0, 0, 400, 220])).toBe(160);
  });

  it('groundContactY falls back to the box bottom without reliable paws', () => {
    const cat = profileCat({ leftFrontPaw: null, rightFrontPaw: null, leftBackPaw: null, rightBackPaw: null });
    expect(groundContactY(cat, [0, 10, 400, 220])).toBe(230);
  });
});

describe('keypointSetsCoincide', () => {
  it('detects two cats that were given the same skeleton', () => {
    const a = profileCat();
    const b = profileCat().map((k) => ({ ...k, x: k.x + 3, y: k.y - 2 }));
    expect(keypointSetsCoincide(a, b, BOX, BOX)).toBe(true);
  });

  it('does not flag two different cats', () => {
    const a = profileCat();
    const b = profileCat().map((k) => ({ ...k, x: k.x + 150 }));
    expect(keypointSetsCoincide(a, b, BOX, BOX)).toBe(false);
  });

  it('needs at least 4 mutually reliable keypoints', () => {
    const a = profileCat().map((k, i) => ({ ...k, score: i < 3 ? 1 : 0.1 }));
    expect(keypointSetsCoincide(a, profileCat(), BOX, BOX)).toBe(false);
  });
});
