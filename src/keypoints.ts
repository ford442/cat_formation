/**
 * Pure (no DOM, no ONNX) pieces of the RTMPose-m AP-10K body-keypoint pipeline.
 * `animalPose.ts` wires these to onnxruntime-web and a canvas; keeping them
 * here lets them be unit tested, and `tools/keypoints/rtmpose.py` is the
 * Python reference they are checked against.
 *
 * Pipeline (top-down, mirrors mmpose 1.x):
 *   cat box → square window (×1.25 padding) → 256×256 crop → mean/std
 *   normalise → network → SimCC (x: 512 bins, y: 512 bins per keypoint)
 *   → argmax / 2 → map back to the image.
 *
 * AP-10K defines 17 keypoints shared by 54 quadruped species. Note what it
 * does NOT have: no spine/withers/throat points, only `neck` and `root_of_tail`.
 * Left/right are the animal's own sides in the dataset's convention, which for a
 * cat facing the camera is the opposite of image-left/right; we avoid relying
 * on that and use geometry instead (see `frontRegion.ts`).
 */

import type { Box } from './whiteness';

export const KP = {
  leftEye: 0,
  rightEye: 1,
  nose: 2,
  neck: 3,
  tailRoot: 4,
  leftShoulder: 5,
  leftElbow: 6,
  leftFrontPaw: 7,
  rightShoulder: 8,
  rightElbow: 9,
  rightFrontPaw: 10,
  leftHip: 11,
  leftKnee: 12,
  leftBackPaw: 13,
  rightHip: 14,
  rightKnee: 15,
  rightBackPaw: 16,
} as const;

export const KEYPOINT_COUNT = 17;

export const KEYPOINT_NAMES = [
  'left_eye', 'right_eye', 'nose', 'neck', 'root_of_tail',
  'left_shoulder', 'left_elbow', 'left_front_paw',
  'right_shoulder', 'right_elbow', 'right_front_paw',
  'left_hip', 'left_knee', 'left_back_paw',
  'right_hip', 'right_knee', 'right_back_paw',
] as const;

/** Each keypoint's left/right partner (identity for the midline points). */
export const FLIP_INDICES = [1, 0, 2, 3, 4, 8, 9, 10, 5, 6, 7, 14, 15, 16, 11, 12, 13] as const;

/** Bones to draw, as index pairs. */
export const SKELETON: ReadonlyArray<readonly [number, number]> = [
  [KP.leftEye, KP.rightEye], [KP.leftEye, KP.nose], [KP.rightEye, KP.nose],
  [KP.nose, KP.neck], [KP.neck, KP.tailRoot],
  [KP.neck, KP.leftShoulder], [KP.leftShoulder, KP.leftElbow], [KP.leftElbow, KP.leftFrontPaw],
  [KP.neck, KP.rightShoulder], [KP.rightShoulder, KP.rightElbow], [KP.rightElbow, KP.rightFrontPaw],
  [KP.tailRoot, KP.leftHip], [KP.leftHip, KP.leftKnee], [KP.leftKnee, KP.leftBackPaw],
  [KP.tailRoot, KP.rightHip], [KP.rightHip, KP.rightKnee], [KP.rightKnee, KP.rightBackPaw],
];

export const INPUT_SIZE = 256;
export const SIMCC_BINS = 512;
export const SIMCC_SPLIT_RATIO = 2;
export const BBOX_PADDING = 1.25;
/** RGB, in 0–255 units, from the mmpose config. */
export const MEAN = [123.675, 116.28, 103.53] as const;
export const STD = [58.395, 57.12, 57.375] as const;

export type Keypoint = { x: number; y: number; score: number };

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------

/** The square window of the source image that gets cropped: centre and side length in pixels. */
export type CropWindow = { cx: number; cy: number; size: number };

/**
 * Box → crop window: make the box square (aspect 1:1, grow the shorter side),
 * then pad by `padding`. Matches mmpose's GetBBoxCenterScale + aspect fix.
 */
export function cropWindow(box: Box, padding = BBOX_PADDING): CropWindow {
  const [x, y, w, h] = box;
  return { cx: x + w / 2, cy: y + h / 2, size: Math.max(w, h) * padding };
}

/**
 * Canvas `setTransform(a, b, c, d, e, f)` arguments that map the source image
 * onto a `outSize`×`outSize` crop of `win`. (No rotation, so b = c = 0.)
 */
export function cropTransform(win: CropWindow, outSize = INPUT_SIZE): [number, number, number, number, number, number] {
  const s = outSize / win.size;
  return [s, 0, 0, s, outSize / 2 - s * win.cx, outSize / 2 - s * win.cy];
}

/** A point in crop pixels → source-image pixels. */
export function cropToSource(px: number, py: number, win: CropWindow, outSize = INPUT_SIZE): { x: number; y: number } {
  const k = win.size / outSize;
  return { x: px * k + win.cx - win.size / 2, y: py * k + win.cy - win.size / 2 };
}

// ---------------------------------------------------------------------------
// Tensor packing
// ---------------------------------------------------------------------------

/**
 * RGBA pixels (as from `getImageData` on the 256×256 crop) → planar float32
 * CHW, normalised with the model's mean/std. With `mirror`, the crop is
 * flipped left↔right (for flip-test augmentation). Writes into `out` at
 * `offset` so a flip pair can share one batch buffer.
 */
export function packInput(
  rgba: ArrayLike<number>,
  out: Float32Array,
  offset = 0,
  mirror = false,
  size = INPUT_SIZE,
): void {
  const plane = size * size;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const sx = mirror ? size - 1 - x : x;
      const src = (y * size + sx) * 4;
      const dst = offset + y * size + x;
      out[dst] = (rgba[src] - MEAN[0]) / STD[0];
      out[dst + plane] = (rgba[src + 1] - MEAN[1]) / STD[1];
      out[dst + 2 * plane] = (rgba[src + 2] - MEAN[2]) / STD[2];
    }
  }
}

// ---------------------------------------------------------------------------
// SimCC decoding
// ---------------------------------------------------------------------------

/**
 * Average a normal run with a flip-test run. `flipped` holds one instance's
 * SimCC rows for the mirrored input; its left/right keypoints are swapped back
 * and, for x, its bins reversed (mmpose `flip_vectors`). Result goes into
 * `normal` in place.
 */
export function mergeFlipped(
  normalX: Float32Array,
  normalY: Float32Array,
  flippedX: Float32Array,
  flippedY: Float32Array,
  k = KEYPOINT_COUNT,
  wx = SIMCC_BINS,
  wy = SIMCC_BINS,
): void {
  for (let i = 0; i < k; i++) {
    const j = FLIP_INDICES[i];
    for (let b = 0; b < wx; b++) {
      normalX[i * wx + b] = (normalX[i * wx + b] + flippedX[j * wx + (wx - 1 - b)]) / 2;
    }
    for (let b = 0; b < wy; b++) {
      normalY[i * wy + b] = (normalY[i * wy + b] + flippedY[j * wy + b]) / 2;
    }
  }
}

/**
 * One instance's SimCC rows → keypoints in crop pixels, with mmpose's score:
 * argmax over each axis, score = min(max_x, max_y) of the raw output (not a
 * probability; ≤ 0 means "no keypoint"). Not mapped back to the image yet.
 */
export function decodeSimcc(
  simccX: Float32Array,
  simccY: Float32Array,
  k = KEYPOINT_COUNT,
  wx = SIMCC_BINS,
  wy = SIMCC_BINS,
): Keypoint[] {
  const out: Keypoint[] = [];
  for (let i = 0; i < k; i++) {
    let bx = 0;
    let vx = -Infinity;
    for (let b = 0; b < wx; b++) {
      const v = simccX[i * wx + b];
      if (v > vx) {
        vx = v;
        bx = b;
      }
    }
    let by = 0;
    let vy = -Infinity;
    for (let b = 0; b < wy; b++) {
      const v = simccY[i * wy + b];
      if (v > vy) {
        vy = v;
        by = b;
      }
    }
    const score = Math.min(vx, vy);
    // mmpose parks keypoints with score <= 0 at -1 (bins); consumers must treat them as missing.
    out.push(
      score > 0
        ? { x: bx / SIMCC_SPLIT_RATIO, y: by / SIMCC_SPLIT_RATIO, score }
        : { x: -1 / SIMCC_SPLIT_RATIO, y: -1 / SIMCC_SPLIT_RATIO, score },
    );
  }
  return out;
}

/** Decode + map to the source image. */
export function keypointsFromSimcc(simccX: Float32Array, simccY: Float32Array, win: CropWindow): Keypoint[] {
  return decodeSimcc(simccX, simccY).map((p) => ({ ...cropToSource(p.x, p.y, win), score: p.score }));
}
