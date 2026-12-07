import { describe, expect, it } from 'vitest';
import {
  FLIP_INDICES,
  INPUT_SIZE,
  KEYPOINT_COUNT,
  KEYPOINT_NAMES,
  KP,
  MEAN,
  SIMCC_BINS,
  SKELETON,
  STD,
  cropToSource,
  cropTransform,
  cropWindow,
  decodeSimcc,
  keypointsFromSimcc,
  mergeFlipped,
  packInput,
} from './keypoints';
import golden from './__fixtures__/simcc_golden.json';

describe('keypoint definitions', () => {
  it('has 17 names and a self-inverse flip table', () => {
    expect(KEYPOINT_NAMES).toHaveLength(KEYPOINT_COUNT);
    expect(FLIP_INDICES).toHaveLength(KEYPOINT_COUNT);
    FLIP_INDICES.forEach((j, i) => expect(FLIP_INDICES[j]).toBe(i));
    expect(FLIP_INDICES[KP.nose]).toBe(KP.nose);
    expect(FLIP_INDICES[KP.leftEye]).toBe(KP.rightEye);
    expect(FLIP_INDICES[KP.leftFrontPaw]).toBe(KP.rightFrontPaw);
    expect(FLIP_INDICES[KP.leftHip]).toBe(KP.rightHip);
  });

  it('skeleton only references valid keypoints', () => {
    for (const [a, b] of SKELETON) {
      expect(a).toBeGreaterThanOrEqual(0);
      expect(b).toBeLessThan(KEYPOINT_COUNT);
    }
  });
});

describe('crop geometry', () => {
  it('squares the box (longer side) and pads by 1.25', () => {
    expect(cropWindow([100, 50, 200, 100])).toEqual({ cx: 200, cy: 100, size: 250 });
    expect(cropWindow([0, 0, 40, 80], 1)).toEqual({ cx: 20, cy: 40, size: 80 });
  });

  it('maps the window centre to the crop centre and the window corners to the crop corners', () => {
    const win = cropWindow([100, 50, 200, 100]);
    const [a, b, c, d, e, f] = cropTransform(win);
    const apply = (x: number, y: number) => ({ x: a * x + c * y + e, y: b * x + d * y + f });
    expect(apply(win.cx, win.cy)).toEqual({ x: INPUT_SIZE / 2, y: INPUT_SIZE / 2 });
    const tl = apply(win.cx - win.size / 2, win.cy - win.size / 2);
    expect(tl.x).toBeCloseTo(0);
    expect(tl.y).toBeCloseTo(0);
    const br = apply(win.cx + win.size / 2, win.cy + win.size / 2);
    expect(br.x).toBeCloseTo(INPUT_SIZE);
    expect(br.y).toBeCloseTo(INPUT_SIZE);
  });

  it('cropToSource inverts cropTransform', () => {
    const win = cropWindow([37, 12, 311, 190]);
    const [a, , , d, e, f] = cropTransform(win);
    for (const [sx, sy] of [[50, 40], [200, 100], [300, 180]]) {
      const back = cropToSource(a * sx + e, d * sy + f, win);
      expect(back.x).toBeCloseTo(sx, 6);
      expect(back.y).toBeCloseTo(sy, 6);
    }
  });
});

describe('packInput', () => {
  const size = 4;
  // RGBA with a recognisable value per pixel: r = x, g = y, b = 255 - x
  const rgba = new Uint8ClampedArray(size * size * 4);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const i = (y * size + x) * 4;
      rgba[i] = x;
      rgba[i + 1] = y;
      rgba[i + 2] = 255 - x;
      rgba[i + 3] = 255;
    }
  }

  it('writes planar CHW normalised with the model mean/std', () => {
    const out = new Float32Array(3 * size * size);
    packInput(rgba, out, 0, false, size);
    const plane = size * size;
    expect(out[1 * size + 2]).toBeCloseTo((2 - MEAN[0]) / STD[0], 5); // R at (x=2,y=1)
    expect(out[plane + 1 * size + 2]).toBeCloseTo((1 - MEAN[1]) / STD[1], 5); // G
    expect(out[2 * plane + 1 * size + 2]).toBeCloseTo((253 - MEAN[2]) / STD[2], 5); // B
  });

  it('mirror flips left↔right and respects the batch offset', () => {
    const plane = size * size;
    const out = new Float32Array(2 * 3 * plane);
    packInput(rgba, out, 0, false, size);
    packInput(rgba, out, 3 * plane, true, size);
    for (let x = 0; x < size; x++) {
      expect(out[3 * plane + x]).toBeCloseTo(out[size - 1 - x], 6); // row 0, red plane
    }
  });
});

describe('SimCC decode', () => {
  it('takes argmax/2 per axis and min(max_x, max_y) as the score', () => {
    const k = 2;
    const x = new Float32Array(k * SIMCC_BINS);
    const y = new Float32Array(k * SIMCC_BINS);
    x[10] = 0.9; // keypoint 0: x bin 10 (value 0.9)
    y[300] = 0.4; //            y bin 300 (value 0.4)
    x[SIMCC_BINS + 511] = 1.5; // keypoint 1
    y[SIMCC_BINS + 0] = 2.0;
    const [a, b] = decodeSimcc(x, y, k);
    expect(a).toEqual({ x: 5, y: 150, score: expect.closeTo(0.4, 6) });
    expect(b.x).toBe(255.5);
    expect(b.y).toBe(0);
    expect(b.score).toBeCloseTo(1.5, 6);
  });

  it('parks keypoints with score <= 0 at the -1-bin sentinel, like mmpose', () => {
    const x = new Float32Array(SIMCC_BINS).fill(-0.5);
    const y = new Float32Array(SIMCC_BINS).fill(-0.5);
    const [p] = decodeSimcc(x, y, 1);
    expect(p.score).toBeLessThanOrEqual(0);
    expect(p.x).toBe(-0.5);
    expect(p.y).toBe(-0.5);
  });

  it('maps decoded points into the source image', () => {
    const win = { cx: 200, cy: 100, size: 512 }; // 2 source px per crop px
    const x = new Float32Array(KEYPOINT_COUNT * SIMCC_BINS);
    const y = new Float32Array(KEYPOINT_COUNT * SIMCC_BINS);
    for (let k = 0; k < KEYPOINT_COUNT; k++) {
      x[k * SIMCC_BINS + 256] = 1; // crop x = 128
      y[k * SIMCC_BINS + 100] = 1; // crop y = 50
    }
    const kp = keypointsFromSimcc(x, y, win)[0];
    expect(kp.x).toBeCloseTo(128 * 2 + (200 - 256));
    expect(kp.y).toBeCloseTo(50 * 2 + (100 - 256));
  });
});

/** Rebuild a dense (K, W) array from the fixture's sparse [k, bin, value] triples (bin -1 = fill the row). */
function dense(trip: number[][], k: number, w: number): Float32Array {
  const a = new Float32Array(k * w);
  for (const [row, bin, v] of trip) {
    if (bin === -1) a.fill(v, row * w, (row + 1) * w);
    else a[row * w + bin] = Math.max(a[row * w + bin], v);
  }
  return a;
}

describe('parity with the Python reference (tools/keypoints/rtmpose.py)', () => {
  const { k, w } = golden;
  const x = dense(golden.x, k, w);
  const y = dense(golden.y, k, w);

  it('decodes the same locations and scores', () => {
    const pts = decodeSimcc(x, y, k, w, w);
    pts.forEach((p, i) => {
      const [ex, ey] = golden.plain.locs[i];
      expect(p.score).toBeCloseTo(golden.plain.vals[i], 5);
      expect(p.x).toBeCloseTo(ex, 5);
      expect(p.y).toBeCloseTo(ey, 5);
    });
  });

  it('flip-merges the same way (left/right swap + reversed x bins)', () => {
    const fx = dense(golden.fx, k, w);
    const fy = dense(golden.fy, k, w);
    const mx = x.slice();
    const my = y.slice();
    mergeFlipped(mx, my, fx, fy, k, w, w);
    const pts = decodeSimcc(mx, my, k, w, w);
    pts.forEach((p, i) => {
      const [ex, ey] = golden.merged.locs[i];
      expect(p.score).toBeCloseTo(golden.merged.vals[i], 5);
      expect(p.x).toBeCloseTo(ex, 5);
      expect(p.y).toBeCloseTo(ey, 5);
    });
  });
});
