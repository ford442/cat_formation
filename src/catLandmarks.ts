/**
 * TF.js side of the cat face-landmark pipeline, adapted from
 * DanielRapp/cat-filter (MIT; the model weights have their own licence note in
 * public/models/README.md).
 *
 * Two graph models, both taking a 224×224 RGB image in [0,1]:
 *  - `cat_box`:       whole picture → 2 corner points (x1,y1,x2,y2) of the face
 *  - `cat_landmarks`: face crop     → 9 (x,y) points (see headRegion.ts)
 *
 * They are face models, trained on close-ups of upright faces, so we don't
 * feed them the full photo:
 *  1. crop a square around each coco-ssd cat box and let the box model find the face;
 *  2. run the landmark model on that face for a first guess;
 *  3. re-frame the face canonically (centred on the eyes, rotated so the eye
 *     line is level, scaled by eye distance) and run the landmark model on
 *     that, and again on a mirrored copy.
 * The final landmarks are the mean of the last two runs, and how much they
 * disagree is our confidence signal (the models output none).
 */

import * as tf from '@tensorflow/tfjs';
import {
  MODEL_SIZE,
  alignedWindow,
  averageLandmarks,
  faceSquareFromBoxOutput,
  landmarkDisagreement,
  parseLandmarks,
  relabelMirrored,
  squareCropAround,
  windowToSource,
  type CatLandmarks,
  type FaceWindow,
} from './headRegion';
import type { Box } from './whiteness';

export type Precision = 'uint8' | 'uint16' | 'f32';

export type CatFaceModels = {
  box: tf.GraphModel;
  landmarks: tf.GraphModel;
  precision: Precision;
};

const CDN = 'https://cdn.jsdelivr.net/gh/DanielRapp/cat-filter@master';

function modelUrls(precision: Precision) {
  // Only uint8 is bundled with the app; the rest come from the cat-filter repo.
  // (cat-filter ships no f32 box model, so f32 pairs with the uint16 box model.)
  const boxPrecision = precision === 'f32' ? 'uint16' : precision;
  const base = precision === 'uint8' ? `${import.meta.env.BASE_URL}models` : CDN;
  return {
    box: `${base}/cat_box_${boxPrecision}/model.json`,
    landmarks: `${base}/cat_landmarks_${precision}/model.json`,
  };
}

/** Load both models and run a dummy pass so first real use isn't slow. */
export async function loadCatFaceModels(precision: Precision = 'uint8'): Promise<CatFaceModels> {
  const urls = modelUrls(precision);
  const [box, landmarks] = await Promise.all([
    tf.loadGraphModel(urls.box),
    tf.loadGraphModel(urls.landmarks),
  ]);
  for (const m of [box, landmarks]) {
    const warm = tf.zeros([1, MODEL_SIZE, MODEL_SIZE, 3]);
    const out = m.execute(warm) as tf.Tensor;
    await out.data();
    tf.dispose([warm, out]);
  }
  return { box, landmarks, precision };
}

export type LandmarkDetection = {
  /** Average of the normal and mirrored runs, in canvas coordinates. */
  landmarks: CatLandmarks;
  /** Mean disagreement between the two runs, in eye distances. */
  disagreement: number;
  /** First-guess landmarks, before re-framing, for debugging. */
  initial: CatLandmarks;
  /** The final normal and mirrored runs (mirrored one mapped back and relabelled), for debugging. */
  runs: [CatLandmarks, CatLandmarks];
};

/**
 * Find face landmarks for one cat. `source` must hold the clean image (no
 * overlay). Returns null if no face could be framed.
 */
export async function detectCatLandmarks(
  models: CatFaceModels,
  source: HTMLCanvasElement,
  catBox: Box,
): Promise<LandmarkDetection | null> {
  // 1. Face box, from a square crop around the cat (stretched to 224×224, as cat-filter does).
  const crop = squareCropAround(catBox, source.width, source.height);
  const boxIn = makeCanvas();
  boxIn.getContext('2d')!.drawImage(source, crop.x, crop.y, crop.w, crop.h, 0, 0, MODEL_SIZE, MODEL_SIZE);
  const sq = faceSquareFromBoxOutput(await infer(models.box, boxIn));
  if (!sq) return null;
  const kx = crop.w / MODEL_SIZE;
  const ky = crop.h / MODEL_SIZE;
  const first: FaceWindow = {
    cx: crop.x + sq.cx * kx,
    cy: crop.y + sq.cy * ky,
    side: sq.side * ((kx + ky) / 2),
    angle: 0,
    flip: false,
  };

  // 2. First-guess landmarks.
  const initial = await landmarksIn(models, source, first);
  if (!initial) return null;

  // 3. Canonical re-framing, normal and mirrored.
  const win = alignedWindow(initial);
  const winM = alignedWindow(initial, true);
  if (!win || !winM) return null;
  const normal = await landmarksIn(models, source, win);
  const mirrored = await landmarksIn(models, source, winM);
  if (!normal || !mirrored) return null;

  return {
    landmarks: averageLandmarks(normal, mirrored),
    disagreement: landmarkDisagreement(normal, mirrored),
    initial,
    runs: [normal, mirrored],
  };
}

/** Run the landmark model on `win` of `source`; result is in source coordinates, labels as the viewer sees them. */
async function landmarksIn(
  models: CatFaceModels,
  source: HTMLCanvasElement,
  win: FaceWindow,
): Promise<CatLandmarks | null> {
  const c = makeCanvas();
  const g = c.getContext('2d')!;
  g.fillStyle = '#000';
  g.fillRect(0, 0, MODEL_SIZE, MODEL_SIZE);
  // source → window: undo the centre, rotate the eye line level, scale, optionally mirror.
  g.translate(MODEL_SIZE / 2, MODEL_SIZE / 2);
  if (win.flip) g.scale(-1, 1);
  g.scale(MODEL_SIZE / win.side, MODEL_SIZE / win.side);
  g.rotate(-win.angle);
  g.translate(-win.cx, -win.cy);
  g.drawImage(source, 0, 0);

  const raw = await infer(models.landmarks, c);
  const pts = parseLandmarks(raw, (qx, qy) => windowToSource(win, qx, qy));
  if (!pts) return null;
  // A mirrored run labels points by position in the mirrored image: swap back.
  return win.flip ? relabelMirrored(pts) : pts;
}

async function infer(model: tf.GraphModel, canvas: HTMLCanvasElement): Promise<Float32Array> {
  const input = tf.tidy(() => tf.browser.fromPixels(canvas, 3).toFloat().div(255).expandDims(0));
  const out = model.execute(input) as tf.Tensor;
  const data = (await out.data()) as Float32Array;
  tf.dispose([input, out]);
  return data;
}

function makeCanvas(): HTMLCanvasElement {
  const c = document.createElement('canvas');
  c.width = MODEL_SIZE;
  c.height = MODEL_SIZE;
  return c;
}
