import * as cocoSsd from '@tensorflow-models/coco-ssd';
import '@tensorflow/tfjs';
import {
  assessLandmarks,
  headNeckPolygon,
  rasterizePolygon,
  type CatLandmarks,
} from './headRegion';
import {
  detectCatLandmarks,
  loadCatFaceModels,
  type CatFaceModels,
  type Precision,
} from './catLandmarks';
import { detectBodyKeypoints, loadAnimalPose, type AnimalPoseModel } from './animalPose';
import {
  buildFrontRegion,
  estimateOrientation,
  groundContactY,
  keypointSetsCoincide,
  rasterizeFrontRegion,
} from './frontRegion';
import type { Keypoint } from './keypoints';
import {
  computeMaskedWhiteness,
  computeSampleRegion,
  computeWhiteness,
  DEFAULT_CONFIG,
  type WhitenessConfig,
} from './whiteness';
import { drawOverlay, type OverlayLayers } from './overlay';
import { catName } from './ranking';
import { renderResults } from './resultsView';
import type { DetectedCat } from './types';

const canvas = document.getElementById('canvas') as HTMLCanvasElement;
const ctx = canvas.getContext('2d')!;
const fileInput = document.getElementById('fileInput') as HTMLInputElement;
const randomBtn = document.getElementById('randomBtn') as HTMLButtonElement;
const analyzeBtn = document.getElementById('analyzeBtn') as HTMLButtonElement;
const resultsEl = document.getElementById('results') as HTMLElement;
const statusEl = document.getElementById('status') as HTMLElement;
const statusText = document.getElementById('statusText') as HTMLElement;
const statusProgress = document.getElementById('statusProgress') as HTMLProgressElement;
const retryBtn = document.getElementById('retryBtn') as HTMLButtonElement;
const stageEl = document.getElementById('stage') as HTMLElement;
const layersEl = document.getElementById('layers') as HTMLFieldSetElement;
const layerInputs = {
  boxes: document.getElementById('layerBoxes') as HTMLInputElement,
  regions: document.getElementById('layerRegions') as HTMLInputElement,
  points: document.getElementById('layerPoints') as HTMLInputElement,
  unusedPoints: document.getElementById('layerUnused') as HTMLInputElement,
};
const themeSelect = document.getElementById('theme') as HTMLSelectElement;

const cfgInset = document.getElementById('cfgInset') as HTMLInputElement;
const cfgTop = document.getElementById('cfgTop') as HTMLInputElement;
const cfgMid = document.getElementById('cfgMid') as HTMLInputElement;
const cfgBot = document.getElementById('cfgBot') as HTMLInputElement;
const cfgCenter = document.getElementById('cfgCenter') as HTMLInputElement;
const cfgFront = document.getElementById('cfgFront') as HTMLInputElement;
const cfgLandmarks = document.getElementById('cfgLandmarks') as HTMLInputElement;
const cfgKeypoints = document.getElementById('cfgKeypoints') as HTMLInputElement;

// Initialise the settings inputs from the defaults, and read them back on analyze.
cfgInset.value = String(Math.round(DEFAULT_CONFIG.inset * 100));
[cfgTop.value, cfgMid.value, cfgBot.value] = DEFAULT_CONFIG.rowWeights.map(String);
cfgCenter.value = String(DEFAULT_CONFIG.centerBias);
cfgFront.value = String(DEFAULT_CONFIG.frontSideBoost);

function readConfig(): Partial<WhitenessConfig> {
  const num = (el: HTMLInputElement, fallback: number) => {
    const v = parseFloat(el.value);
    return Number.isFinite(v) ? v : fallback;
  };
  return {
    inset: num(cfgInset, DEFAULT_CONFIG.inset * 100) / 100,
    rowWeights: [
      num(cfgTop, DEFAULT_CONFIG.rowWeights[0]),
      num(cfgMid, DEFAULT_CONFIG.rowWeights[1]),
      num(cfgBot, DEFAULT_CONFIG.rowWeights[2]),
    ],
    centerBias: num(cfgCenter, DEFAULT_CONFIG.centerBias),
    frontSideBoost: num(cfgFront, DEFAULT_CONFIG.frontSideBoost),
  };
}

let model: cocoSsd.ObjectDetection | null = null;
let faceModels: CatFaceModels | null = null;
let poseModel: AnimalPoseModel | null = null;
let hasImage = false;
let busy = false;
/** Cats currently drawn on the overlay. */
let shownCats: DetectedCat[] = [];

type StatusKind = 'info' | 'loading' | 'warning' | 'error';

/** One status line for everything transient; `progress` (0–1) adds a bar. */
function setStatus(kind: StatusKind, text: string, progress?: number) {
  statusEl.dataset.kind = kind;
  // Only touch the text when it changes, so screen readers don't repeat it on every progress tick.
  if (statusText.textContent !== text) statusText.textContent = text;
  statusProgress.hidden = progress === undefined;
  if (progress !== undefined) statusProgress.value = progress;
}

function setBusy(value: boolean) {
  busy = value;
  fileInput.disabled = randomBtn.disabled = busy;
  analyzeBtn.disabled = busy || !model || !hasImage;
}

function showIdleStatus() {
  if (!model) setStatus('loading', 'Loading the cat detector…');
  else if (hasImage) setStatus('info', 'Photo ready. Press Analyze to rank the cats.');
  else setStatus('info', 'Ready. Upload a photo with two or more cats, or get a random one.');
}

// The visible canvas gets overlays drawn on it, so detection and pixel
// sampling read from this untouched copy of the image instead.
const srcCanvas = document.createElement('canvas');
const srcCtx = srcCanvas.getContext('2d', { willReadFrequently: true })!;

/** `?precision=uint8|uint16|f32` picks the speed/accuracy variant of the face models. */
function requestedPrecision(): Precision {
  const p = new URLSearchParams(location.search).get('precision');
  return p === 'uint16' || p === 'f32' ? p : 'uint8';
}

/** Load the body-pose model on first use (≈29 MB: 14 MB model + 15 MB ONNX Runtime WASM). */
async function ensurePoseModel(): Promise<AnimalPoseModel | null> {
  if (poseModel) return poseModel;
  const text = 'Loading the body-pose model (about 29 MB the first time)…';
  try {
    setStatus('loading', text);
    poseModel = await loadAnimalPose({ onProgress: (f) => setStatus('loading', text, f) });
  } catch (err) {
    console.error('Body-pose model failed to load', err);
    cfgKeypoints.checked = false;
    cfgKeypoints.disabled = true;
  }
  return poseModel;
}

async function loadModel() {
  retryBtn.hidden = true;
  if (!busy) showIdleStatus();
  // The face models are an optional refinement: if they fail to load we keep
  // working with the bounding-box method.
  try {
    const [coco, face] = await Promise.all([
      cocoSsd.load(),
      loadCatFaceModels(requestedPrecision()).catch((err) => {
        console.error('Cat face models failed to load', err);
        return null;
      }),
    ]);
    model = coco;
    faceModels = face;
    cfgLandmarks.disabled = !face;
    if (!face) cfgLandmarks.checked = false;
  } catch (err) {
    console.error('Cat detector failed to load', err);
    setStatus('error', 'The cat detector could not be downloaded. Check your connection, then try again.');
    retryBtn.hidden = false;
    return;
  }
  setBusy(busy);
  if (busy) return; // a photo is loading; it will set the status when it's done
  if (faceModels) showIdleStatus();
  else setStatus('warning', 'Ready, but the face model did not load, so cats will be scored by their whole box.');
}

function setImage(img: HTMLImageElement) {
  const maxW = 1000;
  const scale = Math.min(1, maxW / img.width);
  canvas.width = srcCanvas.width = Math.round(img.width * scale);
  canvas.height = srcCanvas.height = Math.round(img.height * scale);
  srcCtx.drawImage(img, 0, 0, canvas.width, canvas.height);
  hasImage = true;
  stageEl.dataset.empty = 'false';
  showCats([]);
  resultsEl.replaceChildren();
}

/** Load a photo into the stage, reporting `failure` if it can't be read. */
async function openImage(getUrl: () => string | Promise<string>, loading: string, failure: string) {
  if (busy) return;
  setBusy(true);
  setStatus('loading', loading);
  try {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    const url = await getUrl();
    await new Promise<void>((resolve, reject) => {
      img.onload = () => resolve();
      img.onerror = () => reject(new Error('Image failed to load'));
      img.src = url;
    });
    setImage(img);
    setBusy(false);
    if (retryBtn.hidden) showIdleStatus();
    else setStatus('error', 'The photo is ready, but the cat detector is not loaded. Try loading it again.');
  } catch (err) {
    console.error(err);
    setBusy(false);
    setStatus('error', failure);
  }
}

fileInput.addEventListener('change', async () => {
  const file = fileInput.files?.[0];
  if (!file) return;
  const url = URL.createObjectURL(file);
  await openImage(() => url, 'Opening your photo…', 'That file could not be opened as an image. Try a JPEG or PNG.');
  URL.revokeObjectURL(url);
  fileInput.value = ''; // so choosing the same file again still fires `change`
});

randomBtn.addEventListener('click', () =>
  openImage(
    async () => {
      // CATAAS: no key required. The JSON endpoint returns { url, ... }
      const res = await fetch('https://cataas.com/cat?json=true');
      if (!res.ok) throw new Error('CATAAS JSON failed');
      const data = await res.json();
      const url: string = data.url ?? 'https://cataas.com/cat';
      return url + (url.includes('?') ? '&' : '?') + 't=' + Date.now();
    },
    'Fetching a random cat…',
    'Could not fetch a random cat. Try again, or upload your own photo.',
  ),
);

function redraw() {
  if (!hasImage) return;
  const layers: OverlayLayers = {
    boxes: layerInputs.boxes.checked,
    regions: layerInputs.regions.checked,
    points: layerInputs.points.checked,
    unusedPoints: layerInputs.unusedPoints.checked,
  };
  // Marks are sized in screen pixels, so they stay legible when a phone shrinks the photo.
  const unit = canvas.width / (canvas.clientWidth || canvas.width);
  ctx.drawImage(srcCanvas, 0, 0);
  drawOverlay(ctx, shownCats, layers, unit);
}

function showCats(cats: DetectedCat[]) {
  shownCats = cats;
  layersEl.hidden = cats.length === 0;
  canvas.setAttribute(
    'aria-label',
    cats.length ? `Photo with ${cats.length} detected cat${cats.length === 1 ? '' : 's'} marked` : 'Selected photo',
  );
  redraw();
}

for (const input of Object.values(layerInputs)) input.addEventListener('change', redraw);
new ResizeObserver(redraw).observe(canvas);

async function analyze() {
  if (busy || !model || !hasImage) return;
  setBusy(true);
  showCats([]);
  resultsEl.replaceChildren();
  const wantedKeypoints = cfgKeypoints.checked;
  try {
    const cats = await findCats(model);
    showCats(cats);
    renderResults(resultsEl, cats);
    if (wantedKeypoints && !poseModel) {
      setStatus('warning', 'The body-pose model did not load, so another method was used for these results.');
    } else {
      setStatus('info', 'Analysis finished.');
    }
  } catch (err) {
    console.error('Analysis failed', err);
    setStatus('error', 'Something went wrong while analyzing this photo. Try again, or use another photo.');
  } finally {
    setBusy(false);
  }
}

/** Detect every cat in the photo and measure its whiteness and closeness. */
async function findCats(detector: cocoSsd.ObjectDetection): Promise<DetectedCat[]> {
  setStatus('loading', 'Looking for cats…');
  const predictions = await detector.detect(srcCanvas);

  const cats: DetectedCat[] = [];
  const config = readConfig();

  const found = predictions.filter((pred) => pred.class === 'cat' && pred.score >= 0.4);
  // Left to right, so the letters follow the photo.
  found.sort((a, b) => a.bbox[0] - b.bbox[0]);

  // Body keypoints first, for every cat, so we can spot cats that were given the same skeleton.
  const pose = cfgKeypoints.checked ? await ensurePoseModel() : null;
  const poses: (Keypoint[] | null)[] = [];
  const poseNotes: (string | undefined)[] = [];
  if (pose) {
    setStatus('loading', 'Finding body keypoints…');
    for (const pred of found) {
      try {
        poses.push((await detectBodyKeypoints(pose, srcCanvas, pred.bbox)).keypoints);
      } catch (err) {
        console.error('Body keypoints failed', err);
        poses.push(null);
      }
      poseNotes.push(undefined);
    }
    // Overlapping cats: the model can put two skeletons on one animal. Keep the more confident one.
    for (let i = 0; i < found.length; i++) {
      for (let j = i + 1; j < found.length; j++) {
        const a = poses[i];
        const b = poses[j];
        if (a && b && keypointSetsCoincide(a, b, found[i].bbox, found[j].bbox)) {
          const meanScore = (k: Keypoint[]) => k.reduce((m, p) => m + p.score, 0) / k.length;
          const loser = meanScore(a) >= meanScore(b) ? j : i;
          poseNotes[loser] = 'keypoints duplicate another cat\'s';
          poses[loser] = null;
        }
      }
    }
  }

  if (found.length) setStatus('loading', 'Measuring whiteness…');
  for (let i = 0; i < found.length; i++) {
    const pred = found[i];
    const [, y, w, h] = pred.bbox;
    const kps = poses[i] ?? undefined;
    const viaKeypoints = kps ? measureWithKeypoints(kps, pred.bbox, config) : null;
    const measured =
      viaKeypoints?.measurement ??
      (cfgLandmarks.checked && faceModels ? await measureWithLandmarks(faceModels, pred.bbox, config) : null) ??
      measureWithBox(pred.bbox, config);
    const area = w * h;
    // Where the cat meets the ground: lowest reliable paw when we have keypoints, else the box bottom.
    const bottomY = kps ? groundContactY(kps, pred.bbox) : y + h;

    cats.push({
      name: catName(i),
      colorIndex: i,
      box: pred.bbox,
      score: pred.score,
      ...measured,
      keypoints: kps,
      orientation: kps ? estimateOrientation(kps) : undefined,
      keypointReason: viaKeypoints?.reason ?? poseNotes[i],
      area,
      bottomY,
      closeness: 0, // filled below
    });
  }

  // Closeness heuristic: larger area + lower bottom (closer to bottom of frame often means closer)
  const maxArea = Math.max(...cats.map(c => c.area));
  const maxBottom = Math.max(...cats.map(c => c.bottomY));
  for (const cat of cats) {
    const areaNorm = cat.area / maxArea;
    const bottomNorm = cat.bottomY / maxBottom;
    cat.closeness = areaNorm * 0.6 + bottomNorm * 0.4;
  }

  return cats;
}

type Measurement = Pick<
  DetectedCat,
  'whiteness' | 'method' | 'fallbackReason' | 'rejected' | 'landmarks' | 'headPolygon' | 'confidence' | 'frontRegion' | 'region' | 'frontSide'
>;

/** Original method: score the (inset, weighted) cat bounding box. */
function measureWithBox(
  bbox: DetectedCat['box'],
  config: Partial<WhitenessConfig>,
  fallbackReason?: string,
  rejected?: CatLandmarks,
): Measurement {
  const region = computeSampleRegion(bbox, srcCanvas.width, srcCanvas.height, config);
  const imageData = srcCtx.getImageData(region.x, region.y, region.w, region.h);
  const { score, frontSide } = computeWhiteness(imageData, config);
  return { whiteness: score, method: 'box', fallbackReason, rejected, region, frontSide };
}

/**
 * Score the front of the cat — face, neck/throat, chest and front legs — built
 * from body keypoints. Returns a reason (so the caller can fall back) when the
 * keypoints can't support a region.
 */
function measureWithKeypoints(
  kps: Keypoint[],
  bbox: DetectedCat['box'],
  config: Partial<WhitenessConfig>,
): { measurement: Measurement | null; reason?: string } {
  const built = buildFrontRegion(kps, bbox);
  if (!built.ok) return { measurement: null, reason: built.reason };
  // Count only pixels inside the cat's box (grown a little: detector boxes often clip paws), within the image.
  const [bx, by, bw, bh] = bbox;
  const padX = bw * 0.05;
  const padY = bh * 0.05;
  const clipX = Math.max(0, bx - padX);
  const clipY = Math.max(0, by - padY);
  const clip = {
    x: clipX,
    y: clipY,
    w: Math.min(srcCanvas.width, bx + bw + padX) - clipX,
    h: Math.min(srcCanvas.height, by + bh + padY) - clipY,
  };
  const { rect, mask, count } = rasterizeFrontRegion(built.region, clip);
  if (count < MIN_REGION_PIXELS) return { measurement: null, reason: 'front region too small' };
  const imageData = srcCtx.getImageData(rect.x, rect.y, rect.w, rect.h);
  const { score } = computeMaskedWhiteness(imageData, mask, config);
  return {
    measurement: { whiteness: score, method: 'keypoints', frontRegion: built.region, region: rect, frontSide: 'none' },
  };
}

/**
 * Score only the head/neck polygon derived from face landmarks. Returns null
 * (so the caller falls back to the box method) if landmarks can't be found or
 * aren't trustworthy; the reason is attached to the fallback result.
 */
async function measureWithLandmarks(
  models: CatFaceModels,
  bbox: DetectedCat['box'],
  config: Partial<WhitenessConfig>,
): Promise<Measurement | null> {
  let rejected: CatLandmarks | undefined;
  const fallback = (reason: string) => measureWithBox(bbox, config, reason, rejected);
  let detection;
  try {
    detection = await detectCatLandmarks(models, srcCanvas, bbox);
  } catch (err) {
    console.error('Landmark detection failed', err);
    return fallback('landmark model error');
  }
  if (!detection) return fallback('no face found');

  const { landmarks, disagreement } = detection;
  rejected = landmarks;
  const assessment = assessLandmarks(landmarks, bbox, disagreement);
  if (import.meta.env.DEV) console.debug('landmarks', JSON.stringify(assessment));
  if (!assessment.ok) return fallback(assessment.reason ?? 'low confidence');

  const poly = headNeckPolygon(landmarks);
  if (!poly) return fallback('degenerate landmarks');
  // Only count pixels that are inside both the polygon and the cat's own box.
  const [bx, by, bw, bh] = bbox;
  const clipX = Math.max(0, bx);
  const clipY = Math.max(0, by);
  const clip = {
    x: clipX,
    y: clipY,
    w: Math.min(srcCanvas.width, bx + bw) - clipX,
    h: Math.min(srcCanvas.height, by + bh) - clipY,
  };
  const { rect, mask, count } = rasterizePolygon(poly, clip);
  if (count < MIN_REGION_PIXELS) return fallback('head/neck region too small');

  const imageData = srcCtx.getImageData(rect.x, rect.y, rect.w, rect.h);
  const { score } = computeMaskedWhiteness(imageData, mask, config);
  return {
    whiteness: score,
    method: 'landmarks',
    landmarks,
    headPolygon: poly,
    confidence: assessment.confidence,
    region: rect,
    frontSide: 'none',
  };
}

const MIN_REGION_PIXELS = 150;

analyzeBtn.addEventListener('click', analyze);
retryBtn.addEventListener('click', loadModel);

// The saved theme is applied by the inline script in index.html, before first paint.
themeSelect.value = document.documentElement.dataset.theme ?? 'system';
themeSelect.addEventListener('change', () => {
  const theme = themeSelect.value;
  if (theme === 'system') delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = theme;
  try {
    localStorage.setItem('theme', theme);
  } catch {
    // Storage can be blocked; the choice then lasts for this visit only.
  }
});

loadModel();
