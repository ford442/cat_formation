import * as cocoSsd from '@tensorflow-models/coco-ssd';
import '@tensorflow/tfjs';
import {
  assessLandmarks,
  headNeckPolygon,
  rasterizePolygon,
  type CatLandmarks,
  type Point,
} from './headRegion';
import {
  detectCatLandmarks,
  loadCatFaceModels,
  type CatFaceModels,
  type Precision,
} from './catLandmarks';
import { detectBodyKeypoints, loadAnimalPose, type AnimalPoseModel } from './animalPose';
import {
  DEFAULT_FRONT_REGION,
  buildFrontRegion,
  estimateOrientation,
  groundContactY,
  keypointSetsCoincide,
  rasterizeFrontRegion,
  type FrontRegion,
  type Orientation,
} from './frontRegion';
import { KP, SKELETON, type Keypoint } from './keypoints';
import {
  computeMaskedWhiteness,
  computeSampleRegion,
  computeWhiteness,
  DEFAULT_CONFIG,
  type FrontSide,
  type Rect,
  type WhitenessConfig,
} from './whiteness';

/** How a cat's whiteness was measured. */
type Method = 'keypoints' | 'landmarks' | 'box';

type DetectedCat = {
  box: [number, number, number, number]; // x, y, w, h
  score: number;
  whiteness: number;
  method: Method;
  /** Why we fell back to the box method (only when method === 'box' and landmarks were attempted). */
  fallbackReason?: string;
  /** Landmarks we found but did not trust (drawn hollow red), when falling back. */
  rejected?: CatLandmarks;
  /** Face landmarks and head/neck polygon, when method === 'landmarks'. */
  landmarks?: CatLandmarks;
  headPolygon?: Point[];
  confidence?: number;
  /** Body keypoints (17, AP-10K) when the pose model ran, even if the region was rejected. */
  keypoints?: Keypoint[];
  /** Front region (face/neck/chest/front legs) built from them, when method === 'keypoints'. */
  frontRegion?: FrontRegion;
  orientation?: Orientation;
  /** Why the keypoint method wasn't used for this cat (when it was enabled). */
  keypointReason?: string;
  region: Rect; // sampled pixels, for the overlay
  frontSide: FrontSide;
  area: number;
  bottomY: number;
  closeness: number;
};

const canvas = document.getElementById('canvas') as HTMLCanvasElement;
const ctx = canvas.getContext('2d')!;
const fileInput = document.getElementById('fileInput') as HTMLInputElement;
const randomBtn = document.getElementById('randomBtn') as HTMLButtonElement;
const analyzeBtn = document.getElementById('analyzeBtn') as HTMLButtonElement;
const resultsEl = document.getElementById('results') as HTMLDivElement;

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
let currentImage: HTMLImageElement | null = null;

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
  try {
    resultsEl.textContent = 'Loading body-pose model (about 29 MB the first time)…';
    poseModel = await loadAnimalPose({
      onProgress: (f) => (resultsEl.textContent = `Loading body-pose model… ${(f * 100).toFixed(0)}% of the model file`),
    });
  } catch (err) {
    console.error('Body-pose model failed to load', err);
    cfgKeypoints.checked = false;
    cfgKeypoints.disabled = true;
    resultsEl.textContent = 'Body-pose model failed to load — using face landmarks / bounding boxes instead.';
  }
  return poseModel;
}

async function loadModel() {
  resultsEl.textContent = 'Loading models…';
  // The face models are an optional refinement: if they fail to load we keep
  // working with the bounding-box method.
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
  resultsEl.textContent =
    'Models ready' +
    (face ? '' : ' (face landmarks unavailable — using bounding boxes)') +
    '. Upload a photo or get a random cat image.';
  analyzeBtn.disabled = false;
}

function setImage(img: HTMLImageElement) {
  currentImage = img;
  const maxW = 1000;
  const scale = Math.min(1, maxW / img.width);
  canvas.width = srcCanvas.width = Math.round(img.width * scale);
  canvas.height = srcCanvas.height = Math.round(img.height * scale);
  srcCtx.drawImage(img, 0, 0, canvas.width, canvas.height);
  ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
  resultsEl.textContent = 'Image loaded. Click Analyze.';
}

fileInput.addEventListener('change', () => {
  const file = fileInput.files?.[0];
  if (!file) return;
  const img = new Image();
  img.onload = () => setImage(img);
  img.src = URL.createObjectURL(file);
});

randomBtn.addEventListener('click', async () => {
  randomBtn.disabled = true;
  resultsEl.textContent = 'Fetching random cat…';
  try {
    // CATAAS — no key required. JSON endpoint returns { url, ... }
    // Fallback: direct image URL if JSON fails.
    const jsonRes = await fetch('https://cataas.com/cat?json=true');
    if (!jsonRes.ok) throw new Error('CATAAS JSON failed');
    const data = await jsonRes.json();
    const imgUrl: string = data.url ?? 'https://cataas.com/cat';

    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      setImage(img);
      randomBtn.disabled = false;
    };
    img.onerror = () => {
      resultsEl.textContent = 'Failed to load image (CORS or network). Try upload instead.';
      randomBtn.disabled = false;
    };
    img.src = imgUrl + (imgUrl.includes('?') ? '&' : '?') + 't=' + Date.now();
  } catch (err) {
    console.error(err);
    resultsEl.textContent = 'Could not fetch random cat. Try again or upload your own.';
    randomBtn.disabled = false;
  }
});

async function analyze() {
  if (!model || !currentImage) {
    resultsEl.textContent = 'Load an image first.';
    return;
  }

  resultsEl.textContent = 'Detecting cats…';
  const predictions = await model.detect(srcCanvas);

  const cats: DetectedCat[] = [];
  const config = readConfig();

  const found = predictions.filter((pred) => pred.class === 'cat' && pred.score >= 0.4);

  // Body keypoints first, for every cat, so we can spot cats that were given the same skeleton.
  const pose = cfgKeypoints.checked ? await ensurePoseModel() : null;
  const poses: (Keypoint[] | null)[] = [];
  const poseNotes: (string | undefined)[] = [];
  if (pose) {
    resultsEl.textContent = 'Finding body keypoints…';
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

  if (cats.length < 2) {
    resultsEl.innerHTML = `Found ${cats.length} cat(s). Need at least 2 to test the formation theory.${
      cats.length ? '<br>' + methodSummary(cats) : ''
    }`;
    drawBoxes(cats);
    return;
  }

  // Closeness heuristic: larger area + lower bottom (closer to bottom of frame often means closer)
  const maxArea = Math.max(...cats.map(c => c.area));
  const maxBottom = Math.max(...cats.map(c => c.bottomY));
  for (const cat of cats) {
    const areaNorm = cat.area / maxArea;
    const bottomNorm = cat.bottomY / maxBottom;
    cat.closeness = areaNorm * 0.6 + bottomNorm * 0.4;
  }

  // Rank by whiteness (higher = more white) and by closeness (higher = closer)
  const byWhiteness = [...cats].sort((a, b) => b.whiteness - a.whiteness);
  const byCloseness = [...cats].sort((a, b) => b.closeness - a.closeness);

  // Count ranking agreement (how many positions match)
  let matches = 0;
  for (let i = 0; i < cats.length; i++) {
    if (byWhiteness[i] === byCloseness[i]) matches++;
  }
  const agreement = matches / cats.length;

  drawBoxes(cats, byWhiteness);

  const verdict = agreement >= 0.6 ? 'pass' : 'fail';
  const label = agreement >= 0.6 ? 'Supports theory' : 'Does not clearly support theory';

  resultsEl.innerHTML = `
    <strong class="${verdict}">${label}</strong> (${(agreement * 100).toFixed(0)}% rank agreement)<br>
    Detected ${cats.length} cats.<br>
    <small>Whiteness order (front→back): ${byWhiteness.map((c, i) => `#${i + 1} ${(c.whiteness * 100).toFixed(0)}%`).join(', ')}</small><br>
    <small>Closeness order: ${byCloseness.map((_, i) => `#${i + 1}`).join(', ')}</small><br>
    ${methodSummary(cats)}
  `;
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

function orientationText(o?: Orientation): string {
  if (!o) return '';
  // The body axis (rump → nose), not necessarily where the face looks: a seated cat can turn its head to the camera.
  const dir = o.pointsToward ? `body points ${o.pointsToward}` : o.headingDeg === null ? '' : 'body points toward/away from the camera';
  const seen = { face: 'face visible', back: 'seen from behind', side: 'side view' }[o.viewerSees];
  return [dir, seen].filter(Boolean).join(', ');
}

function methodSummary(cats: DetectedCat[]): string {
  const reliable = (c: DetectedCat) => c.keypoints?.filter((k) => k.score >= DEFAULT_FRONT_REGION.minScore).length ?? 0;
  const parts = cats.map((c, i) => {
    if (c.method === 'keypoints') {
      const p = c.frontRegion?.parts;
      const bits = [
        `${reliable(c)}/17 keypoints`,
        p ? `${p.frontLegs} front leg${p.frontLegs === 1 ? '' : 's'}` : '',
        orientationText(c.orientation),
      ].filter(Boolean);
      return `cat ${i + 1}: body keypoints (${bits.join(', ')})`;
    }
    const kpNote = c.keypointReason ? `keypoints: ${c.keypointReason}` : '';
    if (c.method === 'landmarks') {
      return `cat ${i + 1}: head/neck (conf ${((c.confidence ?? 0) * 100).toFixed(0)}%${kpNote ? '; ' + kpNote : ''})`;
    }
    const why = [kpNote, c.fallbackReason].filter(Boolean).join('; ');
    return `cat ${i + 1}: box${why ? ` (${why})` : ''}`;
  });
  const mixed = new Set(cats.map((c) => c.method)).size > 1;
  return `<small>Method — ${parts.join('; ')}${
    mixed ? '. <em>Mixed methods: scores are not directly comparable.</em>' : ''
  }</small>`;
}

function drawBoxes(cats: DetectedCat[], ordered?: DetectedCat[]) {
  if (!currentImage) return;
  ctx.drawImage(currentImage, 0, 0, canvas.width, canvas.height);

  cats.forEach((cat, idx) => {
    const [x, y, w, h] = cat.box;
    const rank = ordered ? ordered.indexOf(cat) + 1 : idx + 1;
    ctx.strokeStyle = rank === 1 ? '#7dcea0' : '#f4d03f';
    ctx.lineWidth = 3;
    ctx.strokeRect(x, y, w, h);

    if (cat.method === 'landmarks' && cat.headPolygon && cat.landmarks) {
      drawHeadRegion(cat.headPolygon, cat.landmarks);
    }
    if (cat.method === 'keypoints' && cat.frontRegion) drawFrontRegion(cat.frontRegion);
    if (cat.keypoints) drawKeypoints(cat.keypoints);
    if (cat.rejected) drawRejected(cat.rejected);
    // Box method: sampled region (dashed) + guessed front side (solid edge on that side)
    const r = cat.region;
    if (cat.method === 'box') {
      ctx.save();
      ctx.setLineDash([6, 4]);
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = 'rgba(255,255,255,0.85)';
      ctx.strokeRect(r.x, r.y, r.w, r.h);
      ctx.restore();
    }
    if (cat.frontSide !== 'none') {
      const fx = cat.frontSide === 'left' ? r.x : r.x + r.w;
      ctx.strokeStyle = '#5dade2';
      ctx.lineWidth = 4;
      ctx.beginPath();
      ctx.moveTo(fx, r.y);
      ctx.lineTo(fx, r.y + r.h);
      ctx.stroke();
    }
    ctx.strokeStyle = rank === 1 ? '#7dcea0' : '#f4d03f';
    ctx.lineWidth = 3;

    ctx.fillStyle = 'rgba(0,0,0,0.6)';
    ctx.fillRect(x, y - 22, 150, 20);
    ctx.fillStyle = '#fff';
    ctx.font = '14px system-ui';
    const arrow = cat.frontSide === 'left' ? ' ◀' : cat.frontSide === 'right' ? ' ▶' : '';
    ctx.fillText(`#${rank} w:${(cat.whiteness * 100).toFixed(0)}${arrow} ${cat.method === 'keypoints' ? '✦' : cat.method === 'landmarks' ? '◉' : '▭'}`, x + 4, y - 6);
  });
}

/** Translucent orange union of the front region's shapes (face, neck, chest, front legs). */
function drawFrontRegion(region: FrontRegion) {
  // Paint the shapes opaque on a scratch layer, then composite once, so overlaps don't double up.
  const layer = document.createElement('canvas');
  layer.width = canvas.width;
  layer.height = canvas.height;
  const g = layer.getContext('2d')!;
  g.fillStyle = g.strokeStyle = '#f5a623';
  g.lineCap = 'round';
  for (const c of region.capsules) {
    g.lineWidth = c.r * 2;
    g.beginPath();
    g.moveTo(c.a.x, c.a.y);
    g.lineTo(c.b.x, c.b.y);
    g.stroke();
  }
  for (const poly of region.polygons) {
    g.beginPath();
    poly.forEach((p, i) => (i === 0 ? g.moveTo(p.x, p.y) : g.lineTo(p.x, p.y)));
    g.closePath();
    g.fill();
  }
  ctx.save();
  ctx.globalAlpha = 0.32;
  ctx.drawImage(layer, 0, 0);
  ctx.restore();
}

/** Skeleton + keypoints. Dots: white = reliable (score ≥ threshold), hollow = ignored. */
function drawKeypoints(kps: Keypoint[]) {
  const min = DEFAULT_FRONT_REGION.minScore;
  ctx.save();
  ctx.lineWidth = 2;
  ctx.strokeStyle = 'rgba(255,255,255,0.75)';
  for (const [a, b] of SKELETON) {
    if (kps[a].score >= min && kps[b].score >= min) {
      ctx.beginPath();
      ctx.moveTo(kps[a].x, kps[a].y);
      ctx.lineTo(kps[b].x, kps[b].y);
      ctx.stroke();
    }
  }
  kps.forEach((p, i) => {
    const ok = p.score >= min;
    ctx.beginPath();
    ctx.arc(p.x, p.y, ok ? 4 : 3, 0, Math.PI * 2);
    if (ok) {
      // front-of-cat points (eyes, nose, neck, front limbs) in orange, the rest in white
      ctx.fillStyle = i <= KP.neck || (i >= KP.leftShoulder && i <= KP.rightFrontPaw) ? '#f5a623' : '#ffffff';
      ctx.fill();
      ctx.strokeStyle = '#000';
      ctx.lineWidth = 1;
    } else {
      ctx.strokeStyle = 'rgba(255,255,255,0.5)';
      ctx.lineWidth = 1.5;
    }
    ctx.stroke();
  });
  ctx.restore();
}

/** Hollow red dots: landmarks the model produced but we didn't trust. */
function drawRejected(lm: CatLandmarks) {
  ctx.save();
  ctx.strokeStyle = 'rgba(231,76,60,0.9)';
  ctx.lineWidth = 2;
  for (const p of lm) {
    ctx.beginPath();
    ctx.arc(p.x, p.y, 4, 0, Math.PI * 2);
    ctx.stroke();
  }
  ctx.restore();
}

const LANDMARK_COLORS = ['#58d68d', '#58d68d', '#ec7063', '#af7ac5', '#af7ac5', '#af7ac5', '#af7ac5', '#af7ac5', '#af7ac5'];

/** Translucent head/neck polygon plus the nine landmark points (eyes green, mouth red, ears purple). */
function drawHeadRegion(poly: Point[], lm: CatLandmarks) {
  ctx.save();
  ctx.beginPath();
  poly.forEach((p, i) => (i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
  ctx.closePath();
  ctx.fillStyle = 'rgba(93,173,226,0.28)';
  ctx.fill();
  ctx.strokeStyle = '#5dade2';
  ctx.lineWidth = 2;
  ctx.stroke();
  lm.forEach((p, i) => {
    ctx.beginPath();
    ctx.arc(p.x, p.y, 4, 0, Math.PI * 2);
    ctx.fillStyle = LANDMARK_COLORS[i];
    ctx.fill();
    ctx.strokeStyle = '#000';
    ctx.lineWidth = 1;
    ctx.stroke();
  });
  ctx.restore();
}

analyzeBtn.addEventListener('click', analyze);

loadModel();
