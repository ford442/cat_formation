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
type Method = 'landmarks' | 'box';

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

  for (const pred of predictions) {
    if (pred.class !== 'cat' || pred.score < 0.4) continue;

    const [, y, w, h] = pred.bbox;
    const measured =
      (cfgLandmarks.checked && faceModels ? await measureWithLandmarks(faceModels, pred.bbox, config) : null) ??
      measureWithBox(pred.bbox, config);
    const area = w * h;
    const bottomY = y + h;

    cats.push({
      box: pred.bbox,
      score: pred.score,
      ...measured,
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
  'whiteness' | 'method' | 'fallbackReason' | 'rejected' | 'landmarks' | 'headPolygon' | 'confidence' | 'region' | 'frontSide'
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

function methodSummary(cats: DetectedCat[]): string {
  const parts = cats.map((c, i) => {
    if (c.method === 'landmarks') {
      return `cat ${i + 1}: head/neck (conf ${((c.confidence ?? 0) * 100).toFixed(0)}%)`;
    }
    return `cat ${i + 1}: box${c.fallbackReason ? ` (${c.fallbackReason})` : ''}`;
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
    ctx.fillText(`#${rank} w:${(cat.whiteness * 100).toFixed(0)}${arrow} ${cat.method === 'landmarks' ? '◉' : '▭'}`, x + 4, y - 6);
  });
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
