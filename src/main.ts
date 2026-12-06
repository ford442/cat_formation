import * as cocoSsd from '@tensorflow-models/coco-ssd';
import '@tensorflow/tfjs';
import { computeWhiteness, type WhitenessOptions } from './whiteness';

const whitenessOptions: WhitenessOptions = {};

type DetectedCat = {
  box: [number, number, number, number]; // x, y, w, h
  score: number;
  whiteness: number;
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

let model: cocoSsd.ObjectDetection | null = null;
let currentImage: HTMLImageElement | null = null;

async function loadModel() {
  resultsEl.textContent = 'Loading model…';
  model = await cocoSsd.load();
  resultsEl.textContent = 'Model ready. Upload a photo or get a random cat image.';
  analyzeBtn.disabled = false;
}

function setImage(img: HTMLImageElement) {
  currentImage = img;
  const maxW = 1000;
  const scale = Math.min(1, maxW / img.width);
  canvas.width = Math.round(img.width * scale);
  canvas.height = Math.round(img.height * scale);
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
  ctx.drawImage(currentImage, 0, 0, canvas.width, canvas.height);
  const predictions = await model.detect(canvas);

  const cats: DetectedCat[] = [];

  for (const pred of predictions) {
    if (pred.class !== 'cat' || pred.score < 0.4) continue;

    const [x, y, w, h] = pred.bbox;
    const sx = Math.max(0, Math.floor(x));
    const sy = Math.max(0, Math.floor(y));
    const sw = Math.min(canvas.width, Math.ceil(x + w)) - sx;
    const sh = Math.min(canvas.height, Math.ceil(y + h)) - sy;
    if (sw <= 0 || sh <= 0) continue;

    const imageData = ctx.getImageData(sx, sy, sw, sh);
    const whiteness = computeWhiteness(imageData, whitenessOptions);
    const area = w * h;
    const bottomY = y + h;

    cats.push({
      box: pred.bbox,
      score: pred.score,
      whiteness,
      area,
      bottomY,
      closeness: 0, // filled below
    });
  }

  if (cats.length < 2) {
    resultsEl.innerHTML = `Found ${cats.length} cat(s). Need at least 2 to test the formation theory.`;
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
    <small>Closeness order: ${byCloseness.map((c, i) => `#${i + 1}`).join(', ')}</small>
  `;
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

    ctx.fillStyle = 'rgba(0,0,0,0.6)';
    ctx.fillRect(x, y - 22, 120, 20);
    ctx.fillStyle = '#fff';
    ctx.font = '14px system-ui';
    ctx.fillText(`#${rank} w:${(cat.whiteness * 100).toFixed(0)}`, x + 4, y - 6);
  });
}

analyzeBtn.addEventListener('click', analyze);

loadModel();
