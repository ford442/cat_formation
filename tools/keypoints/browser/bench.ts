/**
 * In-browser half of the keypoint benchmark. Exposes `window.bench`, which the
 * Playwright driver (run-bench.mjs) calls. Uses the app's real modules so what
 * is measured is what ships:
 *   - src/animalPose.ts      RTMPose-m via onnxruntime-web
 *   - src/catLandmarks.ts    the existing 9-point cat-face model (for comparison)
 *   - coco-ssd               the app's cat detector
 */
import * as cocoSsd from '@tensorflow-models/coco-ssd';
import '@tensorflow/tfjs';
import * as tf from '@tensorflow/tfjs';
import { detectBodyKeypoints, loadAnimalPose, type AnimalPoseModel, type PoseProvider } from '../../../src/animalPose';
import { assessLandmarks } from '../../../src/headRegion';
import { buildFrontRegion, inFrontRegion, rasterizeFrontRegion } from '../../../src/frontRegion';
import { computeMaskedWhiteness, computeSampleRegion, computeWhiteness } from '../../../src/whiteness';
import { detectCatLandmarks, loadCatFaceModels, type CatFaceModels } from '../../../src/catLandmarks';

type Box = [number, number, number, number];

let pose: AnimalPoseModel | null = null;
let face: CatFaceModels | null = null;
let coco: cocoSsd.ObjectDetection | null = null;
const images = new Map<string, HTMLCanvasElement>();

/** Image at natural size drawn onto a canvas (same pixels the Python reference sees). */
async function getImage(name: string): Promise<HTMLCanvasElement> {
  const hit = images.get(name);
  if (hit) return hit;
  const img = new Image();
  img.src = `/__img/${name}`;
  await img.decode();
  const c = document.createElement('canvas');
  c.width = img.naturalWidth;
  c.height = img.naturalHeight;
  c.getContext('2d', { willReadFrequently: true })!.drawImage(img, 0, 0);
  images.set(name, c);
  return c;
}

const bench = {
  info() {
    return {
      crossOriginIsolated,
      hardwareConcurrency: navigator.hardwareConcurrency,
      hasWebGPU: !!(navigator as any).gpu,
      userAgent: navigator.userAgent,
      tfBackend: tf.getBackend(),
    };
  },

  async loadPose(modelUrl: string, provider: PoseProvider = 'wasm', threads?: number) {
    const t = performance.now();
    let runtime;
    if (provider === 'webgpu') {
      // ORT-web 1.31's `/webgpu` entry loads the *asyncify* runtime (~29 MB). Kept out of the app on purpose.
      const [ort, wasm, mjs] = await Promise.all([
        import('onnxruntime-web/webgpu'),
        import('onnxruntime-web/ort-wasm-simd-threaded.asyncify.wasm?url'),
        import('onnxruntime-web/ort-wasm-simd-threaded.asyncify.mjs?url'),
      ]);
      ort.env.wasm.wasmPaths = { wasm: wasm.default, mjs: mjs.default };
      runtime = ort;
    }
    pose = await loadAnimalPose({ modelUrl, provider, threads, runtime });
    return { loadMs: performance.now() - t, provider, modelUrl };
  },

  async pose(image: string, box: Box, flip: boolean, smoothing: 'low' | 'medium' | 'high' | 'off') {
    const src = await getImage(image);
    const t = performance.now();
    const r = await detectBodyKeypoints(pose!, src, box, { flip, smoothing });
    return { keypoints: r.keypoints, timing: r.timing, totalMs: performance.now() - t };
  },

  /** Time `n` back-to-back runs on one crop (steady state, after warm-up). */
  async timePose(image: string, box: Box, flip: boolean, n: number) {
    const src = await getImage(image);
    for (let i = 0; i < 3; i++) await detectBodyKeypoints(pose!, src, box, { flip });
    const ms: number[] = [];
    const infer: number[] = [];
    for (let i = 0; i < n; i++) {
      const t = performance.now();
      const r = await detectBodyKeypoints(pose!, src, box, { flip });
      ms.push(performance.now() - t);
      infer.push(r.timing.inferMs);
    }
    ms.sort((a, b) => a - b);
    infer.sort((a, b) => a - b);
    const q = (a: number[], p: number) => a[Math.min(a.length - 1, Math.floor(p * a.length))];
    return { n, totalMedian: q(ms, 0.5), totalP90: q(ms, 0.9), inferMedian: q(infer, 0.5) };
  },

  /**
   * How much does keypoint error move the front region and its whiteness?
   * Regions from (a) ground-truth keypoints, (b) predictions restricted to the
   * same labelled points (isolates localisation error), (c) predictions with
   * their own reliability filter (what the app does), vs (d) the old box method.
   */
  async regionStudy(image: string, bbox: Box, gt: number[][], vis: number[], pred: number[][], score: number[]) {
    const src = await getImage(image);
    const g = src.getContext('2d', { willReadFrequently: true })!;
    const mk = (pts: number[][], sc: number[]) => pts.map((p, i) => ({ x: p[0], y: p[1], score: sc[i] }));
    const labelled = vis.map((v) => (v > 0 ? 1 : 0));
    const [bx, by, bw, bh] = bbox;
    const x0 = Math.max(0, bx - bw * 0.05), y0 = Math.max(0, by - bh * 0.05);
    const clip = { x: x0, y: y0, w: Math.min(src.width, bx + bw * 1.05) - x0, h: Math.min(src.height, by + bh * 1.05) - y0 };
    const measure = (kps: ReturnType<typeof mk>) => {
      const b = buildFrontRegion(kps, bbox);
      if (!b.ok) return { ok: false as const, reason: b.reason };
      const r = rasterizeFrontRegion(b.region, clip);
      if (r.count < 150) return { ok: false as const, reason: 'too small' };
      const w = computeMaskedWhiteness(g.getImageData(r.rect.x, r.rect.y, r.rect.w, r.rect.h), r.mask, {}).score;
      return { ok: true as const, w, region: b.region, count: r.count };
    };
    const a = measure(mk(gt, labelled));
    const b = measure(mk(pred, labelled));
    const c = measure(mk(pred, score));
    let iouGtPred: number | null = null;
    if (a.ok && b.ok) {
      let inter = 0, uni = 0;
      for (let y = Math.floor(clip.y); y < Math.ceil(clip.y + clip.h); y++)
        for (let x = Math.floor(clip.x); x < Math.ceil(clip.x + clip.w); x++) {
          const ia = inFrontRegion(x + 0.5, y + 0.5, a.region), ib = inFrontRegion(x + 0.5, y + 0.5, b.region);
          if (ia && ib) inter++;
          if (ia || ib) uni++;
        }
      iouGtPred = uni ? inter / uni : null;
    }
    const sr = computeSampleRegion(bbox, src.width, src.height, {});
    const wBox = computeWhiteness(g.getImageData(sr.x, sr.y, sr.w, sr.h), {}).score;
    const strip = (m: typeof a) => (m.ok ? { ok: true, w: m.w, count: m.count } : { ok: false, reason: m.reason });
    return { gt: strip(a), predSame: strip(b), predOwn: strip(c), iouGtPred, wBox };
  },

  async loadFace() {
    const t = performance.now();
    face = await loadCatFaceModels('uint8');
    return { loadMs: performance.now() - t };
  },

  /** The existing face-landmark path, gated exactly as main.ts does. */
  async face(image: string, box: Box) {
    const src = await getImage(image);
    const t = performance.now();
    const det = await detectCatLandmarks(face!, src, box);
    const ms = performance.now() - t;
    if (!det) return { found: false, ok: false, reason: 'no face found', ms };
    const a = assessLandmarks(det.landmarks, box, det.disagreement);
    return { found: true, ok: a.ok, reason: a.reason, confidence: a.confidence, landmarks: det.landmarks, ms };
  },

  async loadCoco() {
    const t = performance.now();
    coco = await cocoSsd.load();
    return { loadMs: performance.now() - t };
  },

  async coco(image: string) {
    const src = await getImage(image);
    const t = performance.now();
    const preds = await coco!.detect(src);
    return { ms: performance.now() - t, preds: preds.map((p) => ({ cls: p.class, score: p.score, bbox: p.bbox })) };
  },
};

(window as any).bench = bench;
document.getElementById('log')!.textContent = 'bench ready';
