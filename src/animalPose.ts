/**
 * Browser side of the RTMPose-m AP-10K body-keypoint pipeline: onnxruntime-web
 * session + canvas cropping around the pure maths in `keypoints.ts`.
 *
 * Everything heavy is loaded lazily (the ORT runtime is ~15 MB of WASM and the
 * model ~14 MB), so the app only pays for it when keypoints are requested.
 *
 * The app only ever loads the plain WASM (CPU, SIMD) runtime. WebGPU is
 * deliberately NOT imported here: ORT-web's WebGPU builds are 29–30 MB each, and
 * Vite would ship them in every deploy even if nobody used them. To try WebGPU,
 * import and configure the runtime yourself and pass it as `runtime` (the
 * benchmark harness in tools/keypoints/browser does exactly that).
 *
 * Multithreaded WASM needs cross-origin isolation (COOP/COEP headers), which
 * this app doesn't set (it pulls models from CDNs), so ORT runs single-threaded
 * here unless the page is isolated.
 */

import type * as OrtNs from 'onnxruntime-web';
import {
  INPUT_SIZE,
  KEYPOINT_COUNT,
  SIMCC_BINS,
  cropTransform,
  cropWindow,
  keypointsFromSimcc,
  mergeFlipped,
  packInput,
  type CropWindow,
  type Keypoint,
} from './keypoints';
import type { Box } from './whiteness';

export type PoseProvider = 'wasm' | 'webgpu';

/** An onnxruntime-web namespace whose `env.wasm.wasmPaths` (and anything else) is already configured. */
export type OrtRuntime = typeof OrtNs;

export type AnimalPoseModel = {
  ort: typeof OrtNs;
  session: OrtNs.InferenceSession;
  provider: PoseProvider;
  inputName: string;
  /** Reused crop canvas, so each call doesn't allocate one. */
  cropCanvas: HTMLCanvasElement;
  cropCtx: CanvasRenderingContext2D;
  /** Where the model file came from, for display. */
  modelUrl: string;
};

export type LoadOptions = {
  /** Execution provider to ask the runtime for. 'webgpu' only works if `runtime` is a WebGPU build. */
  provider?: PoseProvider;
  /** Bring your own configured ORT runtime. Default: the lazily-loaded plain WASM build. */
  runtime?: OrtRuntime;
  /** Defaults to the bundled int8 model. */
  modelUrl?: string;
  /** Called with 0–1 while the model file downloads. */
  onProgress?: (fraction: number) => void;
  /**
   * WASM threads (including the main one). Only effective when the page is
   * cross-origin isolated; otherwise ORT runs single-threaded whatever this says.
   * Omit to let ORT decide.
   */
  threads?: number;
};

/** The int8 (QDQ, percentile-calibrated) model bundled in `public/models/`. */
export const DEFAULT_MODEL_URL = `${import.meta.env.BASE_URL}models/rtmpose_ap10k/rtmpose-m_ap10k_int8.onnx`;

async function loadWasmOrt(): Promise<OrtRuntime> {
  // Vite turns the `?url` imports into hashed asset URLs; ORT is told where to find its runtime.
  const [ort, wasm, mjs] = await Promise.all([
    import('onnxruntime-web/wasm'),
    import('onnxruntime-web/ort-wasm-simd-threaded.wasm?url'),
    import('onnxruntime-web/ort-wasm-simd-threaded.mjs?url'),
  ]);
  ort.env.wasm.wasmPaths = { wasm: wasm.default, mjs: mjs.default };
  return ort;
}

async function fetchModel(url: string, onProgress?: (f: number) => void): Promise<Uint8Array> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`model fetch failed: ${res.status} ${url}`);
  const total = Number(res.headers.get('content-length')) || 0;
  if (!res.body || !onProgress || !total) return new Uint8Array(await res.arrayBuffer());
  const reader = res.body.getReader();
  const chunks: Uint8Array[] = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    onProgress(Math.min(1, got / total));
  }
  const all = new Uint8Array(got);
  let o = 0;
  for (const c of chunks) {
    all.set(c, o);
    o += c.length;
  }
  return all;
}

/** Load ORT + the model and run one dummy pass so the first real call isn't slow. */
export async function loadAnimalPose(opts: LoadOptions = {}): Promise<AnimalPoseModel> {
  const provider = opts.provider ?? 'wasm';
  const modelUrl = opts.modelUrl ?? DEFAULT_MODEL_URL;
  const [ort, bytes] = await Promise.all([opts.runtime ?? loadWasmOrt(), fetchModel(modelUrl, opts.onProgress)]);
  if (opts.threads !== undefined) ort.env.wasm.numThreads = opts.threads;
  const session = await ort.InferenceSession.create(bytes, {
    executionProviders: [provider],
    graphOptimizationLevel: 'all',
  });
  const cropCanvas = document.createElement('canvas');
  cropCanvas.width = cropCanvas.height = INPUT_SIZE;
  const cropCtx = cropCanvas.getContext('2d', { willReadFrequently: true })!;
  const model: AnimalPoseModel = { ort, session, provider, inputName: session.inputNames[0], cropCanvas, cropCtx, modelUrl };
  const warm = new ort.Tensor('float32', new Float32Array(3 * INPUT_SIZE * INPUT_SIZE), [1, 3, INPUT_SIZE, INPUT_SIZE]);
  await session.run({ [model.inputName]: warm });
  return model;
}

export type PoseResult = {
  /** 17 keypoints in source-image pixels. `score <= 0` means the model found nothing for that point. */
  keypoints: Keypoint[];
  /** The square window of the image that was cropped for the network. */
  window: CropWindow;
  timing: { cropMs: number; inferMs: number; decodeMs: number };
};

export type PoseOptions = {
  /**
   * Flip-test: also run the mirrored crop and average. mmpose's published
   * numbers use it; here it doubled latency for ~+1.4 points PCK@0.10 on cats
   * (within noise), so it is off by default.
   */
  flip?: boolean;
  /** Canvas resampling quality for the crop (affects parity with OpenCV a little). */
  smoothing?: ImageSmoothingQuality | 'off';
};

/** Draw the padded square window of `box` into the 256×256 crop canvas. */
function drawCrop(model: AnimalPoseModel, source: CanvasImageSource, win: CropWindow, smoothing: PoseOptions['smoothing']) {
  const { cropCtx: g } = model;
  g.setTransform(1, 0, 0, 1, 0, 0);
  g.fillStyle = '#000';
  g.fillRect(0, 0, INPUT_SIZE, INPUT_SIZE);
  if (smoothing === 'off') g.imageSmoothingEnabled = false;
  else {
    g.imageSmoothingEnabled = true;
    g.imageSmoothingQuality = smoothing ?? 'low';
  }
  g.setTransform(...cropTransform(win));
  g.drawImage(source, 0, 0);
  g.setTransform(1, 0, 0, 1, 0, 0);
}

/**
 * Body keypoints for one cat. `source` must be the clean image (no overlays),
 * `box` the cat's [x, y, w, h] in that image's pixels (e.g. from coco-ssd).
 */
export async function detectBodyKeypoints(
  model: AnimalPoseModel,
  source: CanvasImageSource,
  box: Box,
  opts: PoseOptions = {},
): Promise<PoseResult> {
  const t0 = performance.now();
  const win = cropWindow(box);
  drawCrop(model, source, win, opts.smoothing);
  const rgba = model.cropCtx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE).data;

  const n = opts.flip ? 2 : 1;
  const plane = 3 * INPUT_SIZE * INPUT_SIZE;
  const input = new Float32Array(n * plane);
  packInput(rgba, input, 0, false);
  if (opts.flip) packInput(rgba, input, plane, true);
  const t1 = performance.now();

  const { ort, session } = model;
  const out = await session.run({ [model.inputName]: new ort.Tensor('float32', input, [n, 3, INPUT_SIZE, INPUT_SIZE]) });
  const sx = out.simcc_x.data as Float32Array;
  const sy = out.simcc_y.data as Float32Array;
  const t2 = performance.now();

  const stride = KEYPOINT_COUNT * SIMCC_BINS;
  const x0 = sx.slice(0, stride);
  const y0 = sy.slice(0, stride);
  if (opts.flip) mergeFlipped(x0, y0, sx.subarray(stride, 2 * stride), sy.subarray(stride, 2 * stride));
  const keypoints = keypointsFromSimcc(x0, y0, win);
  const t3 = performance.now();

  return { keypoints, window: win, timing: { cropMs: t1 - t0, inferMs: t2 - t1, decodeMs: t3 - t2 } };
}

export async function disposeAnimalPose(model: AnimalPoseModel): Promise<void> {
  await model.session.release();
}
