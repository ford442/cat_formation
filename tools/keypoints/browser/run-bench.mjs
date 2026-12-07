#!/usr/bin/env node
/**
 * Drives tools/keypoints/browser/bench.html in headless Chromium (Playwright).
 *
 * Needs: `npm run dev`-style Vite server running (default http://127.0.0.1:5199),
 * `playwright` resolvable (global install is fine), and the outputs of
 * eval_ap10k.py (--python) so the browser can be compared with the reference.
 *
 *   node tools/keypoints/browser/run-bench.mjs parity \
 *       --python results/cat_int8.json --data path/to/ap10k-pose \
 *       --model path/to/rtmpose-m_ap10k_int8.onnx [--flip] [--provider wasm|webgpu] [--swiftshader]
 *       [--threads N --isolated] [--limit N] [--dump file.json]
 *   node tools/keypoints/browser/run-bench.mjs e2e  ...   (real coco-ssd boxes instead of GT boxes)
 *   node tools/keypoints/browser/run-bench.mjs face ...   (existing 9-point face model, for comparison)
 *
 * Tasks:
 *   parity  browser keypoints vs the Python reference and vs ground truth, plus latency
 *   e2e     coco-ssd detects the cats, RTMPose runs on *its* boxes (what the app does)
 *   face    acceptance rate + eye accuracy of the app's current face-landmark path
 */
import { createRequire } from 'node:module';
import { readFileSync, writeFileSync } from 'node:fs';
import { basename, join } from 'node:path';

const require = createRequire(import.meta.url);
const { chromium } = require('playwright');

const argv = process.argv.slice(2);
const task = argv[0] ?? 'parity';
const opt = (name, def) => {
  const i = argv.indexOf(`--${name}`);
  return i >= 0 ? (argv[i + 1]?.startsWith('--') || i + 1 >= argv.length ? true : argv[i + 1]) : def;
};
const url = opt('url', 'http://127.0.0.1:5199');
const pythonJson = opt('python');
const dataDir = opt('data');
const modelPath = opt('model');
const provider = opt('provider', 'wasm');
const flip = !!opt('flip', false);
const smoothing = opt('smoothing', 'low');
const timeN = Number(opt('time-n', 30));
const threads = opt('threads') === undefined ? undefined : Number(opt('threads'));
const isolated = !!opt('isolated', false); // serve with COOP/COEP so multithreaded WASM can be used
const dumpFile = opt('dump');

if (!pythonJson || !dataDir) {
  console.error('need --python <eval json> and --data <ap10k-pose dir>');
  process.exit(2);
}
const limit = opt('limit') === undefined ? Infinity : Number(opt('limit'));
const instances = JSON.parse(readFileSync(pythonJson, 'utf8')).instances.slice(0, limit);

const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const norm = (inst) => Math.max(inst.bbox[2], inst.bbox[3]);
const median = (a) => (a.length ? [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)] : NaN);
const pct = (a, p) => (a.length ? [...a].sort((x, y) => x - y)[Math.min(a.length - 1, Math.floor(p * a.length))] : NaN);

function pck(rows, getPred, t) {
  let ok = 0, tot = 0;
  for (const r of rows) {
    const pred = getPred(r);
    if (!pred) continue;
    for (let k = 0; k < 17; k++) {
      if (r.vis[k] > 0) {
        tot++;
        if (dist(pred[k], r.gt[k]) / norm(r) < t) ok++;
      }
    }
  }
  return { value: tot ? ok / tot : NaN, keypoints: tot };
}

function iou(a, b) {
  const x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]);
  const x2 = Math.min(a[0] + a[2], b[0] + b[2]), y2 = Math.min(a[1] + a[3], b[1] + b[3]);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  return inter / (a[2] * a[3] + b[2] * b[3] - inter);
}

// WebGPU: on a machine with a GPU just ask for the provider. In a GPU-less sandbox pass --swiftshader
// to get a software adapter (correctness only; its speed says nothing about real GPUs).
const gpuArgs = provider === 'webgpu' ? ['--enable-unsafe-webgpu', '--enable-features=Vulkan'] : [];
const softwareArgs = opt('swiftshader', false)
  ? ['--use-angle=swiftshader', '--use-webgpu-adapter=swiftshader', '--ignore-gpu-blocklist']
  : [];
const browser = await chromium.launch({ args: [...gpuArgs, ...softwareArgs] });
const page = await browser.newPage();
page.on('console', (m) => { if (['error', 'warning'].includes(m.type())) console.error(`[page ${m.type()}]`, m.text().slice(0, 300)); });
page.on('pageerror', (e) => console.error('[pageerror]', String(e).slice(0, 400)));

if (isolated) {
  await page.route(`${url}/**`, async (route) => {
    const resp = await route.fetch();
    await route.fulfill({
      response: resp,
      headers: { ...resp.headers(), 'cross-origin-opener-policy': 'same-origin', 'cross-origin-embedder-policy': 'require-corp' },
    });
  });
}
await page.route('**/__img/*', async (route) => {
  const name = decodeURIComponent(new URL(route.request().url()).pathname.split('/').pop());
  await route.fulfill({ path: join(dataDir, 'images', 'val', name), contentType: 'image/jpeg' });
});
if (modelPath) {
  await page.route('**/__model/model.onnx', (route) => route.fulfill({ path: modelPath, contentType: 'application/octet-stream' }));
}

await page.goto(`${url}/tools/keypoints/browser/bench.html`);
await page.waitForFunction(() => window.bench, null, { timeout: 60000 });
const call = (fn, ...args) => page.evaluate(([f, a]) => window.bench[f](...a), [fn, args]);

console.error('env:', JSON.stringify(await call('info')));
const out = { task, provider, flip, smoothing, threads: threads ?? 'default', isolated, modelFile: modelPath ? basename(modelPath) : 'bundled', env: await call('info') };

if (task === 'parity' || task === 'e2e') {
  const load = await call('loadPose', modelPath ? '/__model/model.onnx' : undefined, provider, threads);
  out.loadMs = Math.round(load.loadMs);
}

if (task === 'parity') {
  const rows = [];
  for (const inst of instances) {
    const r = await call('pose', inst.image, inst.bbox, flip, smoothing);
    rows.push({ ...inst, web: r.keypoints.map((p) => [p.x, p.y]), webScore: r.keypoints.map((p) => p.score), timing: r.timing });
  }
  // How far the browser result is from the Python reference (px / box side), per keypoint.
  const diffs = rows.flatMap((r) => r.web.map((p, k) => dist(p, r.pred[k]) / norm(r)));
  out.instances = rows.length;
  out.vs_python_reference = {
    median_diff_frac_of_box: median(diffs),
    p90: pct(diffs, 0.9),
    p99: pct(diffs, 0.99),
    max: Math.max(...diffs),
    keypoints_within_1px_frac: diffs.filter((d, i) => d * norm(rows[Math.floor(i / 17)]) < 1).length / diffs.length,
  };
  out.browser = { 'pck@0.05': pck(rows, (r) => r.web, 0.05), 'pck@0.10': pck(rows, (r) => r.web, 0.1) };
  out.python = { 'pck@0.05': pck(rows, (r) => r.pred, 0.05), 'pck@0.10': pck(rows, (r) => r.pred, 0.1) };
  // Steady-state latency on one mid-sized cat.
  const mid = [...instances].sort((a, b) => a.bbox[2] * a.bbox[3] - b.bbox[2] * b.bbox[3])[Math.floor(instances.length / 2)];
  out.latency_ms = await call('timePose', mid.image, mid.bbox, flip, timeN);
  if (dumpFile) writeFileSync(dumpFile, JSON.stringify(rows.map((r) => ({ id: r.id, bbox: r.bbox, gt: r.gt, vis: r.vis, py: r.pred, pyScore: r.score, web: r.web, webScore: r.webScore }))));
}

if (task === 'e2e') {
  await call('loadCoco');
  const byImage = new Map();
  for (const inst of instances) (byImage.get(inst.image) ?? byImage.set(inst.image, []).get(inst.image)).push(inst);
  const rows = [];
  let detOk = 0;
  for (const [image, group] of byImage) {
    const { preds } = await call('coco', image);
    const cats = preds.filter((p) => p.cls === 'cat' && p.score >= 0.4);
    for (const inst of group) {
      let best = null, bi = 0;
      for (const c of cats) { const v = iou(inst.bbox, c.bbox); if (v > bi) { bi = v; best = c; } }
      if (best && bi >= 0.5) {
        detOk++;
        const r = await call('pose', image, best.bbox, flip, smoothing);
        rows.push({ ...inst, web: r.keypoints.map((p) => [p.x, p.y]), detIou: bi });
      } else rows.push({ ...inst, web: null, detIou: bi });
    }
  }
  const matched = rows.filter((r) => r.web);
  out.cat_instances = instances.length;
  out.coco_ssd_recall_iou50 = detOk / instances.length;
  out.matched_median_iou = median(matched.map((r) => r.detIou));
  out.pose_on_coco_boxes = { 'pck@0.05': pck(matched, (r) => r.web, 0.05), 'pck@0.10': pck(matched, (r) => r.web, 0.1) };
  out.pose_on_gt_boxes_same_instances = { 'pck@0.05': pck(matched, (r) => r.pred, 0.05), 'pck@0.10': pck(matched, (r) => r.pred, 0.1) };
}

if (task === 'region') {
  const rows = [];
  for (const inst of instances) {
    const r = await call('regionStudy', inst.image, inst.bbox, inst.gt, inst.vis, inst.pred, inst.score);
    rows.push({ id: inst.id, ...r });
  }
  const ranks = (a) => {
    const idx = a.map((v, i) => [v, i]).sort((x, y) => x[0] - y[0]);
    const r = new Array(a.length);
    for (let i = 0; i < idx.length;) {
      let j = i;
      while (j + 1 < idx.length && idx[j + 1][0] === idx[i][0]) j++;
      for (let k = i; k <= j; k++) r[idx[k][1]] = (i + j) / 2 + 1;
      i = j + 1;
    }
    return r;
  };
  const pearson = (a, b) => {
    const n = a.length, ma = a.reduce((x, y) => x + y, 0) / n, mb = b.reduce((x, y) => x + y, 0) / n;
    let sab = 0, saa = 0, sbb = 0;
    for (let i = 0; i < n; i++) { sab += (a[i] - ma) * (b[i] - mb); saa += (a[i] - ma) ** 2; sbb += (b[i] - mb) ** 2; }
    return sab / Math.sqrt(saa * sbb);
  };
  const spearman = (a, b) => pearson(ranks(a), ranks(b));
  const both = rows.filter((r) => r.gt.ok && r.predSame.ok);
  const own = rows.filter((r) => r.gt.ok && r.predOwn.ok);
  const dW = both.map((r) => Math.abs(r.gt.w - r.predSame.w));
  out.instances = rows.length;
  out.region_buildable = { from_gt_keypoints: rows.filter((r) => r.gt.ok).length, from_pred_same_points: rows.filter((r) => r.predSame.ok).length, from_pred_own_reliability: rows.filter((r) => r.predOwn.ok).length };
  out.compared_n = both.length;
  out.region_iou_gt_vs_pred = { median: median(both.map((r) => r.iouGtPred)), p10: pct(both.map((r) => r.iouGtPred), 0.1) };
  out.whiteness_abs_diff_gt_vs_pred = { median: median(dW), p90: pct(dW, 0.9), max: Math.max(...dW), unit: 'whiteness score 0-1' };
  out.spearman_whiteness = {
    gt_keypoints_vs_pred_same_points: spearman(both.map((r) => r.gt.w), both.map((r) => r.predSame.w)),
    gt_keypoints_vs_pred_own_reliability: own.length > 2 ? spearman(own.map((r) => r.gt.w), own.map((r) => r.predOwn.w)) : null,
    n_own: own.length,
    gt_keypoints_vs_old_box_method: spearman(both.map((r) => r.gt.w), both.map((r) => r.wBox)),
  };
  out.whiteness_range_gt = { min: Math.min(...both.map((r) => r.gt.w)), max: Math.max(...both.map((r) => r.gt.w)) };
}

if (task === 'face') {
  await call('loadFace');
  const eyeHit = (pred, r, t) => {
    // AP-10K left/right are the animal's own sides; accept either assignment of the two eyes.
    if (!(r.vis[0] > 0 && r.vis[1] > 0)) return null;
    const a = dist(pred[0], r.gt[0]) + dist(pred[1], r.gt[1]);
    const b = dist(pred[0], r.gt[1]) + dist(pred[1], r.gt[0]);
    const g = a <= b ? [r.gt[0], r.gt[1]] : [r.gt[1], r.gt[0]]; // pair pred[i] with g[i]
    const [p0, p1] = pred;
    return [dist(p0, g[0]), dist(p1, g[1])].map((d) => d / norm(r) < t);
  };
  const rows = [];
  for (const inst of instances) {
    const f = await call('face', inst.image, inst.bbox);
    rows.push({ ...inst, face: f });
  }
  if (dumpFile) writeFileSync(dumpFile, JSON.stringify(rows.map((r) => ({ id: r.id, image: r.image, bbox: r.bbox, gt: r.gt, vis: r.vis, rtm: r.pred, face: r.face }))));
  const accepted = rows.filter((r) => r.face.ok);
  const reasons = {};
  for (const r of rows.filter((x) => !x.face.ok)) reasons[r.face.reason] = (reasons[r.face.reason] ?? 0) + 1;
  const eyeStat = (rs, getPred, t) => {
    let ok = 0, tot = 0;
    for (const r of rs) {
      const p = getPred(r);
      const h = p && eyeHit(p, r, t);
      if (h) { tot += 2; ok += h.filter(Boolean).length; }
    }
    return { value: tot ? ok / tot : NaN, eyes: tot };
  };
  out.instances = rows.length;
  out.face_model = {
    landmarks_found: rows.filter((r) => r.face.found).length,
    accepted_by_app_gate: accepted.length,
    acceptance_rate: accepted.length / rows.length,
    rejection_reasons: reasons,
    median_ms_per_cat: median(rows.map((r) => r.face.ms)),
  };
  const facePred = (r) => (r.face.landmarks ? [[r.face.landmarks[0].x, r.face.landmarks[0].y], [r.face.landmarks[1].x, r.face.landmarks[1].y]] : null);
  out.eye_pck_all_instances = { face_model_if_found: eyeStat(rows, facePred, 0.1), rtmpose_python_ref: eyeStat(rows, (r) => r.pred, 0.1) };
  out.eye_pck_accepted_only = { face_model: eyeStat(accepted, facePred, 0.1), rtmpose_python_ref: eyeStat(accepted, (r) => r.pred, 0.1) };
}

console.log(JSON.stringify(out, null, 2));
await browser.close();
