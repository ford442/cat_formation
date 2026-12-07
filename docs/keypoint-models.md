# Body keypoints in the browser — model investigation

**Question:** can a real animal-pose model run in the browser and give body keypoints (neck, limbs…), so we
can find the *front* of each cat — face, neck/throat, chest, front legs — instead of guessing from a box?

**Answer:** yes. RTMPose-m trained on AP-10K runs in the browser through onnxruntime-web (WASM) and is wired
into the app as an opt-in method. On held-out cat photos it localises 88% of labelled keypoints within 10% of the
cat's size. It costs ≈29 MB on first use and ≈170 ms per cat on one CPU thread. What it cannot tell us is whether
front-region whiteness predicts depth order — nothing here has ground truth for that (see [Not verified](#not-verified)).

## Status against the original checklist

- [x] **Best source model and export format** — RTMPose-m (AP-10K), the official ONNX export, quantised to int8 and run
  with onnxruntime-web. DeepLabCut SuperAnimal-Quadruped and the TFLite/LiteRT route are assessed under
  [Candidates](#candidates).
- [x] **Minimal conversion / loading path** — no conversion was needed for the model itself (OpenMMLab ships ONNX); the
  only conversions are an opset 11→13 upgrade and int8 quantisation (`tools/keypoints/quantize.py`).
- [x] **Speed and accuracy on cat photos** — measured on held-out AP-10K cats (annotated, so a real number is possible)
  rather than on random web photos, which have no ground truth. The one thing run on unannotated photos is the app
  smoke test.
- [x] **Keypoint-based front-region extraction** — integrated, opt-in, falling back per cat.
- [x] **Document** conversion steps, sizes and expected browser performance — this file.

## Contents

1. [Candidates](#candidates)
2. [How the winner was evaluated](#how-the-winner-was-evaluated)
3. [Accuracy](#accuracy)
4. [Size and speed in the browser](#size-and-speed-in-the-browser)
5. [What the keypoints change for the theory test](#what-the-keypoints-change-for-the-theory-test)
6. [Integration](#integration)
7. [Not verified](#not-verified)
8. [Licensing](#licensing)
9. [Reproducing](#reproducing)

## Candidates

| Candidate | Verdict |
| --- | --- |
| **RTMPose-m, AP-10K** (OpenMMLab ONNX → int8 → onnxruntime-web WASM) | **Chosen.** Ships as a ready ONNX file, 17 points, permissive-looking code licence, runs in the browser today. |
| SuperAnimal-Quadruped (DeepLabCut) | Exports to ONNX and runs in onnxruntime-web, so it is *feasible*. Not chosen: academic/non-commercial licence, not more accurate on cats where the label sets overlap, and its extra points (throat, back, belly) are noisy on cats in my eyeball check. See below. |
| RTMPose via TFLite / LiteRT.js / TF.js | Works, and gives the same accuracy, but is not better for this app. A prebuilt fp16 `.tflite` of this same model exists, and converting the ONNX to TFLite or TF.js also works. On one thread LiteRT.js fp16 is only as fast as the shipped int8 ORT-web model for twice the model download, and int8 TFLite gave wrong output in LiteRT.js 2.6.0. See below. |
| MoveNet, PoseNet, BlazePose (TF.js) | Human-only models, dismissed as the issue says. Not tested. |

### RTMPose-m (AP-10K), the one used

OpenMMLab publishes it as an ONNX deploy bundle (opset 11, 50.7 MB zip, 54.5 MB fp32 model): input `[B,3,256,256]`,
outputs `simcc_x` / `simcc_y` of `[B,17,512]`. onnxruntime-web runs it unchanged, so there is **no conversion step
for the model itself**. The two things done to it are an opset 11 → 13 upgrade (bit-identical outputs; needed so
per-channel int8 is legal) and static int8 quantisation with percentile calibration on AP-10K *train* crops, which
brings it to 14.0 MB. Numbers for everything below are in the following sections.

### SuperAnimal-Quadruped (DeepLabCut)

Investigated by exporting it myself, in a separate experiment from the evaluation of RTMPose-m above.

- **Weights:** `mwmathis/DeepLabCutModelZoo-SuperAnimal-Quadruped` on Hugging Face has RTMPose-s (24.4 MB),
  RTMPose-m (58.0 MB), RTMPose-x (204 MB), HRNet and ResNet variants. The checkpoint is a plain state dict with no
  embedded config, so the network is rebuilt from the configs inside the `deeplabcut` 3.0.3 package
  (`tools/keypoints/dlc/build_model.py`; for RTMPose-m the package ships no SuperAnimal config, so the generic
  `rtmpose_m` template is used. It loads with `strict=True` and the accuracy confirms the preprocessing, but I found
  no official statement that it is the intended config).
- **Same recipe as the app's model.** Top-down, 256×256 crop, ImageNet mean/std, SimCC output
  (`simcc_x`, `simcc_y`, `[B,39,512]`), argmax/2 decode. `src/keypoints.ts` would work unchanged apart from the
  keypoint count, and DLC's own detector isn't needed (the pose net only sees the crop; scaling the box to 0.85× or 1.3×,
  or shifting it 10%, left the clear-point PCK@0.10 at 0.91–0.96).
- **39 keypoints**, including what AP-10K lacks: `neck_base`, `neck_end`, `throat_base`, `throat_end`, `back_base`,
  `back_middle`, `back_end`, `belly_bottom`, `body_middle_left/right`, jaw, mouth corners and ears. (Four antler points
  are meaningless for cats; the model still emits them.)
- **Export:** `tools/keypoints/dlc/export_onnx.py` (PyTorch 2.15 CPU, opset 17 TorchScript exporter or opset 18
  `torch.export`; both pass `onnx.checker`). Sizes: **s 24.3 MB, m 57.8 MB** fp32. Only ordinary ops
  (Conv, MatMul, Sigmoid·Mul for SiLU, …). onnxruntime-web 1.31.1 (WASM, Node, 1 thread) reproduces PyTorch
  to ≤ 9e-6 in the logits with 100% argmax agreement. A plain `quantize_dynamic` int8 is **not** drop-in: s lost 5
  points of PCK (0.95 → 0.90) and m collapsed (0.97 → 0.39). That is a naive attempt (no calibration, no op
  exclusions), not a verdict on int8.
- **Speed** (Node, WASM, 1 thread, shared noisy host, median): s ≈ 105–112 ms, m ≈ 290–300 ms, against ≈ 146 ms for the
  app's int8 RTMPose-m under the same conditions. Not measured in a real browser.
- **Accuracy on the 42 held-out AP-10K cats**, same boxes and same crops as the table in [Accuracy](#accuracy)
  (clear = both models label the same landmark: eyes, nose, tail root, four paws):

  | Model | clear 8: PCK@0.10 | shoulder/elbow/hip/knee mapped to `thai`/`knee`: PCK@0.10 |
  | --- | --- | --- |
  | DLC rtmpose_s | 0.95 | 0.62 |
  | DLC rtmpose_m | 0.97 | 0.63 |
  | app RTMPose-m int8 | 0.94 | 0.82 |

  The second column rests on **my guess** that DLC's `front_*_thai` / `*_knee` correspond to AP-10K's shoulder / elbow
  (and hips/knees), so it says little about DLC. AP-10K's `neck` is nearest to DLC's `throat_base` (median error 0.055 of
  the box), not `neck_base` (0.28–0.30). **Caveat:** AP-10K is in SuperAnimal's training data and I could not tell
  whether these val images were, so the DLC numbers may be optimistic.
- **The extra points** (throat, back, belly, ears) have no cat ground truth here, so I only looked at them
  ([figure](#figure-dlc)). On cats the eyes, nose and jaw are fine, but limb and back points scatter and the confidence
  does not separate good from bad well (median score ≈ 0.5). That is my look at eight images, not a measurement.

<a id="figure-dlc"></a>
![Ground truth, DLC rtmpose_s, DLC rtmpose_m and the app's model on three held-out cats](img/dlc-superanimal-vs-rtmpose.jpg)

*Three cats (the first three rows of the eight-cat sheet): AP-10K ground truth (white), DLC rtmpose_s and rtmpose_m
(colour = body part, hollow = score < 0.3), the app's RTMPose-m int8 (green).*

**Bottom line:** the main thing SuperAnimal-Quadruped would add is a throat/chest/back, which is what the region
heuristic lacks. But the licence (below) rules it out for anything commercial, and I have no evidence its extra points
are good enough on cats to beat the heuristic. If that licence is acceptable, rtmpose_s fp32 (24 MB) is the place to
start, and it would need its own evaluation on cats with extra-point labels.

### TFLite / LiteRT.js / TF.js (same model, other runtimes)

The issue suggested these routes, so the same RTMPose-m was tried through each. A delegate agent did the conversions
and browser runs in a scratch directory; I re-checked its headline numbers against its raw result files (PCK JSON,
per-run latency JSONL) and the Hugging Face API, but did **not** re-run the conversions myself. Same 42 held-out
cats, same boxes, same evaluation script (`eval_ap10k.py` with a TFLite model class swapped in); browser runs are
headless Chromium on the same kind of 4-core VM as the benchmark below, one crop, median of 30, timing the model run
plus reading both outputs (crop and decode excluded, as in my ORT-web `inferMs`).

- **A prebuilt LiteRT export exists:** [`litert-community/RTMPose-Animal-AP10K-LiteRT`](https://huggingface.co/litert-community/RTMPose-Animal-AP10K-LiteRT)
  (Hugging Face metadata: `apache-2.0`, last modified 2026-09-08). One file, `rtm_animal_fp16.tflite`, 27.5 MB. It is the
  same RTMPose-m AP-10K: input `[1,3,256,256]` NCHW with the same mean/std, outputs `[1,17,512]` ×2 (x then y), so
  `src/keypoints.ts` would work as is. The card's own claims (≈5 ms on phone GPUs, 6.2 ms on an M4 Max in a browser with
  WebGPU) were **not** reproduced here. The Apache-2.0 tag is on the converted repo; it does not change the upstream
  question about the weights' training data (see Licensing).
- **Converting the ONNX yourself works:** onnx2tf 1.29.24 on TensorFlow 2.19 (run under Python 3.11: TF 2.19 had no 3.13 wheel),
  `onnx2tf -i rtmpose-m_ap10k_opset13.onnx -o saved_fp32 -ois input:1,3,256,256`, about 2 minutes, gives fp32 (54.5 MB)
  and fp16 (27.3 MB) `.tflite`. The converted input is **NHWC** `[1,256,256,3]`. One snag: onnx2tf tries to fetch sample
  data from a GitHub release URL that returned 404 from this sandbox; a locally generated file of the same name
  worked around it.
- **TF.js graph model also works:** `tensorflowjs_converter` from that SavedModel, 53 MB (27 MB with fp16 weights), no
  unsupported ops. It needed `protobuf==6.31.1` and `setuptools<81` before the converter would even import, the outputs
  come back swapped (`Identity_1` is `simcc_x`), and with the default 4 MB shards `loadGraphModel` hung on a plain
  HTTP/1.1 test server (browser connection limit; one shard fixed it, real hosting may not hit it).
- **Accuracy is the same** (42 cats, PCK@0.10, ground-truth boxes, no flip): ORT fp32 0.8675 (the agent's re-run; my
  0.870 above differs by one keypoint, probably OpenCV version), onnx2tf fp32 0.8675, onnx2tf fp16 0.8675, prebuilt
  fp16 0.8675. SimCC outputs differ from ORT by 1.6e-5 (fp32) and 2–4e-3 (fp16, 97–98% of keypoints identical, max
  0.5 px in the browser). TF.js fp32 also matches (1.4e-5).

| Runtime and model | Model size | 1 thread (page not isolated) | 4 threads (COOP/COEP) |
| --- | --- | --- | --- |
| ORT-web int8 (**what the app ships**) | 14.0 MB | **173 ms** | **61 ms** |
| ORT-web fp32 | 54.5 MB | 244 ms | 97 ms |
| LiteRT.js fp32 (onnx2tf) | 54.5 MB | 188 ms | 60 ms |
| LiteRT.js fp16 (onnx2tf) | 27.3 MB | 171 ms | 81 ms |
| LiteRT.js fp16 (prebuilt) | 27.5 MB | 177 ms | 68 ms |
| TF.js (wasm backend) fp32 | 53 MB | 243 ms | 166 ms |
| TF.js (wasm backend), fp16 weights | 27 MB | 236 ms | not measured |

The ORT-web rows come from my harness and the others from the delegate's, on the same machine class but not
interleaved, so treat differences under ~15% (e.g. 171 vs 173 ms) as ties.

What this shows:

- **LiteRT.js is competitive, not better.** Single-threaded, fp16 LiteRT.js ties the shipped int8 ORT-web model but
  downloads twice the model (27 MB vs 14 MB; runtime 11.1 MB wasm, 3.1 MB gzipped, vs ORT-web's 14.8 MB, 3.8 MB
  gzipped). With four threads fp32 LiteRT.js (60 ms) ties ORT-web int8 (61 ms) without quantising. Either way threads
  need cross-origin isolation, which this app can't have while it loads CDN models (`threads: true` on a non-isolated
  page throws `SharedArrayBuffer is not defined`).
- **int8 TFLite is unusable in LiteRT.js 2.6.0.** In the Python interpreter the int8 files score PCK 0.870
  (dynamic-range) and 0.834 (full-integer, float I/O). In the browser the dynamic-range model matched ORT on only 30% of
  keypoints (max error 128 px) and hung with four threads; the full-integer model's output was garbage (mean error
  72 px). The cause was not investigated. That removes the 14 MB option.
- **WebGPU is unproven.** On the software adapter both LiteRT.js models run without an error and return all zeros
  (`Texture size (6 x 9408) exceeded maximum texture size (8192…)`). That is probably the software adapter's limit
  (real GPUs commonly allow 16384, which would fit the card's M4 Max result) but I could not check. The silent
  failure matters: an app using it would need a sanity check on the outputs.
- **TF.js is the slowest** and has the most conversion friction; its only attraction is that coco-ssd already pulls TF.js in.

**Decision:** keep onnxruntime-web with the int8 model. It is the smallest download that works on a non-isolated page at
the best single-thread speed. Revisit LiteRT.js (the prebuilt fp16 file is a drop-in) if the app gains COOP/COEP
headers, or if a real-GPU WebGPU test shows a clear win.

## How the winner was evaluated

- **Model:** RTMPose-m, input 256×256, 17 AP-10K keypoints, SimCC head. Official ONNX deploy bundle from
  OpenMMLab (fp32, opset 11). Published AP on AP-10K val: 72.2 (mmpose README).
- **Data:** the AP-10K **val** split (split1) — images the model was not trained on — via the
  `LibreYOLO/ap10k-pose` mirror (CC-BY-4.0), which keeps species labels: **42 domestic-cat instances in 40
  images** (only 2 images contain more than one cat), plus 164 other felids (bobcat, lion, tiger…) and, for
  statistical power on the quantisation question, all 1,272 animals of the split. Cats have on average ≈10 labelled
  keypoints each (hidden joints are unlabelled).
- **Protocol:** top-down. Ground-truth boxes unless stated (`e2e` rows use the app's real coco-ssd boxes).
- **Metrics:** PCK@t = share of labelled keypoints within `t × max(box w, h)` of the annotation. 95% intervals
  resample whole animals, not keypoints (keypoints within one cat are correlated). I did **not** compute the official
  OKS-AP — the labels carry no segmentation area — so numbers are not comparable with the published 72.2.
- **Caveat on every cat number:** n = 42. Intervals are wide (±5–6 points) and AP-10K cats are mostly single,
  well-lit, near-frontal animals — easier than a crowd photo.

## Accuracy

Held-out AP-10K, ground-truth boxes (Python/onnxruntime reference unless noted):

| Setting | Animals | PCK@0.05 | PCK@0.10 (95% CI) |
| --- | --- | --- | --- |
| **cats**, fp32, flip-test (mmpose's published setting) | 42 | 0.711 | **0.884** (0.822–0.933) |
| cats, fp32, no flip | 42 | 0.716 | 0.870 (0.804–0.920) |
| cats, boxes jittered ±10% shift / ±15% size (5 seeds) | 42 | 0.706 | 0.869 (range 0.863–0.877) |
| cats, **in-browser**, int8, coco-ssd boxes (40 of 42 cats found at IoU ≥ 0.5) | 40 | 0.704 | 0.874 (same cats with GT boxes: 0.879) |
| other felids, fp32, flip | 164 | 0.796 | 0.928 (0.905–0.947) |
| all species, fp32 / fp16 / int8-minmax / **int8-percentile** (no flip) | 1,272 | 0.756 / 0.757 / 0.746 / 0.753 | 0.909 / 0.908 / 0.904 / **0.907** |

Takeaways:

- **Flip-test** doubles the cost for +1.4 points on cats (inside the noise), so the app does not use it.
- **Detector noise is cheap:** coco-ssd boxes cost ≈0.5 points versus perfect boxes.
- **int8 costs ≈0.2 points** (0.907 vs 0.909 on 1,272 animals) for a 4× smaller file. fp16 is lossless but only halves
  the file and is *slower* on WASM (no fp16 compute), so it is only interesting for WebGPU.
- **The score is a real confidence.** Keypoint score (min of the two SimCC peaks, raw not softmaxed) vs accuracy on
  1,272 animals: ≤0.25 → 14% correct; 0.25–0.5 → 48%; 0.5–0.75 → 78%; 0.75–1.0 → 95%; >1.0 → 99%. Keeping score ≥ 0.5
  retains 93% of keypoints at 94% accuracy, so that is the threshold the app uses.
- **Per keypoint, cats, PCK@0.10:** eyes and nose 0.97; front paws 0.88–0.96; elbows 0.85–0.87; shoulders 0.73–0.81;
  **neck 0.76**; tail root 0.83 (n = 18). The two points the region hangs on most — neck and shoulders — are among the
  weaker ones.
- **Browser == reference where the model is sure.** Keypoints with score > 1 agree between the browser (canvas crop) and
  OpenCV/Python to a median of 0.0035 of the box (≈1 px). The large disagreements are all low-score points where the
  peak is ambiguous and tiny resampling differences pick the other mode; PCK is identical (0.880 vs 0.880 in the
  int8 run; 0.865 vs 0.870 fp32).

### What the model can't give us

AP-10K's 17 points are eyes, nose, **neck**, **root of tail**, and shoulder/elbow/paw (front) and hip/knee/paw (back).
There is **no throat, chest, withers or spine point**. So the "front" is built as face + neck + the hull of
neck/shoulders/elbows + front-leg capsules, with radii as fractions of body length — a heuristic whose proportions I
chose, not measured anatomy. SuperAnimal-Quadruped has 39 points including throat/back, which is its real advantage
(see Candidates).

### Failure modes seen

- **Overlapping cats.** In the worst held-out case the model put the keypoints of a second Siamese cat onto the first
  (error 0.51 of the box). Across all multi-animal images, 8 of 392 same-image pairs had nearly identical predicted
  skeletons (similarity ≤ 0.048 of box size, versus ≥ 0.086 for every other pair), so the app drops the lower-confidence
  duplicate (`keypointSetsCoincide`, threshold 0.06) and that cat falls back to another method. This is a guard tuned on
  AP-10K, not a fix: a cat that is occluded but not duplicated still gets the model's best guess.
- **Tail root on seated, frontal cats** can land on the floor beside the cat. It is the least reliable keypoint and the
  only input to the heading arrow besides the nose, so heading is a hint (see below).
- **Detector misses.** coco-ssd found one of the two overlapping Siamese cats in the test image, so the second never
  reaches the pose model.

## Size and speed in the browser

Headless Chromium 158 on a shared 4-core Linux VM, onnxruntime-web 1.31.1 (WASM, SIMD), one cat crop, median of 15–30
runs after warm-up. **Absolute numbers will differ on your hardware; the ratios are the useful part.**

| Model | File | Threads | ms per cat | Notes |
| --- | --- | --- | --- | --- |
| int8 | 14.0 MB | 1 (default; page not cross-origin isolated) | **173** | what the app ships |
| fp16 | 27.3 MB | 1 | 239 | ≈ fp32 speed: WASM has no fp16 compute |
| fp32 | 54.5 MB | 1 | 244 | |
| int8 | 14.0 MB | 4 (needs COOP/COEP) | **61** | 2.8× faster, but the app can't be isolated while loading CDN models |
| fp32 | 54.5 MB | 4 (needs COOP/COEP) | 97 | |
| int8 + flip-test | 14.0 MB | 1 | 366 | |
| fp32, native onnxruntime (Python) | 54.5 MB | 4 | 23 (41 with flip) | reference. Like for like (4 threads): browser fp32 97 ms vs native 23 ms, ≈4× slower. The app's default (int8, 1 thread, 173 ms) is ≈7.5× slower than native fp32 on all 4 cores |

Per cat in a photo of N cats the cost is N × that, sequentially (the crop canvas is shared). The model also takes ≈1.3 s
to load and warm up here (from local disk).

**Download on first use:** ONNX Runtime WASM 14.8 MB (3.8 MB gzipped) + model 14.0 MB (12.0 MB gzipped — int8 weights
don't compress) ≈ **29 MB raw, ≈16 MB over the wire** with compression. Nothing is fetched unless the box is ticked.
Because the model host sends no CORS headers, the model has to be self-hosted anyway.

**WebGPU:** the provider works (on a *software* WebGPU adapter it reproduces the reference: PCK@0.10 0.902 vs 0.902 on
six cats, median keypoint difference 0.0024 of the box), but I have no GPU here, so **its speed is unmeasured**. The
WebGPU/asyncify runtimes are 29–30 MB each and Vite would ship them in every deploy even if unused (the first
integration did: the production `dist` was 90 MB, versus 35 MB without them), so the app does not import them; `loadAnimalPose({ runtime })`
accepts a runtime you configure yourself, which the benchmark harness uses.

## What the keypoints change for the theory test

Measured on the same held-out cats, in the browser, with the app's real modules:

- **Coverage.** The app's existing face-landmark path finds *a* face on 41 of 42 cats but its own plausibility gate
  accepts only **12 (29%)** (22 rejected as "mirrored run disagrees", 7 as "face too small for the cat box"); the 12 it
  accepts are accurate (eyes: 24/24 within 10%), ungated 67%. Body keypoints give a usable front region for **41 of 42**
  (98%) and put the eyes right 97.5% of the time. These photos are whole-body shots, closer to a group photo than to the
  face close-ups the face model suits — the comparison is about coverage in the setting we care about, not a verdict on
  the face model.
- **Keypoint error barely moves the score.** Region built from predicted vs ground-truth keypoints (same labelled points):
  median region IoU 0.83; whiteness differs by a median of 0.004 (90th percentile 0.019, max 0.09) on a 0–1 scale
  where cats span 0.06–0.64; **Spearman rank correlation of whiteness 0.99** (cats) and 0.99 (164 big cats).
- **The region definition does matter.** Whiteness from the keypoint region vs the old box method: Spearman 0.90
  (cats) and 0.84 (big cats). So the choice reorders cats noticeably — which is exactly why it matters to get the
  region right, and why I can't say from this data that the keypoint region is *more correct* (no ground truth for
  "front whiteness" exists here).
- **Closeness.** Ground contact is now the lowest reliable paw instead of the box bottom. This is plausible (tail,
  lifted paws and loose boxes distort the box bottom) but **unvalidated** — there is no depth ground truth.
- **Orientation.** `estimateOrientation` returns the rump→nose heading (median error 1.7°, left/right correct 16 of 17,
  but only on the 17 cats whose tail root annotators labelled — a selection that excludes the hard cases), how many eyes
  are reliable, and a coarse "viewer sees face / side / back" guess that is **not validated** (AP-10K has no such
  label). The heading describes the body axis, not where the face looks.

## Integration

`Use body keypoints` (Scoring settings; off by default).

- `src/keypoints.ts` — constants, crop geometry, tensor packing, SimCC decode, flip-merge. Pure; tested against a
  fixture generated by the Python reference (mutation-checked: breaking bin reversal, L/R swap or the min-score rule
  fails the tests).
- `src/frontRegion.ts` — front region (face capsule, throat capsule, chest hull, front-leg capsules), rasteriser that
  plugs into `computeMaskedWhiteness`, orientation, ground contact, duplicate-skeleton check. Pure; tested.
- `src/animalPose.ts` — lazy onnxruntime-web session, canvas crop, `detectBodyKeypoints`.
- `src/main.ts` — per cat: body keypoints → face landmarks → box. A cat falls back when it has no reliable eyes/nose,
  no neck or shoulder, keypoints outside its box, a region under 150 px, or a duplicate skeleton; the results line says
  which method each cat got and why, and warns when methods are mixed (scores from different regions aren't comparable).

Why opt-in: the cost is real (29 MB, ~0.17 s per cat) and the benefit to the theory test is unproven. If it is turned
on by default later, the `?pose=` knobs, multithreading (needs COOP/COEP) and a WebGPU build are the levers.

## Not verified

- **Whether front-region whiteness predicts depth order better than the old methods.** Needs a labelled set of
  multi-cat photos with a depth or occlusion order. Only 2 held-out images have two cats.
- **Real-GPU WebGPU speed, mobile browsers, Safari/Firefox.** Only headless Chromium on a CPU VM.
- **Crowd photos.** The pose model, like every top-down model, assumes one cat per box; overlap handling is the one
  guard above.
- **Official AP-10K AP** (OKS-AP on segmentation areas), and any cat-specific fine-tuning.
- **The "viewer sees face/side/back" label and the ground-contact depth cue** (no ground truth).
- int8 vs fp32 on cats alone (n = 42 is too few to see a 0.2-point difference; the 1,272-animal run is the evidence).

## Licensing

- **RTMPose / mmpose:** code Apache-2.0. The repo states no separate licence for the weights. They were trained on
  AP-10K (CC-BY-4.0) after pretraining on human-pose data (AI Challenger + COCO — the `pt-aic-coco` in the name), whose
  own terms apply. **Check before commercial use.**
- **SuperAnimal-Quadruped weights:** the model card's only licence text calls itself "Modified MIT" and grants a licence
  "for academic, non-commercial purposes only", adds "This software may not be used to harm any animal deliberately", and
  says to contact the author and EPFL's technology transfer office (tto@epfl.ch) for a commercial licence. There is no
  LICENSE file or licence metadata in the repo. The `apache-2.0` that shows up on two Hugging Face Spaces that wrap the
  model is those Spaces' own metadata and does not relicense the weights. The DeepLabCut *code* is LGPL-3.0-or-later,
  a separate matter. Not legal advice.
- The existing cat-filter face models are flagged non-commercial (CC-BY-NC training data), so the keypoint route is not
  worse than what is already bundled.

## Reproducing

See [`tools/keypoints/README.md`](../tools/keypoints/README.md).
