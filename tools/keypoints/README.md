# Keypoint model tooling

Scripts used to evaluate, shrink and benchmark the body-keypoint model. The findings and
numbers are in [`docs/keypoint-models.md`](../../docs/keypoint-models.md); this file is how to
reproduce them. None of it is needed to run the app.

| File | What it does |
| --- | --- |
| `rtmpose.py` | Reference (Python/onnxruntime) pipeline that mirrors mmpose exactly: crop → normalise → SimCC decode → flip-test. `src/keypoints.ts` is tested against it (`src/__fixtures__/simcc_golden.json`). |
| `eval_ap10k.py` | Top-down evaluation on held-out AP-10K animals (PCK, a bbox-area OKS, heading, left/right facing, latency). |
| `quantize.py` | fp16 and static int8 (QDQ) variants. Calibrates on AP-10K *train* crops only. Also upgrades the opset 11 export to 13 (needed for per-channel QDQ; verified lossless). |
| `dlc/` | Rebuilds DeepLabCut's SuperAnimal-Quadruped RTMPose from its Hugging Face checkpoint and exports it to ONNX (the candidate assessed, and not chosen, in the doc). Needs `torch` and `deeplabcut` 3.x. |
| `browser/` | In-browser benchmark: `bench.html`/`bench.ts` (uses the app's own modules) driven by `run-bench.mjs` (Playwright). Tasks: `parity`, `e2e`, `face`, `region`. |

## Setup

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install numpy onnxruntime opencv-python-headless onnx onnxconverter-common
```

`browser/run-bench.mjs` needs `playwright` (not a project dependency; `npm i -g playwright` and
`NODE_PATH=$(npm root -g)` is enough) and a running Vite dev server.

## Get the model and data

```bash
# RTMPose-m (AP-10K), official ONNX deploy bundle, 50.7 MB. (download.openmmlab.com sends no CORS
# headers, so a browser can't fetch it directly; that's why the app bundles its own copy.)
mkdir -p dl/rtmpose && cd dl/rtmpose
curl -O https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-ap10k_pt-aic-coco_210e-256x256-7a041aa1_20230206.zip
unzip rtmpose-m_simcc-ap10k_pt-aic-coco_210e-256x256-7a041aa1_20230206.zip   # → .../end2end.onnx (opset 11, input [B,3,256,256])
cd ../..

# AP-10K mirror with species labels kept (CC-BY-4.0), 2.8 GB: use the val split (the model never saw it).
# Class 23 = cat; 22,24..31 = other felids.
mkdir -p dl/ap10k && curl -L -o dl/ap10k/ap10k-pose.zip \
  https://huggingface.co/datasets/LibreYOLO/ap10k-pose/resolve/main/ap10k-pose.zip
python3 -I -c "import zipfile; z=zipfile.ZipFile('dl/ap10k/ap10k-pose.zip'); [z.extract(n,'data/val') for n in z.namelist() if n.endswith('.yaml') or '/val/' in n]"
```

Note the bundle's own `pipeline.json` says the input is `[192, 256]`; that is stale. The ONNX
file and the mmpose config both say 256×256, and that is what works.

## Evaluate

```bash
python tools/keypoints/eval_ap10k.py --model dl/rtmpose/.../end2end.onnx \
    --data data/val/ap10k-pose --classes 23 --label cat --out cat.json [--no-flip] [--jitter]
```

Reading the output: PCK is the share of labelled keypoints within `t × max(box w, h)`. The OKS is
COCO's formula with bbox area standing in for segmentation area (the labels have none), so it is
more lenient than, and not comparable to, published AP. Confidence intervals resample whole
animals (keypoints in one cat are correlated).

## Shrink

```bash
# calibration crops: any ~100 AP-10K *train* instances (labels/ and images/ train layout)
python tools/keypoints/quantize.py --model .../end2end.onnx --data data/train-subset \
    --out-dir out --methods fp16 int8-minmax int8-pct
cp out/rtmpose-m_ap10k_int8_pct.onnx public/models/rtmpose_ap10k/rtmpose-m_ap10k_int8.onnx
```

## Benchmark in a browser

```bash
npx vite --port 5199 --strictPort --host 127.0.0.1 &
export NODE_PATH=$(npm root -g)
node tools/keypoints/browser/run-bench.mjs parity --python cat.json --data data/val/ap10k-pose \
     --model out/rtmpose-m_ap10k_int8_pct.onnx            # browser vs Python vs ground truth + latency
node tools/keypoints/browser/run-bench.mjs parity ... --isolated --threads 4   # multithreaded WASM (COOP/COEP)
node tools/keypoints/browser/run-bench.mjs e2e    ...    # coco-ssd boxes → pose
node tools/keypoints/browser/run-bench.mjs face   ...    # the app's existing face-landmark path, same cats
node tools/keypoints/browser/run-bench.mjs region ...    # whiteness/rank sensitivity to keypoint error
```

`--provider webgpu` runs the WebGPU build. In a sandbox without a GPU add `--swiftshader` for a
software adapter: useful for checking correctness, meaningless for speed. (The WebGPU runtime is
imported by `bench.ts`, not by the app, to keep ~58 MB of unused WASM out of every deploy.)

## SuperAnimal-Quadruped export (optional)

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install deeplabcut onnx onnxruntime onnxscript
mkdir dl-dlc && curl -L -o dl-dlc/rtmpose_s.pt \
  https://huggingface.co/mwmathis/DeepLabCutModelZoo-SuperAnimal-Quadruped/resolve/main/superanimal_quadruped_rtmpose_s.pt
cd /tmp && python tools/keypoints/dlc/export_onnx.py s dl-dlc/rtmpose_s.pt dlc_s.onnx legacy   # or `m`, `dynamo`
```

Those weights are licensed for academic, non-commercial use only (see the doc's Licensing section).

## TFLite / TF.js conversion (optional)

The comparison in the doc used these commands (Python 3.11, TensorFlow 2.19; the browser harness for LiteRT.js and TF.js
is not included, it is a few dozen lines around `loadAndCompile` / `loadGraphModel` timing `model.run`):

```bash
# opset-13 ONNX from quantize.py (or the original) -> SavedModel + float32/float16 .tflite, NHWC input
pip install tensorflow==2.19.0 onnx2tf onnx onnxruntime onnx_graphsurgeon sng4onnx onnxsim ai-edge-litert tf_keras
onnx2tf -i rtmpose-m_ap10k_opset13.onnx -o saved_fp32 -ois input:1,3,256,256
# TF.js graph model (separate venv; needs protobuf==6.31.1 and setuptools<81)
tensorflowjs_converter --input_format=tf_saved_model --output_format=tfjs_graph_model \
  --signature_name=serving_default --saved_model_tags=serve --weight_shard_size_bytes=100000000 saved_fp32 tfjs_fp32
```

A prebuilt fp16 `.tflite` is on Hugging Face as `litert-community/RTMPose-Animal-AP10K-LiteRT`.

