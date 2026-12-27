# cat_formation

A small web app to test the observation that cats arrange themselves by front-whiteness relative to the viewer.

## The Theory

When there is more than one cat, the one with the most white on the front of them (neck / face / front legs) stands in the front of the view relative to the others, then the second-most, and so on. They reorder depending on the viewing direction (as if camouflaging in snow). If none have white, the lightest toward white is placed in front to cover the others.

## Goal

Upload or capture a photo of multiple cats → detect them → score "front whiteness" → determine relative depth/order in the view → check whether the ordering matches the theory.

## Stack

- Vite + TypeScript
- TensorFlow.js + coco-ssd for cat detection
- Canvas overlay for visualization
- Optional body keypoints: RTMPose-m (AP-10K, 17 points) run with onnxruntime-web, to isolate the face, neck, chest and front legs
- Cat face-landmark models from [DanielRapp/cat-filter](https://github.com/DanielRapp/cat-filter) to isolate the head/neck/chest region
- Simple color analysis for the whiteness score (on that region, or on the bounding-box crop as a fallback)
- Heuristics for "front of view" (bounding-box size + vertical position)

## Reading the results

Each cat gets a letter (left to right) and a color, used both on the photo and in the results. The results show the
verdict, the predicted order (whitest first) above the order in the photo (closest first), a score table, and how each
cat was measured. The checkboxes under the photo hide or show each kind of mark. The page follows the system's light or
dark theme unless you pick one.

## Random cat images

The app includes a "Random cat image" button that pulls from [CATAAS](https://cataas.com/) (Cat as a Service). No API key required.

- JSON: `https://cataas.com/cat?json=true`
- Direct: `https://cataas.com/cat`

Alternative: [The Cat API](https://thecatapi.com/) (`https://api.thecatapi.com/v1/images/search`) works without a key for basic random images.

## Run locally

```bash
git clone https://github.com/ford442/cat_formation.git
cd cat_formation
npm install
npm run dev
```

## Head/neck whiteness (face landmarks)

For each coco-ssd cat box the app tries to find the face and score only the head/neck/chest:

1. A square crop around the cat goes through cat-filter's **box model** to find the face, then its **landmark model** gives 9 points (eyes, mouth, both ears).
2. The face is re-framed canonically (centred on the eyes, rotated so the eye line is level, scaled by eye distance) and the landmark model runs again, once normally and once on a mirrored copy.
3. The head/neck polygon is built in the face's own frame — from just below the eyes, over the muzzle, and down the throat/chest — so it follows head roll. It is clipped to the cat's box, and `computeMaskedWhiteness` scores only those pixels.
4. **Fallback to the box method** (the original inset/weighted bbox score) when no face is found, the face is implausible for the cat box (size, proportions, outside the box, ears on the wrong side), the region is tiny, or the normal and mirrored runs disagree.

The models output no confidence, so "confidence" here is run-to-run agreement (1 − mean landmark disagreement / 0.7, in eye distances; rejected above 0.35). In a quick test on ~15 stock photos the gate accepted close-ups and upright cats and rejected rolled, lying, small, or crowded faces (kitten piles) — those correctly use the box method. It's a heuristic, not a benchmark; thresholds live in `DEFAULT_ASSESS` in `src/headRegion.ts`.

Overlay: a solid outline marks the scored head/neck region and filled dots mark the landmarks; a dashed outline marks the box method's region. Landmarks that were found but rejected are hidden unless "Unused points" is ticked. If cats in one photo use different methods, the results say so, since the scores aren't directly comparable. The "Use face landmarks" checkbox in the settings panel turns the whole thing off.

### Model variants

`public/models/` bundles the `uint8` models (≈4.8 MB). `?precision=uint16` or `?precision=f32` loads the larger, more accurate variants from jsDelivr (cat-filter has no f32 box model, so f32 uses the uint16 box model). If the face models fail to load, the app keeps working with the box method.

**Licence:** cat-filter's code is MIT, but its README notes the models were trained on data derived from the NVIDIA cat StyleGAN (CC-BY-NC), so treat them as non-commercial. See `public/models/README.md`.

## Body keypoints (optional, off by default)

The "Use body keypoints" checkbox runs [RTMPose-m trained on AP-10K](docs/keypoint-models.md) on every
detected cat (17 points: eyes, nose, neck, tail root, and shoulder/elbow/paw per limb) and scores the
**front of the cat** — face, neck/throat, chest and front legs — instead of a box or a face polygon. Method
priority is body keypoints → face landmarks → box, per cat, and the results line says which each cat got.

- Only keypoints with score ≥ 0.5 are used (on held-out data those are 94% accurate; below 0.5, under half).
- A cat falls back to the next method when it has no reliable head, no neck/shoulder anchor, its keypoints fall
  outside its box, or its skeleton duplicates another cat's (the model can put two skeletons on one animal when
  cats overlap).
- Ground contact for the closeness ranking becomes the lowest reliable paw instead of the box bottom (unvalidated).
- First use downloads ≈29 MB (14 MB model + 15 MB ONNX Runtime WASM; ≈16 MB compressed) and takes ≈170 ms per cat
  on one CPU thread in headless Chromium (see the doc for the full latency table).
- Overlay: outline = scored region; dots = keypoints (cat's color = front of the cat, white = rest, hollow = ignored, shown
  with "Unused points").

The investigation (candidate models, accuracy on held-out cats, browser performance, what is *not* verified) is in
[`docs/keypoint-models.md`](docs/keypoint-models.md); scripts to reproduce it are in [`tools/keypoints/`](tools/keypoints/).

## Status

Whiteness scoring lives in `src/whiteness.ts` and the landmark geometry/confidence logic in `src/headRegion.ts` (both pure, unit-tested with `npm test`); `src/catLandmarks.ts` wraps the TF.js models. Body keypoints: `src/keypoints.ts` (pure crop/decode maths, tested against a Python reference), `src/frontRegion.ts` (pure region/orientation geometry) and `src/animalPose.ts` (onnxruntime-web). Presentation: `src/overlay.ts` (canvas marks), `src/labelLayout.ts` (label placement), `src/ranking.ts` (order comparison) and `src/resultsView.ts` (results panel). Box-mode scoring has inset, top/middle/bottom row weights, centre bias, and a left/right brightness-gradient guess of the front-facing side, all configurable from the "Scoring settings" panel; those settings don't affect landmark mode (except the white threshold).
