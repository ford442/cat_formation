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
- Cat face-landmark models from [DanielRapp/cat-filter](https://github.com/DanielRapp/cat-filter) to isolate the head/neck/chest region
- Simple color analysis for the whiteness score (on that region, or on the bounding-box crop as a fallback)
- Heuristics for "front of view" (bounding-box size + vertical position)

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

Overlay: blue polygon = scored head/neck region, dots = eyes (green), mouth (red), ears (purple); hollow red dots = landmarks found but rejected (the cat then uses the box method, shown as the dashed region). Labels end in ◉ (landmarks) or ▭ (box). If cats in one photo use different methods, the results say so, since the scores aren't directly comparable. The "Use face landmarks" checkbox in the settings panel turns the whole thing off.

### Model variants

`public/models/` bundles the `uint8` models (≈4.8 MB). `?precision=uint16` or `?precision=f32` loads the larger, more accurate variants from jsDelivr (cat-filter has no f32 box model, so f32 uses the uint16 box model). If the face models fail to load, the app keeps working with the box method.

**Licence:** cat-filter's code is MIT, but its README notes the models were trained on data derived from the NVIDIA cat StyleGAN (CC-BY-NC), so treat them as non-commercial. See `public/models/README.md`.

## Status

Whiteness scoring lives in `src/whiteness.ts` and the landmark geometry/confidence logic in `src/headRegion.ts` (both pure, unit-tested with `npm test`); `src/catLandmarks.ts` wraps the TF.js models. Box-mode scoring has inset, top/middle/bottom row weights, centre bias, and a left/right brightness-gradient guess of the front-facing side, all configurable from the "Scoring settings" panel; those settings don't affect landmark mode (except the white threshold).
