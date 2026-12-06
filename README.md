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
- Simple color analysis on bounding-box crops for whiteness score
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

## Front-whiteness sampling

`computeWhiteness` in `src/whiteness.ts` is a pure function accepting an RGBA
crop (`data`, `width`, `height`) and optional settings. coco-ssd boxes are clipped
to the canvas before scoring; the overlay still displays each cat's score.

Configure `whitenessOptions` in `src/main.ts`:

- `inset`: fraction removed from each edge, default `0.1` (range `[0, 0.5)`).
- `regionWeights`: upper/middle/lower third weights, default `[1, 1.5, 1]`.
  For lower-middle camera views, increase the lower weight; for face/neck views,
  increase the upper weight.
- `centerWeight`: horizontal middle-third weight, default `2`.
- `gradientStrength`: bounded left/right bias toward the lighter, less-colored
  side, default `0.5` (range `[0, 1]`; `0` disables it).
- `uprightLowerWeight`: lower-half multiplier for crops taller than 1.2 times
  their width, default `1.5`; use `1` to disable the sitting-cat heuristic.

Weights must be finite and nonnegative. Transparent pixels are weighted by
opacity; empty or zero-weight crops score `0`. The score retains the original
40% lightness / 60% near-white blend, now using weighted pixels. Setting inset
to `0`, all region weights and multipliers to `1`, and gradient strength to `0`
reproduces whole-crop scoring for opaque images.

These are approximate front-region hints, not pose estimation: bright background
or a white flank can still influence the result.

## Status

Starter prototype with detection, whiteness scoring, ranking comparison, and random image loading. Ready for iteration on scoring heuristics and pose/front-region analysis.
