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

## Status

Whiteness scoring lives in `src/whiteness.ts` (pure, unit-tested with `npm test`): inset, top/middle/bottom row weights, centre bias, and a left/right brightness-gradient guess of the front-facing side — all configurable from the "Scoring settings" panel. The overlay shows the sampled region (dashed) and guessed front side (blue edge). Next: real pose/landmark models.
