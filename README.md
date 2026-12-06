# cat_formation

A small web app to test the observation that cats arrange themselves by front-whiteness relative to the viewer.

## The Theory

When there is more than one cat, the one with the most white on the front of them (neck / face / front legs) stands in the front of the view relative to the others, then the second-most, and so on. They reorder depending on the viewing direction (as if camouflaging in snow). If none have white, the lightest toward white is placed in front to cover the others.

## Goal

Upload or capture a photo of multiple cats → detect them → score "front whiteness" → determine relative depth/order in the view → check whether the ordering matches the theory.

## Stack (planned)

- Vite + TypeScript
- TensorFlow.js + coco-ssd (or MediaPipe) for cat detection
- Canvas overlay for visualization
- Simple color analysis on bounding-box crops for whiteness score
- Heuristics for "front of view" (bounding-box size + vertical position)

## Status

Empty starter — ready for the first prototype.
