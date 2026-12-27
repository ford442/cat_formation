import type { FrontRegion, Orientation } from './frontRegion';
import type { CatLandmarks, Point } from './headRegion';
import type { Keypoint } from './keypoints';
import type { FrontSide, Rect } from './whiteness';

/** How a cat's whiteness was measured. */
export type Method = 'keypoints' | 'landmarks' | 'box';

export type DetectedCat = {
  /** Letter shared by the overlay and the results (A, B, … from left to right). */
  name: string;
  /** Identity colour, as an index into CAT_COLORS. */
  colorIndex: number;
  box: [number, number, number, number]; // x, y, w, h
  score: number;
  whiteness: number;
  method: Method;
  /** Why we fell back to the box method (only when method === 'box' and landmarks were attempted). */
  fallbackReason?: string;
  /** Landmarks we found but did not trust (drawn hollow red), when falling back. */
  rejected?: CatLandmarks;
  /** Face landmarks and head/neck polygon, when method === 'landmarks'. */
  landmarks?: CatLandmarks;
  headPolygon?: Point[];
  confidence?: number;
  /** Body keypoints (17, AP-10K) when the pose model ran, even if the region was rejected. */
  keypoints?: Keypoint[];
  /** Front region (face/neck/chest/front legs) built from them, when method === 'keypoints'. */
  frontRegion?: FrontRegion;
  orientation?: Orientation;
  /** Why the keypoint method wasn't used for this cat (when it was enabled). */
  keypointReason?: string;
  region: Rect; // sampled pixels, for the overlay
  frontSide: FrontSide;
  area: number;
  bottomY: number;
  closeness: number;
};
