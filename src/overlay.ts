import { DEFAULT_FRONT_REGION, type FrontRegion } from './frontRegion';
import type { Point } from './headRegion';
import { KP, SKELETON, type Keypoint } from './keypoints';
import { placeLabels } from './labelLayout';
import type { DetectedCat } from './types';

/**
 * Identity colours, assigned in order and shared with the results table. They
 * are the same in both themes because the photo behind them doesn't change.
 * Cats past the eighth are grey and told apart by their letter.
 */
const CAT_COLORS = [
  { fill: '#257de0', ink: '#ffffff' },
  { fill: '#f47230', ink: '#0b0b0b' },
  { fill: '#00b894', ink: '#0b0b0b' },
  { fill: '#f2a600', ink: '#0b0b0b' },
  { fill: '#ee7fac', ink: '#0b0b0b' },
  { fill: '#008a17', ink: '#ffffff' },
  { fill: '#6a4ce2', ink: '#ffffff' },
  { fill: '#ec4647', ink: '#0b0b0b' },
];
const EXTRA_COLOR = { fill: '#c2c2c2', ink: '#0b0b0b' };

export function catColor(index: number) {
  return CAT_COLORS[index] ?? EXTRA_COLOR;
}

export type OverlayLayers = { boxes: boolean; regions: boolean; points: boolean; unusedPoints: boolean };

const CASING = 'rgba(0,0,0,0.55)';

/** Draw the annotations over the photo. `unit` is one screen pixel in canvas pixels. */
export function drawOverlay(ctx: CanvasRenderingContext2D, cats: DetectedCat[], layers: OverlayLayers, unit: number) {
  // Layer by layer rather than cat by cat, so one cat's box never covers another's points.
  if (layers.regions) for (const cat of cats) drawRegion(ctx, cat, unit);
  if (layers.boxes) for (const cat of cats) drawCorners(ctx, cat, unit);
  for (const cat of cats) drawPoints(ctx, cat, layers, unit);
  if (layers.boxes) drawLabels(ctx, cats, unit);
}

/** Stroke the current path in colour over a dark casing, so it reads on white and black fur alike. */
function casedStroke(ctx: CanvasRenderingContext2D, color: string, width: number, unit: number) {
  ctx.strokeStyle = CASING;
  ctx.lineWidth = (width + 2) * unit;
  ctx.stroke();
  ctx.strokeStyle = color;
  ctx.lineWidth = width * unit;
  ctx.stroke();
}

function tracePolygon(ctx: CanvasRenderingContext2D, poly: Point[]) {
  ctx.beginPath();
  poly.forEach((p, i) => (i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
  ctx.closePath();
}

/** The pixels that were scored. Outline only: a tint would change how white the fur looks. */
function drawRegion(ctx: CanvasRenderingContext2D, cat: DetectedCat, unit: number) {
  const { fill } = catColor(cat.colorIndex);
  if (cat.method === 'keypoints' && cat.frontRegion) {
    drawFrontRegion(ctx, cat.frontRegion, fill, unit);
    return;
  }
  ctx.save();
  const r = cat.region;
  if (cat.method === 'landmarks' && cat.headPolygon) {
    tracePolygon(ctx, cat.headPolygon);
  } else {
    ctx.beginPath();
    ctx.rect(r.x, r.y, r.w, r.h);
    ctx.setLineDash([6 * unit, 5 * unit]);
  }
  casedStroke(ctx, fill, 1.5, unit);

  // Box method only: a solid edge on the side guessed to be the cat's front.
  if (cat.frontSide !== 'none') {
    const x = cat.frontSide === 'left' ? r.x : r.x + r.w;
    ctx.setLineDash([]);
    ctx.beginPath();
    ctx.moveTo(x, r.y);
    ctx.lineTo(x, r.y + r.h);
    casedStroke(ctx, fill, 4, unit);
  }
  ctx.restore();
}

/** Outline of the union of the front region's shapes (face, neck, chest, front legs). */
function drawFrontRegion(ctx: CanvasRenderingContext2D, region: FrontRegion, color: string, unit: number) {
  const layer = document.createElement('canvas');
  layer.width = ctx.canvas.width;
  layer.height = ctx.canvas.height;
  const g = layer.getContext('2d')!;
  g.lineCap = g.lineJoin = 'round';
  /** Paint every shape grown by `grow`, as one silhouette. */
  const silhouette = (style: string, grow: number) => {
    g.fillStyle = g.strokeStyle = style;
    for (const c of region.capsules) {
      g.lineWidth = (c.r + grow) * 2;
      g.beginPath();
      g.moveTo(c.a.x, c.a.y);
      g.lineTo(c.b.x, c.b.y);
      g.stroke();
    }
    for (const poly of region.polygons) {
      tracePolygon(g, poly);
      g.fill();
      if (grow > 0) {
        g.lineWidth = grow * 2;
        g.stroke();
      }
    }
  };
  // Grown silhouette minus the original leaves only the outer rim, with no seams where shapes overlap.
  silhouette('#000', 2.5 * unit);
  silhouette(color, 1.5 * unit);
  g.globalCompositeOperation = 'destination-out';
  silhouette('#000', 0);
  ctx.drawImage(layer, 0, 0);
}

/** Corner brackets instead of a full frame: enough to show the box without crossing the cat. */
function drawCorners(ctx: CanvasRenderingContext2D, cat: DetectedCat, unit: number) {
  const inset = 2 * unit;
  const x0 = Math.max(inset, cat.box[0]);
  const y0 = Math.max(inset, cat.box[1]);
  const x1 = Math.min(ctx.canvas.width - inset, cat.box[0] + cat.box[2]);
  const y1 = Math.min(ctx.canvas.height - inset, cat.box[1] + cat.box[3]);
  const len = Math.min(22 * unit, (x1 - x0) / 4, (y1 - y0) / 4);
  ctx.save();
  ctx.lineCap = ctx.lineJoin = 'round';
  ctx.beginPath();
  for (const [x, dx] of [[x0, len], [x1, -len]]) {
    for (const [y, dy] of [[y0, len], [y1, -len]]) {
      ctx.moveTo(x + dx, y);
      ctx.lineTo(x, y);
      ctx.lineTo(x, y + dy);
    }
  }
  casedStroke(ctx, catColor(cat.colorIndex).fill, 3, unit);
  ctx.restore();
}

function drawPoints(ctx: CanvasRenderingContext2D, cat: DetectedCat, layers: OverlayLayers, unit: number) {
  const { fill } = catColor(cat.colorIndex);
  if (cat.keypoints) drawKeypoints(ctx, cat.keypoints, fill, layers, unit);
  if (layers.points && cat.method === 'landmarks') for (const p of cat.landmarks ?? []) dot(ctx, p, fill, unit);
  if (layers.unusedPoints) for (const p of cat.rejected ?? []) hollowDot(ctx, p, unit);
}

/** A point that was used. */
function dot(ctx: CanvasRenderingContext2D, p: Point, color: string, unit: number) {
  ctx.beginPath();
  ctx.arc(p.x, p.y, 3 * unit, 0, Math.PI * 2);
  ctx.fillStyle = color;
  ctx.fill();
  casedStroke(ctx, '#ffffff', 1, unit);
}

/** A point the model produced but we ignored. */
function hollowDot(ctx: CanvasRenderingContext2D, p: Point, unit: number) {
  ctx.beginPath();
  ctx.arc(p.x, p.y, 2.5 * unit, 0, Math.PI * 2);
  casedStroke(ctx, '#ffffff', 1, unit);
}

/** Skeleton and keypoints: cat colour = front of the cat, white = the rest, hollow = ignored. */
function drawKeypoints(
  ctx: CanvasRenderingContext2D,
  kps: Keypoint[],
  color: string,
  layers: OverlayLayers,
  unit: number,
) {
  const min = DEFAULT_FRONT_REGION.minScore;
  ctx.save();
  ctx.strokeStyle = 'rgba(255,255,255,0.6)';
  ctx.lineWidth = unit;
  for (const [a, b] of SKELETON) {
    if (layers.points && kps[a].score >= min && kps[b].score >= min) {
      ctx.beginPath();
      ctx.moveTo(kps[a].x, kps[a].y);
      ctx.lineTo(kps[b].x, kps[b].y);
      ctx.stroke();
    }
  }
  kps.forEach((p, i) => {
    const front = i <= KP.neck || (i >= KP.leftShoulder && i <= KP.rightFrontPaw);
    if (p.score < min) {
      if (layers.unusedPoints) hollowDot(ctx, p, unit);
    } else if (layers.points) {
      dot(ctx, p, front ? color : '#ffffff', unit);
    }
  });
  ctx.restore();
}

/** Small letter tags, placed clear of the cats where there's room. */
function drawLabels(ctx: CanvasRenderingContext2D, cats: DetectedCat[], unit: number) {
  ctx.save();
  ctx.font = `700 ${14 * unit}px system-ui, sans-serif`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  const h = 22 * unit;
  const sizes = cats.map((c) => ({ w: Math.max(h, ctx.measureText(c.name).width + 12 * unit), h }));
  const spots = placeLabels(
    cats.map((c) => c.box),
    cats.map((c) => c.region),
    sizes,
    ctx.canvas.width,
    ctx.canvas.height,
    5 * unit,
  );
  cats.forEach((cat, i) => {
    const { fill, ink } = catColor(cat.colorIndex);
    const r = spots[i];
    ctx.beginPath();
    ctx.roundRect(r.x, r.y, r.w, r.h, 6 * unit);
    ctx.strokeStyle = CASING;
    ctx.lineWidth = 2 * unit;
    ctx.stroke();
    ctx.fillStyle = fill;
    ctx.fill();
    ctx.fillStyle = ink;
    ctx.fillText(cat.name, r.x + r.w / 2, r.y + r.h / 2 + unit);
  });
  ctx.restore();
}
