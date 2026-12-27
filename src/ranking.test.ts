import { describe, expect, it } from 'vitest';
import { catName, compareOrders, ordinal } from './ranking';
import { overlapArea, placeLabels } from './labelLayout';
import type { Box } from './whiteness';

describe('compareOrders', () => {
  const a = { whiteness: 0.9, closeness: 0.5 };
  const b = { whiteness: 0.6, closeness: 1 };
  const c = { whiteness: 0.2, closeness: 0.1 };

  it('orders both ways and counts shared positions', () => {
    const r = compareOrders([c, b, a]);
    expect(r.byWhiteness).toEqual([a, b, c]);
    expect(r.byCloseness).toEqual([b, a, c]);
    expect(r.matches).toBe(1);
    expect(r.supports).toBe(false);
  });

  it('supports the theory when the orders agree', () => {
    expect(compareOrders([a, c])).toMatchObject({ matches: 2, agreement: 1, supports: true });
  });
});

it('names cats and ranks', () => {
  expect([0, 25, 26].map(catName)).toEqual(['A', 'Z', 'AA']);
  expect([1, 2, 3, 4, 11, 12, 21].map(ordinal)).toEqual(['1st', '2nd', '3rd', '4th', '11th', '12th', '21st']);
});

describe('placeLabels', () => {
  const size = { w: 40, h: 20 };
  const rect = ([x, y, w, h]: Box) => ({ x, y, w, h });

  it('stays off the cat when there is room', () => {
    const box: Box = [50, 50, 100, 100];
    const [label] = placeLabels([box], [rect(box)], [size], 300, 300);
    expect(overlapArea(label, rect(box))).toBe(0);
  });

  it('stays inside the image and off the sampled region for a full-frame cat', () => {
    const [label] = placeLabels([[0, 0, 300, 300]], [{ x: 50, y: 50, w: 200, h: 200 }], [size], 300, 300);
    expect(label.x).toBeGreaterThanOrEqual(0);
    expect(label.y + label.h).toBeLessThanOrEqual(300);
    expect(overlapArea(label, { x: 50, y: 50, w: 200, h: 200 })).toBe(0);
  });

  it('does not stack labels of coinciding boxes', () => {
    const box: Box = [50, 50, 100, 100];
    const [p, q] = placeLabels([box, box], [], [size, size], 300, 300);
    expect(overlapArea(p, q)).toBe(0);
  });
});
