import { DEFAULT_FRONT_REGION, type Orientation } from './frontRegion';
import { catColor } from './overlay';
import { compareOrders, ordinal } from './ranking';
import type { DetectedCat, Method } from './types';

type Child = Node | string;

function el(tag: string, className = '', ...children: Child[]): HTMLElement {
  const node = document.createElement(tag);
  if (className) node.className = className;
  node.append(...children);
  return node;
}

const percent = (v: number) => `${(v * 100).toFixed(0)}%`;

/** The same letter and colour as the cat's tag on the photo. */
function chip(cat: DetectedCat): HTMLElement {
  const { fill, ink } = catColor(cat.colorIndex);
  const node = el('span', 'chip', cat.name);
  node.style.background = fill;
  node.style.color = ink;
  return node;
}

export function renderResults(root: HTMLElement, cats: DetectedCat[]) {
  if (cats.length === 0) {
    root.replaceChildren(
      verdict('none', 'No cats found', 'Try a photo where the cats are larger, better lit, or less hidden.'),
    );
    return;
  }
  if (cats.length === 1) {
    root.replaceChildren(
      verdict('none', 'Only one cat found', 'The theory is about order, so it takes at least two cats to test.'),
      el('p', 'single', chip(cats[0]), ` Front whiteness ${percent(cats[0].whiteness)}`),
      methods(cats),
    );
    return;
  }

  const { byWhiteness, byCloseness, matches, agreement, supports } = compareOrders(cats);
  root.replaceChildren(
    verdict(
      supports ? 'pass' : 'fail',
      supports ? 'Supports the theory' : 'Does not clearly support the theory',
      `${matches} of ${cats.length} cats are where their whiteness predicts (${percent(agreement)} agreement).`,
    ),
    orders(byWhiteness, byCloseness),
    scoreTable(byWhiteness, byCloseness),
    methods(cats),
  );
}

function verdict(kind: 'pass' | 'fail' | 'none', title: string, detail: string): HTMLElement {
  const icon = el('span', 'verdict-icon', { pass: '✓', fail: '✕', none: '?' }[kind]);
  icon.setAttribute('aria-hidden', 'true');
  return el('div', `verdict ${kind}`, icon, el('div', '', el('h2', '', title), el('p', '', detail)));
}

/** Both front→back orders, one above the other so differences line up. */
function orders(predicted: DetectedCat[], observed: DetectedCat[]): HTMLElement {
  const row = (label: string, hint: string, cats: DetectedCat[]) =>
    el(
      'div',
      'order',
      el('div', 'order-label', el('strong', '', label), el('span', '', hint)),
      el('ol', '', ...cats.map((c) => el('li', '', chip(c)))),
    );
  return el(
    'div',
    'orders',
    el('p', 'orders-axis', 'Front of the view first'),
    row('Predicted', 'whitest first', predicted),
    row('In the photo', 'closest first', observed),
  );
}

function meter(value: number, rank: number): HTMLElement {
  const fill = el('span');
  fill.style.width = percent(Math.max(0, Math.min(1, value)));
  const bar = el('span', 'bar', fill);
  bar.setAttribute('aria-hidden', 'true');
  return el('td', '', el('span', 'score', el('strong', '', percent(value)), el('span', '', ordinal(rank))), bar);
}

function scoreTable(byWhiteness: DetectedCat[], byCloseness: DetectedCat[]): HTMLElement {
  const head = el('tr');
  for (const title of ['Cat', 'Whiteness', 'Closeness', 'Position']) {
    const th = el('th', '', title);
    th.setAttribute('scope', 'col');
    head.append(th);
  }
  const rows = byWhiteness.map((cat, i) => {
    const place = byCloseness.indexOf(cat);
    const off = Math.abs(place - i);
    const name = el('th', '', chip(cat));
    name.setAttribute('scope', 'row');
    const position = off === 0 ? el('span', 'match', '✓ Match') : el('span', 'miss', `✕ Off by ${off}`);
    return el('tr', '', name, meter(cat.whiteness, i + 1), meter(cat.closeness, place + 1), el('td', '', position));
  });
  return el(
    'table',
    '',
    el('caption', '', 'Scores, whitest cat first'),
    el('thead', '', head),
    el('tbody', '', ...rows),
  );
}

const METHOD_NAMES: Record<Method, string> = {
  keypoints: 'Body keypoints',
  landmarks: 'Face landmarks',
  box: 'Whole box',
};

function methods(cats: DetectedCat[]): HTMLElement {
  const list = el(
    'ul',
    '',
    ...cats.map((c) => {
      const detail = methodDetail(c);
      return el(
        'li',
        '',
        chip(c),
        el('span', '', el('strong', '', METHOD_NAMES[c.method]), ...(detail ? [el('span', 'detail', detail)] : [])),
      );
    }),
  );
  const section = el('section', 'methods', el('h3', '', 'How each cat was measured'), list);
  if (new Set(cats.map((c) => c.method)).size > 1) {
    section.append(
      el('p', 'caution', 'These cats were measured in different ways, so their scores are not directly comparable.'),
    );
  }
  return section;
}

function orientationText(o?: Orientation): string {
  if (!o) return '';
  // The body axis (rump → nose), not necessarily where the face looks: a seated cat can turn its head to the camera.
  const dir = o.pointsToward
    ? `body points ${o.pointsToward}`
    : o.headingDeg === null
      ? ''
      : 'body points toward/away from the camera';
  const seen = { face: 'face visible', back: 'seen from behind', side: 'side view' }[o.viewerSees];
  return [dir, seen].filter(Boolean).join(', ');
}

function methodDetail(c: DetectedCat): string {
  if (c.method === 'keypoints') {
    const reliable = c.keypoints?.filter((k) => k.score >= DEFAULT_FRONT_REGION.minScore).length ?? 0;
    const legs = c.frontRegion?.parts.frontLegs;
    return [
      `${reliable} of 17 points reliable`,
      legs === undefined ? '' : `${legs} front leg${legs === 1 ? '' : 's'}`,
      orientationText(c.orientation),
    ]
      .filter(Boolean)
      .join(', ');
  }
  return [
    c.method === 'landmarks' ? `${percent(c.confidence ?? 0)} confidence` : '',
    c.keypointReason ? `keypoints: ${c.keypointReason}` : '',
    c.fallbackReason ? `face: ${c.fallbackReason}` : '',
  ]
    .filter(Boolean)
    .join('; ');
}
