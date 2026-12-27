/** Compare the whiteness order with the closeness order. Pure, so it can be unit tested. */

/** Rank agreement at or above this counts as supporting the theory. */
export const SUPPORT_THRESHOLD = 0.6;

export type Rankable = { whiteness: number; closeness: number };

export type Comparison<T> = {
  /** Whitest first: the front→back order the theory predicts. */
  byWhiteness: T[];
  /** Closest first: the front→back order estimated from the photo. */
  byCloseness: T[];
  /** Cats whose place is the same in both orders. */
  matches: number;
  /** matches / number of cats, 0–1. */
  agreement: number;
  supports: boolean;
};

export function compareOrders<T extends Rankable>(cats: readonly T[]): Comparison<T> {
  const byWhiteness = [...cats].sort((a, b) => b.whiteness - a.whiteness);
  const byCloseness = [...cats].sort((a, b) => b.closeness - a.closeness);
  const matches = byWhiteness.filter((c, i) => c === byCloseness[i]).length;
  const agreement = cats.length ? matches / cats.length : 0;
  return { byWhiteness, byCloseness, matches, agreement, supports: agreement >= SUPPORT_THRESHOLD };
}

/** 0 → "A", 25 → "Z", 26 → "AA". */
export function catName(index: number): string {
  const last = String.fromCharCode(65 + (index % 26));
  return index < 26 ? last : catName(Math.floor(index / 26) - 1) + last;
}

export function ordinal(n: number): string {
  const teens = n % 100 >= 11 && n % 100 <= 13;
  return n + ((!teens && { 1: 'st', 2: 'nd', 3: 'rd' }[n % 10]) || 'th');
}
