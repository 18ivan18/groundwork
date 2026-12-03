import type { Highlight } from "@/api/types";

export interface MarkedText {
  text: string;
  /** Inside a highlight range. */
  marked: boolean;
}

/**
 * Cut `text` into pieces at the highlight ranges (character offsets from the API), so the marked
 * ones can be wrapped in <mark>. Ranges are clamped to the text, and overlapping ones merged.
 */
export function markRanges(text: string, ranges: readonly Highlight[]): MarkedText[] {
  const clamp = (value: number) => Math.min(Math.max(value, 0), text.length);
  const sorted = ranges
    .map(({ start, end }) => ({ start: clamp(start), end: clamp(end) }))
    .filter(({ start, end }) => start < end)
    .sort((a, b) => a.start - b.start);

  const merged: { start: number; end: number }[] = [];
  for (const range of sorted) {
    const last = merged.at(-1);
    if (last && range.start <= last.end) last.end = Math.max(last.end, range.end);
    else merged.push({ ...range });
  }

  const pieces: MarkedText[] = [];
  let at = 0;
  for (const { start, end } of merged) {
    if (start > at) pieces.push({ text: text.slice(at, start), marked: false });
    pieces.push({ text: text.slice(start, end), marked: true });
    at = end;
  }
  if (at < text.length || pieces.length === 0) pieces.push({ text: text.slice(at), marked: false });
  return pieces;
}
