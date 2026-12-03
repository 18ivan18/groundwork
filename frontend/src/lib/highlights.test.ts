import { describe, expect, it } from "vitest";

import { markRanges } from "./highlights";

describe("markRanges", () => {
  it("splits text into plain and marked pieces", () => {
    expect(markRanges("Hotels cost 150 EUR. Book early.", [{ start: 7, end: 20 }])).toEqual([
      { text: "Hotels ", marked: false },
      { text: "cost 150 EUR.", marked: true },
      { text: " Book early.", marked: false },
    ]);
  });

  it("returns the whole text unmarked without ranges", () => {
    expect(markRanges("Plain.", [])).toEqual([{ text: "Plain.", marked: false }]);
  });

  it("sorts and merges overlapping ranges", () => {
    expect(
      markRanges("abcdefghij", [
        { start: 6, end: 8 },
        { start: 1, end: 3 },
        { start: 2, end: 4 },
      ]),
    ).toEqual([
      { text: "a", marked: false },
      { text: "bcd", marked: true },
      { text: "ef", marked: false },
      { text: "gh", marked: true },
      { text: "ij", marked: false },
    ]);
  });

  it("clamps ranges to the text and drops empty or reversed ones", () => {
    expect(
      markRanges("abc", [
        { start: -5, end: 1 },
        { start: 2, end: 99 },
        { start: 2, end: 2 },
        { start: 3, end: 1 },
      ]),
    ).toEqual([
      { text: "a", marked: true },
      { text: "b", marked: false },
      { text: "c", marked: true },
    ]);
  });
});
