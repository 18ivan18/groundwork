import { describe, expect, it } from "vitest";

import type { ComparePassage } from "@/api/types";

import { evidenceLine, rankMoves } from "./compare";

function passage(
  rank: number,
  document_id: string,
  char_start: number,
  char_end: number,
  evidence = false,
): ComparePassage {
  return {
    rank,
    document_id,
    title: document_id,
    collection: "northwind",
    section: null,
    char_start,
    char_end,
    excerpt: "",
    dense_rank: rank,
    sparse_rank: null,
    rrf_score: 0.03,
    rerank_rank: rank,
    rerank_score: null,
    evidence,
  };
}

describe("rankMoves", () => {
  it("matches passages by document and character overlap, not by chunk", () => {
    const a = [
      passage(1, "oncall", 0, 400),
      passage(2, "runbook", 1000, 1400),
      passage(3, "runbook", 2000, 2400),
    ];
    // B's chunks are cut elsewhere: runbook 2100–2350 overlaps A's #3, oncall 300–600 A's #1.
    const b = [
      passage(1, "runbook", 2100, 2350),
      passage(2, "runbook", 900, 1100),
      passage(3, "oncall", 300, 600),
    ];

    expect(rankMoves(a, b)).toEqual([
      { kind: "up", by: 2, from: 3 },
      { kind: "same", by: 0, from: 2 },
      { kind: "down", by: 2, from: 1 },
    ]);
  });

  it("calls a passage new when nothing in A overlaps it", () => {
    const a = [passage(1, "oncall", 0, 400)];
    // Same range in another document; same document but touching only at the boundary.
    const b = [passage(1, "runbook", 0, 400), passage(2, "oncall", 400, 800)];

    expect(rankMoves(a, b)).toEqual([{ kind: "new" }, { kind: "new" }]);
  });

  it("matches each A passage once, to the B passage that overlaps it most", () => {
    const a = [passage(1, "oncall", 0, 1000)];
    // Two small B chunks inside A's one big chunk: the larger overlap takes the match.
    const b = [passage(1, "oncall", 0, 100), passage(2, "oncall", 100, 700)];

    expect(rankMoves(a, b)).toEqual([{ kind: "new" }, { kind: "down", by: 1, from: 1 }]);
  });
});

describe("evidenceLine", () => {
  it("says where the evidence ranks, or that it is missing", () => {
    expect(evidenceLine(4, true)).toBe("evidence at rank 4");
    expect(evidenceLine(null, true)).toBe("evidence not found");
    expect(evidenceLine(null, false)).toBeNull();
  });
});
