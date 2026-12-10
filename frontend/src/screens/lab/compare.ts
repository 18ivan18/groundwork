// Compare's logic, kept out of the components: how passages in B relate to those in A.
import type { ComparePassage } from "@/api/types";

/**
 * Where a passage of B was in A. Chunk ids differ between indexes, so a passage is "the same" as
 * one in A when it is from the same document and their character ranges overlap.
 */
export type RankMove =
  | { kind: "new" }
  | { kind: "up" | "down" | "same"; by: number; from: number };

function overlap(a: ComparePassage, b: ComparePassage): number {
  if (a.document_id !== b.document_id) return 0;
  return Math.max(0, Math.min(a.char_end, b.char_end) - Math.max(a.char_start, b.char_start));
}

/**
 * One move per passage of B, in B's order. Each passage of A matches at most one of B: pairs are
 * taken largest overlap first, so two small chunks inside one big one match it only once.
 */
export function rankMoves(a: ComparePassage[], b: ComparePassage[]): RankMove[] {
  const pairs: { ai: number; bi: number; size: number }[] = [];
  a.forEach((pa, ai) =>
    b.forEach((pb, bi) => {
      const size = overlap(pa, pb);
      if (size > 0) pairs.push({ ai, bi, size });
    }),
  );
  // Largest overlap first; on a tie, the pair whose ranks are closest.
  pairs.sort(
    (x, y) =>
      y.size - x.size ||
      Math.abs(a[x.ai].rank - b[x.bi].rank) - Math.abs(a[y.ai].rank - b[y.bi].rank),
  );

  const matchOfB = new Map<number, number>();
  const usedA = new Set<number>();
  for (const { ai, bi } of pairs) {
    if (usedA.has(ai) || matchOfB.has(bi)) continue;
    usedA.add(ai);
    matchOfB.set(bi, ai);
  }

  return b.map((pb, bi) => {
    const ai = matchOfB.get(bi);
    if (ai === undefined) return { kind: "new" };
    const from = a[ai].rank;
    const by = Math.abs(from - pb.rank);
    return { kind: from > pb.rank ? "up" : from < pb.rank ? "down" : "same", by, from };
  });
}

/** The evidence part of a side's summary; null when no pattern was given. */
export function evidenceLine(evidenceRank: number | null, patternGiven: boolean): string | null {
  if (!patternGiven) return null;
  return evidenceRank === null ? "evidence not found" : `evidence at rank ${evidenceRank}`;
}
