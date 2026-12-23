// How evaluation runs, failures and prompts read on the lab's screens.
import type { EvalResult } from "@/api/types";

/** The handoff's failure taxonomy (section 6, M7), in the order the pipeline fails. */
export const FAILURE_LABELS: Record<string, string> = {
  corpus_missing: "Corpus missing",
  bad_chunking: "Bad chunking",
  retrieval_miss: "Retrieval miss",
  reranking_miss: "Re-ranking miss",
  context_noise: "Context noise",
  generation_error: "Generation error",
  unfaithful_claim: "Unfaithful claim",
  bad_citation: "Bad citation",
  failed_to_abstain: "Failed to abstain",
};

export const CLAIM_LABELS: Record<string, string> = {
  supported: "Supported",
  partial: "Partly",
  unsupported: "Unsupported",
};

export function labelText(label: string): string {
  return FAILURE_LABELS[label] ?? CLAIM_LABELS[label] ?? label;
}

/** "multi_hop" reads "multi hop". */
export function typeText(type: string): string {
  return type.replaceAll("_", " ");
}

export function scoreText(value: number | null): string {
  return value === null ? "—" : value.toFixed(2);
}

export function refusalText(refusal: string): string {
  return `Refused (${refusal.replaceAll("_", " ")})`;
}

export function outcomeText(result: EvalResult): string {
  if (result.error) return "Error";
  if (result.refusal) return refusalText(result.refusal);
  return result.correct ? "Answered" : "Wrong";
}

export interface DiffLine {
  kind: "same" | "added" | "removed";
  text: string;
}

/** A line diff by longest common subsequence: prompts are tens of lines, so quadratic is fine. */
export function diffLines(before: string, after: string): DiffLine[] {
  const a = before.split("\n");
  const b = after.split("\n");
  const common = Array.from({ length: a.length + 1 }, () => new Array<number>(b.length + 1).fill(0));
  for (let i = a.length - 1; i >= 0; i--) {
    for (let j = b.length - 1; j >= 0; j--) {
      common[i][j] =
        a[i] === b[j] ? common[i + 1][j + 1] + 1 : Math.max(common[i + 1][j], common[i][j + 1]);
    }
  }
  const lines: DiffLine[] = [];
  let i = 0;
  let j = 0;
  while (i < a.length || j < b.length) {
    if (i < a.length && j < b.length && a[i] === b[j]) {
      lines.push({ kind: "same", text: a[i] });
      i++;
      j++;
    } else if (i < a.length && (j === b.length || common[i + 1][j] >= common[i][j + 1])) {
      lines.push({ kind: "removed", text: a[i++] });
    } else {
      lines.push({ kind: "added", text: b[j++] });
    }
  }
  return lines;
}
