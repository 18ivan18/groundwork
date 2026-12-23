// The lab's URL state: a comparison or a chunk view can be linked, from a pull request say.
import { z } from "zod";

import type { CompareMode } from "@/api/types";

export const COMPARE_MODES: CompareMode[] = ["reranked", "hybrid", "dense", "sparse"];

const indexId = z.coerce.number().int().positive().optional().catch(undefined);
const text = z.string().optional().catch(undefined);

const CompareSearchSchema = z.object({
  /** The question; the comparison runs once it is set. */
  q: text,
  /** The user whose access the search uses. */
  as: text,
  mode: z.enum(COMPARE_MODES).optional().catch(undefined),
  a: indexId,
  b: indexId,
  evidence: text,
});

export type CompareSearch = z.infer<typeof CompareSearchSchema>;

export function parseCompareSearch(raw: unknown): CompareSearch {
  return CompareSearchSchema.parse(raw);
}

const ChunksSearchSchema = z.object({
  doc: text,
  a: indexId,
  b: indexId,
});

export type ChunksSearch = z.infer<typeof ChunksSearchSchema>;

export function parseChunksSearch(raw: unknown): ChunksSearch {
  return ChunksSearchSchema.parse(raw);
}

/** The run whose failures are listed; the newest without one. */
const EvalsSearchSchema = z.object({ run: text });
export type EvalsSearch = z.infer<typeof EvalsSearchSchema>;
export function parseEvalsSearch(raw: unknown): EvalsSearch {
  return EvalsSearchSchema.parse(raw);
}

const LabellingSearchSchema = z.object({
  tab: z.enum(["claims", "failures"]).optional().catch(undefined),
});
export type LabellingSearch = z.infer<typeof LabellingSearchSchema>;
export function parseLabellingSearch(raw: unknown): LabellingSearch {
  return LabellingSearchSchema.parse(raw);
}

const PromptsSearchSchema = z.object({ name: text });
export type PromptsSearch = z.infer<typeof PromptsSearchSchema>;
export function parsePromptsSearch(raw: unknown): PromptsSearch {
  return PromptsSearchSchema.parse(raw);
}
