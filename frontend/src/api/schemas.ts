// Runtime schemas for the API's responses. They mirror backend/src/groundwork/api/schemas.py,
// and the response types in types.ts are inferred from them, so the two cannot disagree.
import { z } from "zod";

export const JobStatusSchema = z.enum([
  "queued",
  "parsing",
  "embedding",
  "indexed",
  "failed",
  "dead",
  "cancelled",
]);

export const HealthSchema = z.object({
  status: z.literal("ok"),
  llm_model: z.string().nullable(),
  embedder: z.string(),
  documents: z.number(),
  chunks: z.number(),
});

export const ClientConfigSchema = z.object({
  upload_types: z.array(z.string()),
  max_upload_mb: z.number(),
});

export const LibraryDocumentSchema = z.object({
  doc_id: z.string(),
  title: z.string(),
  collection_id: z.string(),
  doc_type: z.string(),
  doc_date: z.string().nullable(),
  metadata: z.record(z.string(), z.string()),
  filename: z.string(),
  ingested_at: z.string(),
  chunks: z.number(),
});

export const PassageSchema = z.object({
  doc_id: z.string(),
  title: z.string(),
  collection_id: z.string(),
  doc_type: z.string(),
  doc_date: z.string().nullable(),
  metadata: z.record(z.string(), z.string()),
  /** Headings the passage sits under, outermost first. */
  section_path: z.array(z.string()),
  page: z.number().nullable(),
  excerpt: z.string(),
  chunk_id: z.string(),
  retrieval: z.object({
    dense_rank: z.number().nullable(),
    sparse_rank: z.number().nullable(),
    rrf_score: z.number(),
    /** Rank after cross-encoder re-ranking; null when re-ranking is off. */
    rerank_rank: z.number().nullable(),
  }),
});

export const SourceSchema = PassageSchema.extend({ id: z.number() });

export const AskResponseSchema = z.object({
  answer: z.string(),
  insufficient_evidence: z.boolean(),
  sources: z.array(SourceSchema),
  retrieved: z.array(PassageSchema),
  timings_ms: z.object({ retrieval: z.number(), generation: z.number() }),
});

export const UploadResponseSchema = z.object({
  job_id: z.string(),
  // Null for a new file: it gets its ID once indexed.
  doc_id: z.string().nullable(),
});

export const JobSchema = z.object({
  status: JobStatusSchema,
  progress: z.number(),
  error: z.string().nullable(),
  chunks: z.number().nullable(),
});

export const UserSchema = z.object({
  user_id: z.string(),
  display_name: z.string(),
  groups: z.array(z.string()),
});
