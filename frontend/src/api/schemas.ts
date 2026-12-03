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
  /** Counts over every user's documents: null except for admins (rule 8). */
  documents: z.number().nullable(),
  chunks: z.number().nullable(),
  /** The name of the chunk index searches use; null before one is built. */
  active_index: z.string().nullable(),
});

export const ClientConfigSchema = z.object({
  upload_types: z.array(z.string()),
  max_upload_mb: z.number(),
});

/** DocumentResponse: one row of the library. */
export const LibraryDocumentSchema = z.object({
  doc_id: z.string(),
  title: z.string(),
  collection_id: z.string(),
  doc_type: z.string(),
  doc_date: z.string().nullable(),
  metadata: z.record(z.string(), z.string()),
  filename: z.string(),
  /** The file format, such as `md` or `pdf`. */
  format: z.string(),
  /** Groups whose members may read it. Empty: only its owner. */
  access_groups: z.array(z.string()),
  /** Who uploaded it; null for the demo corpora. */
  owner_id: z.string().nullable(),
  ingested_at: z.string(),
  chunks: z.number(),
});

export const DocumentListSchema = z.array(LibraryDocumentSchema);

export const JobSchema = z.object({
  job_id: z.string(),
  kind: z.string(),
  owner_id: z.string().nullable(),
  /** Shown to the job's owner and admins only. */
  filename: z.string().nullable(),
  /** Shown to the job's owner and admins only. */
  doc_id: z.string().nullable(),
  status: JobStatusSchema,
  progress: z.number(),
  attempts: z.number(),
  max_attempts: z.number(),
  error: z.string().nullable(),
  chunks: z.number().nullable(),
  cancel_requested: z.boolean(),
  created_at: z.string(),
  updated_at: z.string(),
});

export const JobListSchema = z.array(JobSchema);

/** DocumentDetailResponse: a document with its indexes, jobs and what the user may do. */
export const DocumentDetailSchema = LibraryDocumentSchema.extend({
  indexes: z.array(z.string()),
  /** Newest first. */
  jobs: z.array(JobSchema),
  can_edit: z.boolean(),
  can_delete: z.boolean(),
  downloadable: z.boolean(),
});

export const BulkDeleteResponseSchema = z.object({
  deleted: z.array(z.string()),
  /** Ids this user may not delete. Nothing says which of them exist. */
  not_found: z.array(z.string()),
});

/** The values the library's filters offer, from documents the user can see. */
export const LibraryFacetsSchema = z.object({
  collections: z.array(z.string()),
  doc_types: z.array(z.string()),
  formats: z.array(z.string()),
  access_groups: z.array(z.string()),
  owners: z.array(z.string()),
});

export const CollectionSchema = z.object({
  id: z.string(),
  name: z.string(),
  description: z.string().nullable(),
  /** The demo corpora: only an admin may change them. */
  protected: z.boolean(),
});

export const CollectionListSchema = z.array(CollectionSchema);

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

export const UserSchema = z.object({
  user_id: z.string(),
  display_name: z.string(),
  groups: z.array(z.string()),
});

export const UserListSchema = z.array(UserSchema);
