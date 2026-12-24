// Response types are inferred from the runtime schemas in schemas.ts. Request types are written
// here: the client builds them, so there is nothing to check at runtime.
import type { z } from "zod";

import type {
  AgentCallSchema,
  AgentStepSchema,
  ApprovalEventSchema,
  ApprovalSchema,
  MemorySchema,
  TicketDraftSchema,
  ToolCallEventSchema,
  ToolResultEventSchema,
  AnswerEventSchema,
  AskResponseSchema,
  ConversationSchema,
  HighlightSchema,
  MessageSchema,
  RetrievalEventSchema,
  RewriteEventSchema,
  BulkDeleteResponseSchema,
  ClientConfigSchema,
  CollectionSchema,
  ComparePassageSchema,
  CompareResponseSchema,
  CompareSideSchema,
  DocumentDetailSchema,
  LabChunkSchema,
  LabChunksResponseSchema,
  LabChunkStatsSchema,
  LabDocumentSchema,
  LabIndexSchema,
  EvalResultSchema,
  EvalRunDetailSchema,
  EvalRunSchema,
  LabelClaimSchema,
  LabelFailureSchema,
  LabelQueueSchema,
  PromptFamilySchema,
  LabIndexStatusSchema,
  HealthSchema,
  JobSchema,
  JobStatusSchema,
  LibraryDocumentSchema,
  LibraryFacetsSchema,
  PassageSchema,
  SourceSchema,
  UploadResponseSchema,
  UserSchema,
} from "./schemas";

export type JobStatus = z.infer<typeof JobStatusSchema>;

export type Health = z.infer<typeof HealthSchema>;
export type ClientConfig = z.infer<typeof ClientConfigSchema>;
export type LibraryDocument = z.infer<typeof LibraryDocumentSchema>;
export type DocumentDetail = z.infer<typeof DocumentDetailSchema>;
export type BulkDeleteResponse = z.infer<typeof BulkDeleteResponseSchema>;
export type LibraryFacets = z.infer<typeof LibraryFacetsSchema>;
export type Collection = z.infer<typeof CollectionSchema>;
export type Passage = z.infer<typeof PassageSchema>;
export type Source = z.infer<typeof SourceSchema>;
export type Highlight = z.infer<typeof HighlightSchema>;
export type Conversation = z.infer<typeof ConversationSchema>;
export type Message = z.infer<typeof MessageSchema>;
export type RewriteEvent = z.infer<typeof RewriteEventSchema>;
export type RetrievalEvent = z.infer<typeof RetrievalEventSchema>;
export type AnswerEvent = z.infer<typeof AnswerEventSchema>;

/** One event of POST /api/conversations/{id}/ask/stream, in the order the server sends them. */
export type AgentCall = z.infer<typeof AgentCallSchema>;
export type Approval = z.infer<typeof ApprovalSchema>;
export type ApprovalEvent = z.infer<typeof ApprovalEventSchema>;
export type UserMemory = z.infer<typeof MemorySchema>;
export type AgentStep = z.infer<typeof AgentStepSchema>;
export type TicketDraft = z.infer<typeof TicketDraftSchema>;
export type ToolCallEvent = z.infer<typeof ToolCallEventSchema>;
export type ToolResultEvent = z.infer<typeof ToolResultEventSchema>;
export type StreamEvent =
  | { type: "rewrite"; data: RewriteEvent }
  | { type: "retrieval"; data: RetrievalEvent }
  | { type: "route"; data: { reason: string } }
  | { type: "approval"; data: ApprovalEvent }
  | { type: "approved"; data: Approval }
  | { type: "step"; data: { step: number; worker: string | null } }
  | { type: "tool_call"; data: ToolCallEvent }
  | { type: "tool_result"; data: ToolResultEvent }
  | { type: "token"; data: { text: string } }
  | { type: "answer"; data: AnswerEvent }
  | { type: "error"; data: { message: string } }
  | { type: "done"; data: Record<string, never> };
export type AskResponse = z.infer<typeof AskResponseSchema>;
export type UploadResponse = z.infer<typeof UploadResponseSchema>;
export type Job = z.infer<typeof JobSchema>;
export type User = z.infer<typeof UserSchema>;

/** A page of the library: the rows, and how many match before paging (`X-Total-Count`). */
export interface DocumentPage {
  items: LibraryDocument[];
  total: number;
}

/** The backend's sort fields; `-` first for descending. */
export type DocumentSort =
  | "title"
  | "-title"
  | "ingested_at"
  | "-ingested_at"
  | "doc_date"
  | "-doc_date";

/** Query parameters of GET /api/documents. Empty lists and undefined values are left out. */
export interface DocumentListParams {
  collection?: string[];
  doc_type?: string[];
  /** Only the user's own uploads. */
  mine?: boolean;
  owner?: string;
  access_group?: string[];
  /** Inclusive ISO dates. */
  date_from?: string;
  date_to?: string;
  format?: string[];
  /** Text in the title or file name. */
  q?: string;
  sort?: DocumentSort;
  offset?: number;
  limit?: number;
}

/** PATCH /api/documents/{id}. Fields left out stay as they are. */
export interface DocumentPatch {
  title?: string;
  doc_type?: string;
  /** An ISO date. */
  doc_date?: string;
  /** From the editor's own groups (GET /api/me). Empty: only the editor. */
  access_groups?: string[];
}

export interface JobListParams {
  status?: JobStatus[];
  limit?: number;
}

export interface AskFilters {
  collections?: string[];
  doc_types?: string[];
  /** Inclusive ISO dates. Undated documents never match a range. */
  date_from?: string;
  date_to?: string;
  /** Every key must have exactly this value in the document's metadata. */
  metadata?: Record<string, string>;
}

export interface AskRequest {
  question: string;
  filters?: AskFilters;
  top_k?: number;
  /** Left out, a small model chooses between one search and the agent. */
  mode?: "auto" | "rag" | "agent";
}

export interface UploadTags {
  collection: string;
  doc_type: string;
  /** An ISO date, or "" for none. */
  doc_date: string;
  /** Groups that may read it, from the uploader's own. Empty or left out: only the uploader. */
  access_groups?: string[];
}

// --- Chunking lab (M6) -------------------------------------------------------------------------

export type LabIndexStatus = z.infer<typeof LabIndexStatusSchema>;
export type LabIndex = z.infer<typeof LabIndexSchema>;
export type LabDocument = z.infer<typeof LabDocumentSchema>;
export type LabChunk = z.infer<typeof LabChunkSchema>;
export type LabChunkStats = z.infer<typeof LabChunkStatsSchema>;
export type LabChunksResponse = z.infer<typeof LabChunksResponseSchema>;
export type ComparePassage = z.infer<typeof ComparePassageSchema>;
export type CompareSide = z.infer<typeof CompareSideSchema>;
export type CompareResponse = z.infer<typeof CompareResponseSchema>;

export type ChunkerName = "window" | "semantic";
export type ContextualizerName = "none" | "header" | "llm" | "header+llm";

/** POST /api/lab/indexes. The embedder is always the configured one. */
export interface NewIndexRequest {
  chunker: ChunkerName;
  chunker_params: Record<string, unknown>;
  contextualizer: ContextualizerName;
  contextualizer_params: Record<string, unknown>;
  /** Left out: the server names it from the spec. */
  name?: string;
}

export type CompareMode = "reranked" | "hybrid" | "dense" | "sparse";

/** POST /api/lab/compare. */
export interface CompareRequest {
  question: string;
  index_a: number;
  index_b: number;
  /** Search with this user's access, not the admin's. */
  as_user: string;
  mode: CompareMode;
  /** A pattern the evidence passage matches. */
  evidence?: string;
  top_k?: number;
}

export type EvalRun = z.infer<typeof EvalRunSchema>;
export type EvalResult = z.infer<typeof EvalResultSchema>;
export type EvalRunDetail = z.infer<typeof EvalRunDetailSchema>;
export type LabelClaim = z.infer<typeof LabelClaimSchema>;
export type LabelFailure = z.infer<typeof LabelFailureSchema>;
export type LabelQueue = z.infer<typeof LabelQueueSchema>;
export type PromptFamily = z.infer<typeof PromptFamilySchema>;

export interface LabelRequest {
  kind: "claim" | "failure";
  run: string;
  question_id: string;
  claim?: string;
  label: string;
  note?: string;
}
