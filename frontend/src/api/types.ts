// Response types are inferred from the runtime schemas in schemas.ts. Request types are written
// here: the client builds them, so there is nothing to check at runtime.
import type { z } from "zod";

import type {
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
  DocumentDetailSchema,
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
export type StreamEvent =
  | { type: "rewrite"; data: RewriteEvent }
  | { type: "retrieval"; data: RetrievalEvent }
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
}

export interface UploadTags {
  collection: string;
  doc_type: string;
  /** An ISO date, or "" for none. */
  doc_date: string;
  /** Groups that may read it, from the uploader's own. Empty or left out: only the uploader. */
  access_groups?: string[];
}
