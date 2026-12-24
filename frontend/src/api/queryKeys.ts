// Every TanStack Query key in the app comes from here, so invalidation can target a whole family:
// `queryClient.invalidateQueries({ queryKey: queryKeys.documents.all() })` refreshes every
// document list and detail. Switching user clears the whole cache, so keys don't name the user.
import type { CompareRequest, DocumentListParams, JobListParams } from "./types";

export const queryKeys = {
  health: () => ["health"] as const,
  config: () => ["config"] as const,
  me: () => ["me"] as const,
  users: () => ["users"] as const,
  collections: () => ["collections"] as const,
  libraryFacets: () => ["library", "facets"] as const,
  documents: {
    all: () => ["documents"] as const,
    lists: () => ["documents", "list"] as const,
    list: (params: DocumentListParams = {}) => ["documents", "list", params] as const,
    details: () => ["documents", "detail"] as const,
    detail: (docId: string) => ["documents", "detail", docId] as const,
  },
  conversations: {
    all: () => ["conversations"] as const,
    list: () => ["conversations", "list"] as const,
    messages: (conversationId: string) => ["conversations", "messages", conversationId] as const,
  },
  tickets: () => ["tickets"] as const,
  memories: () => ["memories"] as const,
  jobs: {
    all: () => ["jobs"] as const,
    lists: () => ["jobs", "list"] as const,
    list: (params: JobListParams = {}) => ["jobs", "list", params] as const,
    detail: (jobId: string) => ["jobs", "detail", jobId] as const,
  },
  lab: {
    all: () => ["lab"] as const,
    indexes: () => ["lab", "indexes"] as const,
    documents: () => ["lab", "documents"] as const,
    chunks: (documentId: string, indexIds: number[]) =>
      ["lab", "chunks", documentId, indexIds] as const,
    evals: () => ["lab", "evals"] as const,
    evalRun: (run: string) => ["lab", "evals", run] as const,
    labels: () => ["lab", "labels"] as const,
    prompts: () => ["lab", "prompts"] as const,
    compare: (body: CompareRequest) => ["lab", "compare", body] as const,
  },
};
