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

/** A range of characters in a passage's `excerpt`: `excerpt.slice(start, end)`. */
export const HighlightSchema = z.object({ start: z.number(), end: z.number() });

export const SourceSchema = PassageSchema.extend({
  id: z.number(),
  /**
   * The sentences that support the answer, as ranges of `excerpt`. Left out by `/api/ask` and by
   * answers saved before highlighting existed.
   */
  highlights: z.array(HighlightSchema).optional(),
});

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

// --- Conversations and the answer stream (M5) --------------------------------------------------

export const ConversationSchema = z.object({
  id: z.string(),
  title: z.string().nullable(),
  created_at: z.string(),
  /** The agent waits here for the user's decision. */
  awaiting_approval: z.boolean(),
});

export const ConversationListSchema = z.array(ConversationSchema);

export const TicketDraftSchema = z.object({
  title: z.string(),
  body: z.string(),
  priority: z.enum(["low", "normal", "high"]),
});

/** What a paused run asks to do, or what became of it. Nothing exists unless it is approved. */
export const ApprovalSchema = z.object({
  /** Names this request when deciding: a run may ask more than once. */
  id: z.number(),
  thread_id: z.string(),
  kind: z.enum(["ticket", "memory"]),
  status: z.enum(["pending", "approved", "rejected"]),
  /** The draft of a ticket; null for a memory. */
  ticket: TicketDraftSchema.nullable(),
  /** What would be remembered; null for a ticket. */
  memory: z.string().nullable(),
  /** Only a created ticket has a number. */
  ticket_id: z.number().nullable(),
  drafted_for: z.string(),
  /** Null when it is another user's conversation. */
  conversation_id: z.string().nullable(),
  decided_by: z.string().nullable(),
  reason: z.string().nullable(),
  created_at: z.string(),
  decided_at: z.string().nullable(),
});

export const ApprovalListSchema = z.array(ApprovalSchema);

/** Something the user asked the agent to remember, and approved. */
export const MemorySchema = z.object({
  id: z.number(),
  content: z.string(),
  source: z.string(),
  conversation_title: z.string().nullable(),
  created_at: z.string(),
});

export const MemoryListSchema = z.array(MemorySchema);

/** One tool call of the agent, and its result in one line. */
export const AgentCallSchema = z.object({
  id: z.string(),
  name: z.string(),
  arguments: z.record(z.string(), z.unknown()),
  ok: z.boolean(),
  summary: z.string(),
  duration_ms: z.number(),
  /** A ticket draft. Nothing was created. */
  draft: TicketDraftSchema.nullable(),
});

/** A step of the agent. Its calls ran at the same time. */
export const AgentStepSchema = z.object({
  step: z.number(),
  /** `researcher` or `writer` when a supervisor shares the work; null otherwise. */
  worker: z.string().nullable(),
  calls: z.array(AgentCallSchema),
});

export const MessageSchema = z.object({
  id: z.number(),
  role: z.enum(["user", "assistant"]),
  content: z.string(),
  /** The standalone question a follow-up was rewritten to; null when it was not rewritten. */
  rewrite: z.string().nullable(),
  /** The cited passages of an answer; null for a question, and for answers saved without them. */
  sources: z.array(SourceSchema).nullable(),
  /** Why no answer was written; null when one was. */
  refusal: z.string().nullable(),
  /** The agent's steps; null when plain RAG answered. */
  steps: z.array(AgentStepSchema).nullable(),
  /** What the agent asked approval for while answering, in order. */
  approvals: z.array(ApprovalSchema),
  created_at: z.string(),
});

export const MessageListSchema = z.array(MessageSchema);

/** `rewrite`: only for a follow-up, the question as it was searched. */
export const RewriteEventSchema = z.object({ question: z.string(), rewritten: z.string() });

/** `retrieval`: what was found, and whether the relevance gate let it through to the model. */
export const RetrievalEventSchema = z.object({
  passages: z.array(PassageSchema),
  gate: z.enum(["passed", "refused"]),
  cached: z.boolean(),
});

/** `route`: the agent answers this question, and why. */
export const RouteEventSchema = z.object({ reason: z.string() });

/** `step`: a model call of the agent begins. */
export const StepEventSchema = z.object({ step: z.number(), worker: z.string().nullable() });

/** `approval`: the run waits for a decision. It takes the place of `answer`. */
export const ApprovalEventSchema = z.object({
  message_id: z.number(),
  approval: ApprovalSchema,
  rewrite: z.string().nullable(),
  steps: z.array(AgentStepSchema),
});

/** `tool_call`: the agent asked for a tool; its `tool_result` has the same step and id. */
export const ToolCallEventSchema = z.object({
  step: z.number(),
  id: z.string(),
  name: z.string(),
  arguments: z.record(z.string(), z.unknown()),
});
export const ToolResultEventSchema = AgentCallSchema.extend({ step: z.number() });

/** `token`: a piece of the unchecked preview. */
export const TokenEventSchema = z.object({ text: z.string() });

/** `answer`: the checked answer, which replaces the preview (D24). */
export const AnswerEventSchema = z.object({
  message_id: z.number(),
  answer: z.string(),
  insufficient_evidence: z.boolean(),
  refusal: z.string().nullable(),
  sources: z.array(SourceSchema),
  retrieved: z.array(PassageSchema),
  timings_ms: z.object({
    retrieval: z.number(),
    generation: z.number(),
    first_token: z.number().nullable(),
  }),
  model: z.string().nullable(),
  prompt_version: z.string(),
  cached: z.boolean(),
  rewrite: z.string().nullable(),
  steps: z.array(AgentStepSchema).nullable(),
});

/** `error`: a safe message; the answer will not come. */
export const ErrorEventSchema = z.object({ message: z.string() });

/** `done`: always last. */
export const DoneEventSchema = z.object({});

// --- Chunking lab (M6), admin only ------------------------------------------------------------

export const LabIndexStatusSchema = z.enum(["building", "ready", "retired", "failed"]);

/** IndexResponse: one way of chunking, contextualising and embedding the corpus. */
export const LabIndexSchema = z.object({
  id: z.number(),
  name: z.string(),
  chunker: z.string(),
  chunker_params: z.record(z.string(), z.unknown()),
  contextualizer: z.string(),
  contextualizer_params: z.record(z.string(), z.unknown()),
  embedder_model: z.string(),
  dimension: z.number(),
  status: LabIndexStatusSchema,
  /** The index searches use now. */
  is_active: z.boolean(),
  /** Bumped on activation; BM25 and the answer cache follow it. */
  generation: z.number(),
  chunks: z.number(),
  documents: z.number(),
  /** Documents the active index holds and this one lacks: rebuild it to add them. */
  missing_documents: z.number(),
  created_at: z.string(),
  /** Why a build failed. */
  error: z.string().nullable(),
  build: z.object({
    seconds: z.number().nullable(),
    llm_cost_usd: z.number().nullable(),
    llm_input_tokens: z.number().nullable(),
    llm_output_tokens: z.number().nullable(),
    sentences_embedded: z.number().nullable(),
  }),
  /** The build_index job while it builds. */
  job_id: z.string().nullable(),
});

export const LabIndexListSchema = z.array(LabIndexSchema);

export const LabDocumentSchema = z.object({
  id: z.string(),
  title: z.string(),
  collection: z.string(),
});

export const LabDocumentListSchema = z.array(LabDocumentSchema);

export const LabChunkSchema = z.object({
  ordinal: z.number(),
  /** The text that is cited. */
  text: z.string(),
  /** What the contextualizer added: indexed, never cited. */
  context: z.string().nullable(),
  section_path: z.array(z.string()),
  char_start: z.number(),
  char_end: z.number(),
  token_count: z.number().nullable(),
  /** The cosine distance a semantic chunk was cut at; null for window chunks. */
  cut_distance: z.number().nullable(),
});

export const LabChunkStatsSchema = z.object({
  count: z.number(),
  avg_tokens: z.number().nullable(),
  min_tokens: z.number().nullable(),
  max_tokens: z.number().nullable(),
});

export const LabChunksResponseSchema = z.object({
  document: z.object({
    id: z.string(),
    title: z.string(),
    collection: z.string(),
    length: z.number(),
  }),
  indexes: z.array(
    z.object({
      index_id: z.number(),
      name: z.string(),
      chunks: z.array(LabChunkSchema),
      stats: LabChunkStatsSchema,
    }),
  ),
});

export const ComparePassageSchema = z.object({
  rank: z.number(),
  document_id: z.string(),
  title: z.string(),
  collection: z.string(),
  section: z.string().nullable(),
  char_start: z.number(),
  char_end: z.number(),
  excerpt: z.string(),
  dense_rank: z.number().nullable(),
  sparse_rank: z.number().nullable(),
  rrf_score: z.number(),
  rerank_rank: z.number().nullable(),
  rerank_score: z.number().nullable(),
  /** Matches the evidence pattern. */
  evidence: z.boolean(),
});

export const CompareSideSchema = z.object({
  index_id: z.number(),
  name: z.string(),
  latency_ms: z.number(),
  best_similarity: z.number().nullable(),
  /** The rank of the first passage matching the evidence pattern. */
  evidence_rank: z.number().nullable(),
  passages: z.array(ComparePassageSchema),
});

export const CompareResponseSchema = z.object({ a: CompareSideSchema, b: CompareSideSchema });

// --- Evaluation (lab, admin only) ------------------------------------------------------------

export const EvalGroupSchema = z.object({
  collection: z.string(),
  type: z.string(),
  questions: z.number(),
  correct: z.number(),
  refused: z.number(),
  errors: z.number(),
  context_precision: z.number().nullable(),
  context_recall: z.number().nullable(),
});

export const EvalRunSchema = z.object({
  run: z.string(),
  started_at: z.string(),
  index: z.string().nullable(),
  prompt_version: z.string(),
  model: z.string(),
  corpora_version: z.string().nullable(),
  asked: z.number(),
  questions: z.number(),
  correct: z.number(),
  cost_usd: z.number().nullable(),
  judged_claims: z.number(),
  calibrated: z.boolean(),
  /** Null until the judge is calibrated against hand labels. */
  faithfulness: z.number().nullable(),
  citation_precision: z.number().nullable(),
  groups: z.array(EvalGroupSchema),
});
export const EvalRunListSchema = z.array(EvalRunSchema);

export const EvalResultSchema = z.object({
  id: z.string(),
  collection: z.string(),
  type: z.string(),
  question: z.string(),
  answer: z.string(),
  refusal: z.string().nullable(),
  error: z.string().nullable(),
  correct: z.boolean(),
  missing_facts: z.array(z.string()),
  context_recall: z.number().nullable(),
  suggested_failure: z.string().nullable(),
  label: z.string().nullable(),
});
export const EvalRunDetailSchema = EvalRunSchema.extend({ results: z.array(EvalResultSchema) });

export const LabelClaimSchema = z.object({
  run: z.string(),
  question_id: z.string(),
  question: z.string(),
  claim: z.string(),
  passages: z.array(
    z.object({ id: z.number(), title: z.string(), section: z.string(), text: z.string() }),
  ),
  label: z.string().nullable(),
  note: z.string(),
  /** Null until the claim is labelled, so the verdict can't bias the label. */
  judge: z.object({ label: z.string(), reason: z.string() }).nullable(),
});

export const LabelFailureSchema = z.object({
  run: z.string(),
  question_id: z.string(),
  question: z.string(),
  collection: z.string(),
  type: z.string(),
  answer: z.string(),
  refusal: z.string().nullable(),
  missing_facts: z.array(z.string()),
  context_recall: z.number().nullable(),
  suggested: z.string(),
  label: z.string().nullable(),
  note: z.string(),
});

export const LabelQueueSchema = z.object({
  claims: z.array(LabelClaimSchema),
  failures: z.array(LabelFailureSchema),
});

export const PromptFamilySchema = z.object({
  name: z.string(),
  /** Newest first; the newest is in use. */
  versions: z.array(z.object({ version: z.number(), description: z.string(), text: z.string() })),
});
export const PromptFamilyListSchema = z.array(PromptFamilySchema);
