import type {
  Approval,
  AnswerEvent,
  AskResponse,
  Conversation,
  Message,
  DocumentDetail,
  Job,
  LabIndex,
  LibraryDocument,
  Passage,
  Source,
  User,
} from "@/api/types";

export function makePassage(number: number): Passage {
  return {
    doc_id: "doc",
    title: "ACME Corp · Form 10-K",
    collection_id: "sec-10k",
    doc_type: "10-K",
    doc_date: "2025-09-27",
    metadata: { company: "ACME Corp", ticker: "ACME" },
    section_path: ["Item 1 — Business"],
    page: null,
    excerpt: `Anvil fact ${number}.`,
    chunk_id: `doc:${number}`,
    retrieval: { dense_rank: number, sparse_rank: null, rrf_score: 0.0323, rerank_rank: number },
  };
}

export function makeSource(id: number): Source {
  return { ...makePassage(id), id };
}

export function makeResponse(overrides: Partial<AskResponse> = {}): AskResponse {
  return {
    answer: "ACME sells anvils [1]. They are heavy [2].",
    insufficient_evidence: false,
    sources: [makeSource(1), makeSource(2)],
    retrieved: [makePassage(1), makePassage(2), makePassage(3)],
    timings_ms: { retrieval: 12, generation: 340 },
    ...overrides,
  };
}

// Library fixtures: fictional Northwind documents (the one corpus allowed invented content).

export function makeDocument(overrides: Partial<LibraryDocument> = {}): LibraryDocument {
  return {
    doc_id: "doc-1",
    title: "Expense policy",
    collection_id: "northwind",
    doc_type: "policy",
    doc_date: "2026-03-01",
    metadata: {},
    filename: "expense-policy.md",
    format: "md",
    access_groups: ["hr"],
    owner_id: null,
    ingested_at: "2026-03-02T09:30:00Z",
    chunks: 14,
    ...overrides,
  };
}

export function makeJob(overrides: Partial<Job> = {}): Job {
  return {
    job_id: "job-1",
    kind: "ingest_document",
    owner_id: "alice",
    filename: "notes.md",
    doc_id: null,
    status: "queued",
    progress: 0,
    attempts: 0,
    max_attempts: 3,
    error: null,
    chunks: null,
    cancel_requested: false,
    created_at: "2026-03-02T09:30:00Z",
    updated_at: "2026-03-02T09:30:00Z",
    ...overrides,
  };
}

export function makeDocumentDetail(overrides: Partial<DocumentDetail> = {}): DocumentDetail {
  return {
    ...makeDocument(),
    indexes: ["window-400-header"],
    jobs: [],
    can_edit: false,
    can_delete: false,
    downloadable: true,
    ...overrides,
  };
}

// Chat fixtures: fictional Northwind policies (the one corpus allowed invented content).

export const HOTEL_EXCERPT =
  "Employees book accommodation through the travel portal. Hotel costs are reimbursed up to " +
  "150 EUR per night. Breakfast is included where the hotel offers it.";

export function makeNorthwindSource(id: number, overrides: Partial<Source> = {}): Source {
  return {
    doc_id: `nw-${id}`,
    title: id === 1 ? "Expense policy" : `Northwind policy ${id}`,
    collection_id: "northwind",
    doc_type: "policy",
    doc_date: "2026-03-01",
    metadata: {},
    section_path: ["Travel", "Accommodation"],
    page: null,
    excerpt: id === 1 ? HOTEL_EXCERPT : `Northwind passage ${id}.`,
    chunk_id: `nw-${id}:0`,
    retrieval: { dense_rank: id, sparse_rank: id, rrf_score: 0.03, rerank_rank: id },
    id,
    highlights: [],
    ...overrides,
  };
}

/** The same passage without its citation number. */
export function asPassage(source: Source): Passage {
  const passage: Partial<Source> = { ...source };
  delete passage.id;
  delete passage.highlights;
  return passage as Passage;
}

export function makeAnswerEvent(overrides: Partial<AnswerEvent> = {}): AnswerEvent {
  const sources = [makeNorthwindSource(1), makeNorthwindSource(2)];
  return {
    message_id: 2,
    answer: "A hotel night is reimbursed up to 150 EUR [1]. Bookings above it need approval [2].",
    insufficient_evidence: false,
    refusal: null,
    sources,
    retrieved: sources.map(asPassage),
    timings_ms: { retrieval: 40, generation: 900, first_token: 300 },
    model: "fake-small",
    prompt_version: "answer-5",
    cached: false,
    rewrite: null,
    steps: null,
    ...overrides,
  };
}

export function makeConversation(overrides: Partial<Conversation> = {}): Conversation {
  return {
    id: "c-1",
    title: "Hotel limits on business trips",
    created_at: "2026-03-02T09:30:00Z",
    awaiting_approval: false,
    ...overrides,
  };
}

/** A ticket that waits for hana's decision. */
export function makeApproval(overrides: Partial<Approval> = {}): Approval {
  return {
    id: 11,
    thread_id: "t-1",
    kind: "ticket",
    status: "pending",
    ticket: {
      title: "Update hotel limits in the expense tool",
      body: "Raise the nightly limit from 120 to 150 EUR.",
      priority: "normal",
    },
    memory: null,
    ticket_id: null,
    drafted_for: "hana",
    conversation_id: "c-1",
    decided_by: null,
    reason: null,
    created_at: "2026-03-02T09:31:00Z",
    decided_at: null,
    ...overrides,
  };
}

export function makeMessage(overrides: Partial<Message> = {}): Message {
  return {
    id: 1,
    role: "user",
    content: "How much can I spend on a hotel night?",
    rewrite: null,
    sources: null,
    refusal: null,
    steps: null,
    approvals: [],
    created_at: "2026-03-02T09:30:00Z",
    ...overrides,
  };
}

// Lab fixtures: illustrative numbers, not measured results.

export function makeLabIndex(overrides: Partial<LabIndex> = {}): LabIndex {
  return {
    id: 1,
    name: "window-400-header",
    chunker: "window",
    chunker_params: { chunk_tokens: 400, chunk_overlap: 60 },
    contextualizer: "header",
    contextualizer_params: {},
    embedder_model: "BAAI/bge-small-en-v1.5",
    dimension: 384,
    status: "ready",
    is_active: false,
    generation: 1,
    chunks: 9870,
    documents: 120,
    missing_documents: 0,
    created_at: "2026-11-02T09:30:00Z",
    error: null,
    build: {
      seconds: 370,
      llm_cost_usd: null,
      llm_input_tokens: null,
      llm_output_tokens: null,
      sentences_embedded: null,
    },
    job_id: null,
    ...overrides,
  };
}

/** The demo users of backend/conf/users.yaml. */
export const USERS: User[] = [
  { user_id: "alice", display_name: "Alice", groups: ["everyone"] },
  { user_id: "hana", display_name: "Hana (HR)", groups: ["everyone", "hr"] },
  { user_id: "filip", display_name: "Filip (Finance)", groups: ["everyone", "finance"] },
  { user_id: "admin", display_name: "Admin", groups: ["admin", "everyone", "finance", "hr"] },
];
