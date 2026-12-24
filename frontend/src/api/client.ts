// Typed functions for every API endpoint. Each sends the current user's `X-User` header and
// checks the response body against its zod schema in schemas.ts. Screens call these through
// TanStack Query with the keys in queryKeys.ts.
import type { z } from "zod";

import { currentUser } from "@/lib/currentUser";

import {
  AnswerEventSchema,
  ApprovalEventSchema,
  ApprovalListSchema,
  ApprovalSchema,
  AskResponseSchema,
  BulkDeleteResponseSchema,
  ClientConfigSchema,
  CollectionListSchema,
  CompareResponseSchema,
  ConversationListSchema,
  ConversationSchema,
  DocumentDetailSchema,
  DocumentListSchema,
  DoneEventSchema,
  ErrorEventSchema,
  EvalRunDetailSchema,
  EvalRunListSchema,
  HealthSchema,
  JobListSchema,
  JobSchema,
  LabChunksResponseSchema,
  LabDocumentListSchema,
  LabIndexListSchema,
  LabIndexSchema,
  LabelQueueSchema,
  LibraryDocumentSchema,
  LibraryFacetsSchema,
  MemoryListSchema,
  MessageListSchema,
  PromptFamilyListSchema,
  RetrievalEventSchema,
  RouteEventSchema,
  StepEventSchema,
  ToolCallEventSchema,
  ToolResultEventSchema,
  RewriteEventSchema,
  TokenEventSchema,
  UploadResponseSchema,
  UserListSchema,
  UserSchema,
} from "./schemas";
import { SseParser, type SseMessage } from "./sse";
import type {
  Approval,
  UserMemory,
  AskRequest,
  AskResponse,
  BulkDeleteResponse,
  ClientConfig,
  Collection,
  CompareRequest,
  CompareResponse,
  Conversation,
  LabChunksResponse,
  LabDocument,
  LabIndex,
  LabelQueue,
  LabelRequest,
  EvalRun,
  EvalRunDetail,
  PromptFamily,
  NewIndexRequest,
  Message,
  StreamEvent,
  DocumentDetail,
  DocumentListParams,
  DocumentPage,
  DocumentPatch,
  Health,
  Job,
  JobListParams,
  LibraryDocument,
  LibraryFacets,
  UploadResponse,
  UploadTags,
  User,
} from "./types";

const NETWORK_ERROR = "Could not reach the server. Check that the API is running.";
const INVALID_INPUT = "Please check what you entered and try again.";

/**
 * A failed request. `message` is always safe and useful to show to the user. `detail` is the
 * server's own `detail` string when it sent one. `status` is 0 when the server could not be
 * reached.
 */
export class ApiError extends Error {
  status: number;
  detail: string | null;

  constructor(status: number, message: string, detail: string | null = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }

  /** The thing does not exist, or this user may not see it: the API does not say which. */
  get isNotFound(): boolean {
    return this.status === 404;
  }

  /** The request never reached the server. */
  get isNetworkError(): boolean {
    return this.status === 0;
  }
}

export function isNotFoundError(error: unknown): boolean {
  return error instanceof ApiError && error.isNotFound;
}

async function errorFrom(response: Response): Promise<ApiError> {
  const fallback = `The server could not handle the request (status ${response.status}).`;
  try {
    const body: unknown = await response.json();
    const detail = (body as { detail?: unknown }).detail;
    if (typeof detail === "string") return new ApiError(response.status, detail, detail);
    // FastAPI's own validation errors are a list written for developers.
    if (Array.isArray(detail)) return new ApiError(response.status, INVALID_INPUT);
    return new ApiError(response.status, fallback);
  } catch {
    // A proxy in front of the API can answer with an HTML error page.
    return new ApiError(response.status, fallback);
  }
}

/**
 * Check a response body against its schema. A mismatch is logged rather than thrown: the body is
 * still used as it is, so a harmless change on the server, such as a new field, warns a developer
 * in the console without breaking the page.
 */
function checked<S extends z.ZodType>(path: string, schema: S, body: unknown): z.infer<S> {
  const result = schema.safeParse(body);
  if (result.success) return result.data;
  console.warn(`Unexpected response from /api${path}`, result.error.issues);
  return body as z.infer<S>;
}

/** Send a request as the current user. Resolves only for a 2xx response. */
async function send(path: string, init?: RequestInit): Promise<Response> {
  let response: Response;
  try {
    const headers = new Headers(init?.headers);
    headers.set("X-User", currentUser());
    response = await fetch(`/api${path}`, { ...init, headers });
  } catch (error) {
    // The caller cancelled: let them see their own AbortError.
    if (init?.signal?.aborted) throw error;
    throw new ApiError(0, NETWORK_ERROR);
  }
  if (!response.ok) throw await errorFrom(response);
  return response;
}

async function readJson(response: Response): Promise<unknown> {
  try {
    return await response.json();
  } catch {
    throw new ApiError(response.status, "The server sent a response that could not be read.");
  }
}

async function request<S extends z.ZodType>(
  path: string,
  schema: S,
  init?: RequestInit,
): Promise<z.infer<S>> {
  const response = await send(path, init);
  return checked(path, schema, await readJson(response));
}

function jsonBody(method: string, body: unknown): RequestInit {
  return {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
}

/** A query string from params: lists repeat their key, and empty values are left out. */
export function queryString(params: object): string {
  const search = new URLSearchParams();
  for (const [key, value] of Object.entries(params) as [string, unknown][]) {
    if (value === undefined || value === null || value === "" || value === false) continue;
    const values: unknown[] = Array.isArray(value) ? value : [value];
    for (const item of values) search.append(key, String(item));
  }
  const text = search.toString();
  return text ? `?${text}` : "";
}

const id = encodeURIComponent;

// --- Service and users ---------------------------------------------------------------------

export function getHealth(): Promise<Health> {
  return request("/health", HealthSchema);
}

export function getConfig(): Promise<ClientConfig> {
  return request("/config", ClientConfigSchema);
}

/** Every demo user, for the user switcher. Open to anyone. */
export function getUsers(): Promise<User[]> {
  return request("/users", UserListSchema);
}

/** The current user and their groups. */
export function getMe(): Promise<User> {
  return request("/me", UserSchema);
}

// --- Library ---------------------------------------------------------------------------------

/** A page of the documents the user can see. */
export async function listDocuments(params: DocumentListParams = {}): Promise<DocumentPage> {
  const path = `/documents${queryString(params)}`;
  const response = await send(path);
  const items = checked(path, DocumentListSchema, await readJson(response));
  const header = Number(response.headers.get("X-Total-Count"));
  return { items, total: Number.isFinite(header) && header >= items.length ? header : items.length };
}

/** A document's details. A document the user can't see is a 404, the same as a missing one. */
export function getDocument(docId: string): Promise<DocumentDetail> {
  return request(`/documents/${id(docId)}`, DocumentDetailSchema);
}

export function updateDocument(docId: string, patch: DocumentPatch): Promise<LibraryDocument> {
  return request(`/documents/${id(docId)}`, LibraryDocumentSchema, jsonBody("PATCH", patch));
}

export async function deleteDocument(docId: string): Promise<void> {
  await send(`/documents/${id(docId)}`, { method: "DELETE" });
}

/** Deletes those the user may and lists the rest as not found, without saying which exist. */
export function deleteDocuments(docIds: string[]): Promise<BulkDeleteResponse> {
  return request("/documents/delete", BulkDeleteResponseSchema, jsonBody("POST", { doc_ids: docIds }));
}

export function uploadDocument(file: File, tags: UploadTags): Promise<UploadResponse> {
  const form = new FormData();
  form.append("file", file);
  form.append("collection", tags.collection);
  form.append("doc_type", tags.doc_type);
  // The API parses this field as a date, so an empty string would be rejected.
  if (tags.doc_date) form.append("doc_date", tags.doc_date);
  for (const group of tags.access_groups ?? []) form.append("access_groups", group);
  return request("/documents", UploadResponseSchema, { method: "POST", body: form });
}

export function getLibraryFacets(): Promise<LibraryFacets> {
  return request("/library/facets", LibraryFacetsSchema);
}

export function getCollections(): Promise<Collection[]> {
  return request("/collections", CollectionListSchema);
}

/** The file name from a Content-Disposition header, if it names one. */
export function filenameFromDisposition(header: string | null): string | null {
  if (!header) return null;
  const encoded = /filename\*=(?:UTF-8'')?([^;]+)/i.exec(header);
  if (encoded) {
    try {
      return decodeURIComponent(encoded[1].trim().replace(/^"|"$/g, ""));
    } catch {
      // Fall through to the plain form.
    }
  }
  const plain = /filename="?([^";]+)"?/i.exec(header);
  return plain ? plain[1].trim() : null;
}

/**
 * Fetch a document's original file. A bare link can't send `X-User`, so the file is fetched and
 * handed over as a blob.
 */
export async function fetchDocumentFile(
  docId: string,
): Promise<{ blob: Blob; filename: string | null }> {
  const response = await send(`/documents/${id(docId)}/file`);
  const filename = filenameFromDisposition(response.headers.get("Content-Disposition"));
  return { blob: await response.blob(), filename };
}

/** Download a document's original file to the user's computer. */
export async function downloadDocument(docId: string, fallbackName: string): Promise<void> {
  const { blob, filename } = await fetchDocumentFile(docId);
  const url = URL.createObjectURL(blob);
  try {
    const link = document.createElement("a");
    link.href = url;
    link.download = filename ?? fallbackName;
    document.body.append(link);
    link.click();
    link.remove();
  } finally {
    // Revoked on the next tick: some browsers start the download after click() returns.
    setTimeout(() => URL.revokeObjectURL(url), 0);
  }
}

// --- Jobs ------------------------------------------------------------------------------------

/** The user's jobs, newest first; everyone's for an admin. */
export function listJobs(params: JobListParams = {}): Promise<Job[]> {
  return request(`/jobs${queryString(params)}`, JobListSchema);
}

export function getJob(jobId: string): Promise<Job> {
  return request(`/jobs/${id(jobId)}`, JobSchema);
}

/** Queue a failed or dead job again. 409 when it is neither. */
export function retryJob(jobId: string): Promise<Job> {
  return request(`/jobs/${id(jobId)}/retry`, JobSchema, { method: "POST" });
}

/** Cancel a queued or running job. 409 when it has already finished. */
export function cancelJob(jobId: string): Promise<Job> {
  return request(`/jobs/${id(jobId)}/cancel`, JobSchema, { method: "POST" });
}

// --- Chunking lab (admin only; anyone else gets 404) -----------------------------------------

export function listLabIndexes(): Promise<LabIndex[]> {
  return request("/lab/indexes", LabIndexListSchema);
}

/** Queue a build_index job. 409 if the name is taken by another spec, 422 on bad params. */
export function createLabIndex(body: NewIndexRequest): Promise<LabIndex> {
  return request("/lab/indexes", LabIndexSchema, jsonBody("POST", body));
}

/** Make the index the one searches use. 409 unless it is ready and uses the configured embedder. */
export function activateLabIndex(indexId: number): Promise<LabIndex> {
  return request(`/lab/indexes/${indexId}/activate`, LabIndexSchema, { method: "POST" });
}

/** 409 for the active index. */
export async function retireLabIndex(indexId: number): Promise<void> {
  await send(`/lab/indexes/${indexId}/retire`, { method: "POST" });
}

/** Only retired or failed indexes; drops their chunks. */
export async function deleteLabIndex(indexId: number): Promise<void> {
  await send(`/lab/indexes/${indexId}`, { method: "DELETE" });
}

/** Every document, for the chunk viewer's picker. */
export function listLabDocuments(params: { q?: string; collection?: string } = {}): Promise<LabDocument[]> {
  return request(`/lab/documents${queryString(params)}`, LabDocumentListSchema);
}

/** One document's chunks in each of the indexes, in the order given. */
export function getLabChunks(documentId: string, indexIds: number[]): Promise<LabChunksResponse> {
  const path = `/lab/chunks${queryString({ document_id: documentId, index: indexIds })}`;
  return request(path, LabChunksResponseSchema);
}

/** One question against two indexes, searched with `as_user`'s access. */
export function compareIndexes(body: CompareRequest): Promise<CompareResponse> {
  return request("/lab/compare", CompareResponseSchema, jsonBody("POST", body));
}

/** Scored answer runs, newest first. */
export function listEvalRuns(): Promise<EvalRun[]> {
  return request("/lab/evals", EvalRunListSchema);
}

export function getEvalRun(run: string): Promise<EvalRunDetail> {
  return request(`/lab/evals/${id(run)}`, EvalRunDetailSchema);
}

/** The judge's calibration sample and every failed answer, with the labels given so far. */
export function getLabelQueue(): Promise<LabelQueue> {
  return request("/lab/labels", LabelQueueSchema);
}

/** Replaces the item's label if it has one. */
export async function saveLabel(body: LabelRequest): Promise<void> {
  await send("/lab/labels", jsonBody("POST", body));
}

export function listPrompts(): Promise<PromptFamily[]> {
  return request("/lab/prompts", PromptFamilyListSchema);
}

// --- Chat ------------------------------------------------------------------------------------

export function askQuestion(body: AskRequest): Promise<AskResponse> {
  return request("/ask", AskResponseSchema, jsonBody("POST", body));
}

/** The user's conversations, newest activity first. */
export function listConversations(): Promise<Conversation[]> {
  return request("/conversations", ConversationListSchema);
}

export function createConversation(title?: string): Promise<Conversation> {
  return request("/conversations", ConversationSchema, jsonBody("POST", title ? { title } : {}));
}

/** A conversation's messages, oldest first. Another user's conversation is a 404, like a missing one. */
export function listMessages(conversationId: string): Promise<Message[]> {
  return request(`/conversations/${id(conversationId)}/messages`, MessageListSchema);
}

/** Tickets drafted for the user, whatever became of them; everyone's for an admin. */
export function listTickets(): Promise<Approval[]> {
  return request("/tickets", ApprovalListSchema);
}

/** Nothing is created. The run ends, and the draft is kept with the reason. */
export function rejectRun(approval: Approval, reason: string): Promise<Approval> {
  return request(
    `/agent/${id(approval.thread_id)}/reject`,
    ApprovalSchema,
    jsonBody("POST", { approval_id: approval.id, reason: reason || null }),
  );
}

export function listMemories(): Promise<UserMemory[]> {
  return request("/memories", MemoryListSchema);
}

export async function deleteMemory(memoryId: number): Promise<void> {
  await send(`/memories/${memoryId}`, { method: "DELETE" });
}

const CONNECTION_LOST =
  "The connection was lost before the answer finished. Check that the API is running and try again.";

const STREAM_SCHEMAS = {
  rewrite: RewriteEventSchema,
  retrieval: RetrievalEventSchema,
  route: RouteEventSchema,
  step: StepEventSchema,
  tool_call: ToolCallEventSchema,
  tool_result: ToolResultEventSchema,
  token: TokenEventSchema,
  approval: ApprovalEventSchema,
  approved: ApprovalSchema,
  answer: AnswerEventSchema,
  error: ErrorEventSchema,
  done: DoneEventSchema,
} as const;

function streamEvent(path: string, message: SseMessage): StreamEvent | null {
  if (!Object.hasOwn(STREAM_SCHEMAS, message.event)) return null;
  const type = message.event as StreamEvent["type"];
  let body: unknown;
  try {
    body = JSON.parse(message.data);
  } catch {
    console.warn(`Unreadable ${type} event from /api${path}`);
    return null;
  }
  return { type, data: checked(path, STREAM_SCHEMAS[type], body) } as StreamEvent;
}

/**
 * Ask a question in a conversation and yield the server's events as they arrive:
 * `rewrite`?, `retrieval`, `token`*, then `answer` or `error`, and `done` last. When the agent
 * answers, `route` and its steps (`step`, `token`*, `tool_call`*, `tool_result`*) replace
 * `retrieval`, and `approval` replaces `answer` when it needs the user's decision.
 *
 * A missing conversation, or another user's, throws an ApiError before any event. Once the
 * stream is open nothing is thrown: a dropped connection, or a stream that ends without its
 * answer, becomes an `error` event, and `done` always comes last. Aborting `signal` ends the
 * stream quietly, without further events.
 */
export function askStream(
  conversationId: string,
  body: AskRequest,
  signal?: AbortSignal,
): AsyncGenerator<StreamEvent> {
  return eventStream(`/conversations/${id(conversationId)}/ask/stream`, body, signal);
}

/**
 * Approve what a paused run asks to do, with the draft as edited, and yield the rest of the run:
 * `approved`, then events as `askStream` yields them. The server finishes the run even if this
 * stops reading. An admin deciding another user's ticket gets only `approved`. Throws an ApiError, and nothing is created, when the user may not decide it or
 * it was decided already.
 */
export function approveStream(
  approval: Approval,
  draft: Record<string, string>,
  signal?: AbortSignal,
): AsyncGenerator<StreamEvent> {
  const path = `/agent/${id(approval.thread_id)}/approve`;
  return eventStream(path, { approval_id: approval.id, draft }, signal);
}

async function* eventStream(
  path: string,
  body: unknown,
  signal?: AbortSignal,
): AsyncGenerator<StreamEvent> {
  const init = jsonBody("POST", body);
  init.headers = { ...init.headers, Accept: "text/event-stream" };
  let response: Response;
  try {
    response = await send(path, { ...init, signal });
  } catch (error) {
    if (signal?.aborted) return;
    throw error;
  }
  if (!response.body) {
    yield { type: "error", data: { message: CONNECTION_LOST } };
    yield { type: "done", data: {} };
    return;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  const parser = new SseParser();
  // Whether the answer, or an error instead of it, has arrived.
  let settled = false;
  try {
    for (;;) {
      let chunk: ReadableStreamReadResult<Uint8Array>;
      try {
        chunk = await reader.read();
      } catch {
        if (signal?.aborted) return;
        break;
      }
      const text = chunk.done ? decoder.decode() : decoder.decode(chunk.value, { stream: true });
      const messages = [...parser.push(text), ...(chunk.done ? parser.end() : [])];
      for (const message of messages) {
        const event = streamEvent(path, message);
        if (!event) continue;
        if (event.type === "done") {
          if (!settled) yield { type: "error", data: { message: CONNECTION_LOST } };
          yield event;
          return;
        }
        if (["answer", "approval", "error"].includes(event.type)) settled = true;
        yield event;
        if (signal?.aborted) return;
      }
      if (chunk.done) break;
    }
    if (signal?.aborted) return;
    if (!settled) yield { type: "error", data: { message: CONNECTION_LOST } };
    yield { type: "done", data: {} };
  } finally {
    // Stops the download when the caller aborts or stops reading early.
    reader.cancel().catch(() => undefined);
  }
}
