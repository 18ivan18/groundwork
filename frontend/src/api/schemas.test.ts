import { describe, expect, it } from "vitest";

import {
  makeAnswerEvent,
  makeConversation,
  makeDocument,
  makeDocumentDetail,
  makeJob,
  makeMessage,
  makeNorthwindSource,
} from "@/test/fixtures";

import {
  AnswerEventSchema,
  BulkDeleteResponseSchema,
  CollectionListSchema,
  ConversationListSchema,
  DocumentDetailSchema,
  DocumentListSchema,
  HealthSchema,
  JobListSchema,
  LibraryFacetsSchema,
  MessageListSchema,
  RetrievalEventSchema,
  SourceSchema,
  UserSchema,
} from "./schemas";

// Payloads shaped like the examples in backend/src/groundwork/api/schemas.py.
describe("response schemas", () => {
  it("accept the health response with the active index, which may be null", () => {
    const health = {
      status: "ok",
      llm_model: "openai/gpt-oss-120b",
      embedder: "BAAI/bge-small-en-v1.5",
      documents: 3,
      chunks: 438,
      active_index: "window-400-header",
    };
    expect(HealthSchema.parse(health)).toEqual(health);
    expect(HealthSchema.safeParse({ ...health, active_index: null }).success).toBe(true);
    expect(HealthSchema.safeParse({ ...health, active_index: undefined }).success).toBe(false);
  });

  it("accept a document list with format, access groups and owner", () => {
    const rows = [makeDocument(), makeDocument({ doc_id: "2", owner_id: "hana", doc_date: null })];
    expect(DocumentListSchema.parse(rows)).toEqual(rows);
    const withoutFormat: Partial<ReturnType<typeof makeDocument>> = makeDocument();
    delete withoutFormat.format;
    expect(DocumentListSchema.safeParse([withoutFormat]).success).toBe(false);
  });

  it("accept a document's details with its jobs and permissions", () => {
    const detail = makeDocumentDetail({ jobs: [makeJob({ status: "indexed", chunks: 14 })] });
    expect(DocumentDetailSchema.parse(detail)).toEqual(detail);
    expect(DocumentDetailSchema.safeParse({ ...detail, can_edit: "yes" }).success).toBe(false);
  });

  it("accept jobs in every status and reject an unknown one", () => {
    const statuses = ["queued", "parsing", "embedding", "indexed", "failed", "dead", "cancelled"];
    const jobs = statuses.map((status) => makeJob({ status } as Parameters<typeof makeJob>[0]));
    expect(JobListSchema.parse(jobs)).toEqual(jobs);
    expect(JobListSchema.safeParse([{ ...makeJob(), status: "paused" }]).success).toBe(false);
  });

  it("accept the bulk delete result", () => {
    const result = { deleted: ["1"], not_found: ["2", "3"] };
    expect(BulkDeleteResponseSchema.parse(result)).toEqual(result);
    expect(BulkDeleteResponseSchema.safeParse({ deleted: ["1"] }).success).toBe(false);
  });

  it("accept the library facets", () => {
    const facets = {
      collections: ["northwind", "uploads"],
      doc_types: ["notes", "policy"],
      formats: ["html", "md", "txt"],
      access_groups: ["everyone", "private:alice"],
      owners: ["alice"],
    };
    expect(LibraryFacetsSchema.parse(facets)).toEqual(facets);
    expect(LibraryFacetsSchema.safeParse({ ...facets, owners: undefined }).success).toBe(false);
  });

  it("accept the collections", () => {
    const collections = [
      { id: "northwind", name: "northwind", description: null, protected: true },
      { id: "uploads", name: "Uploads", description: "Files people uploaded.", protected: false },
    ];
    expect(CollectionListSchema.parse(collections)).toEqual(collections);
    expect(
      CollectionListSchema.safeParse([{ id: "x", name: "x", description: null }]).success,
    ).toBe(false);
  });

  it("accept the current user", () => {
    const me = { user_id: "hana", display_name: "Hana (HR)", groups: ["everyone", "hr"] };
    expect(UserSchema.parse(me)).toEqual(me);
  });

  it("accept conversations and their messages, whose sources may be null", () => {
    const conversations = [makeConversation(), makeConversation({ id: "c-2", title: null })];
    expect(ConversationListSchema.parse(conversations)).toEqual(conversations);
    const messages = [
      makeMessage(),
      makeMessage({
        id: 2,
        role: "assistant",
        content: "Up to 150 EUR [1].",
        sources: [makeNorthwindSource(1, { highlights: [{ start: 56, end: 112 }] })],
      }),
      makeMessage({ id: 3, role: "assistant", content: "", refusal: "Not covered." }),
    ];
    expect(MessageListSchema.parse(messages)).toEqual(messages);
    expect(MessageListSchema.safeParse([makeMessage({ role: "system" as "user" })]).success).toBe(
      false,
    );
  });

  it("accept the stream's answer and retrieval events, and sources without highlights", () => {
    const answer = makeAnswerEvent({ timings_ms: { retrieval: 5, generation: 0, first_token: null } });
    expect(AnswerEventSchema.parse(answer)).toEqual(answer);
    expect(SourceSchema.safeParse(makeNorthwindSource(1, { highlights: undefined })).success).toBe(
      true,
    );
    const retrieval = { passages: answer.retrieved, gate: "refused", cached: false };
    expect(RetrievalEventSchema.parse(retrieval)).toEqual(retrieval);
    expect(RetrievalEventSchema.safeParse({ ...retrieval, gate: "maybe" }).success).toBe(false);
  });
});
