import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import type { LabChunk, LabChunksResponse } from "@/api/types";
import { mockApi, requestsTo, type FakeRequest } from "@/test/api";
import { makeLabIndex } from "@/test/fixtures";
import { renderApp } from "@/test/renderApp";

import { chunkSegments } from "./chunks";

const WINDOW = makeLabIndex({ id: 1, is_active: true });
const SEMANTIC = makeLabIndex({
  id: 3,
  name: "semantic-p95-header+llm",
  chunker: "semantic",
  contextualizer: "header+llm",
});

// Fictional Northwind text (the one corpus allowed invented content).
const DOC =
  "If the primary has not acknowledged a page within 10 minutes, the secondary is paged. " +
  "If neither responds within 15 minutes, escalate to the manager.";
const CUT = DOC.indexOf("If neither");

function chunk(overrides: Partial<LabChunk>): LabChunk {
  return {
    ordinal: 0,
    text: "",
    context: null,
    section_path: ["Escalation", "Paging the secondary"],
    char_start: 0,
    char_end: 0,
    token_count: 20,
    cut_distance: null,
    ...overrides,
  };
}

const RESPONSE: LabChunksResponse = {
  document: { id: "oncall", title: "On-call handbook", collection: "northwind", length: DOC.length },
  indexes: [
    {
      index_id: 1,
      name: "window-400-header",
      chunks: [
        chunk({ ordinal: 4, text: DOC, char_start: 0, char_end: DOC.length, token_count: 398 }),
      ],
      stats: { count: 26, avg_tokens: 382, min_tokens: 120, max_tokens: 401 },
    },
    {
      index_id: 3,
      name: "semantic-p95-header+llm",
      chunks: [
        chunk({
          ordinal: 6,
          text: DOC.slice(0, CUT),
          char_start: 0,
          char_end: CUT,
          token_count: 212,
          cut_distance: 0.41,
          context: "From the on-call handbook: <i>what happens</i> when nobody acknowledges a page.",
        }),
        chunk({
          ordinal: 7,
          text: DOC.slice(CUT),
          char_start: CUT,
          char_end: DOC.length,
          token_count: 164,
          cut_distance: 0.38,
        }),
      ],
      stats: { count: 19, avg_tokens: 241, min_tokens: 64, max_tokens: 320 },
    },
  ],
};

function chunksApi() {
  return mockApi({
    "GET /api/lab/indexes": [WINDOW, SEMANTIC],
    "GET /api/lab/documents": [
      { id: "oncall", title: "On-call handbook", collection: "northwind" },
      { id: "expenses", title: "Expense policy", collection: "northwind" },
    ],
    "GET /api/lab/chunks": ({ url }: FakeRequest) => {
      const ids = url.searchParams.getAll("index").map(Number);
      return { ...RESPONSE, indexes: RESPONSE.indexes.filter((view) => ids.includes(view.index_id)) };
    },
  });
}

describe("Lab chunk viewer", () => {
  it("shows one document's chunks from two indexes side by side", async () => {
    const fetchMock = chunksApi();
    await renderApp("/lab/chunks?doc=oncall&a=1&b=3", { user: "admin" });

    const left = within(await screen.findByRole("region", { name: "window-400-header" }));
    const right = within(screen.getByRole("region", { name: "semantic-p95-header+llm" }));
    const [request] = requestsTo(fetchMock, "/api/lab/chunks");
    expect(request.url.searchParams.get("document_id")).toBe("oncall");
    expect(request.url.searchParams.getAll("index")).toEqual(["1", "3"]);

    expect(left.getByText("26 chunks · avg 382 tokens · min 120 · max 401")).toBeTruthy();
    expect(left.getByText("#4 · Escalation › Paging the secondary")).toBeTruthy();
    expect(left.getByText("398 tokens")).toBeTruthy();
    expect(right.getByText("19 chunks · avg 241 tokens · min 64 · max 320")).toBeTruthy();
    expect(right.getByText("212 tokens · cut at distance 0.41")).toBeTruthy();

    // The context is labelled apart from the cited text, and shown as text, never HTML.
    const context = right.getByLabelText("Context for chunk 6 (indexed, not cited)");
    expect(context.textContent).toBe(
      "From the on-call handbook: <i>what happens</i> when nobody acknowledges a page.",
    );
    expect(right.getByText(DOC.slice(CUT))).toBeTruthy();
  });

  it("puts the picked document in the URL", async () => {
    const fetchMock = chunksApi();
    const { router } = await renderApp("/lab/chunks", { user: "admin" });

    expect(await screen.findByText(/Pick a document/)).toBeTruthy();
    const picker = await screen.findByLabelText("Document");
    await waitFor(() => expect(within(picker).getByRole("option", { name: "On-call handbook" })).toBeTruthy());
    fireEvent.change(picker, { target: { value: "oncall" } });

    await screen.findByRole("region", { name: "window-400-header" });
    expect(router.state.location.search).toMatchObject({ doc: "oncall", a: "1", b: "3" });
    expect(requestsTo(fetchMock, "/api/lab/chunks")).toHaveLength(1);
  });
});

describe("chunkSegments", () => {
  it("shades the text a chunk shares with its neighbours", () => {
    const chunks = [
      chunk({ text: "abcdef", char_start: 0, char_end: 6 }),
      chunk({ text: "efghij", char_start: 4, char_end: 10 }),
      chunk({ text: "klm", char_start: 10, char_end: 13 }),
    ];
    expect(chunkSegments(chunks, 0)).toEqual([
      { text: "abcd", overlap: false },
      { text: "ef", overlap: true },
    ]);
    expect(chunkSegments(chunks, 1)).toEqual([
      { text: "ef", overlap: true },
      { text: "ghij", overlap: false },
    ]);
    expect(chunkSegments(chunks, 2)).toEqual([{ text: "klm", overlap: false }]);
  });

  it("does not shade when the text is not the document's characters", () => {
    // Text cleaned up in chunking no longer lines up with the offsets.
    const chunks = [
      chunk({ text: "abc def", char_start: 0, char_end: 6 }),
      chunk({ text: "efghij", char_start: 4, char_end: 10 }),
    ];
    expect(chunkSegments(chunks, 0)).toEqual([{ text: "abc def", overlap: false }]);
  });
});
