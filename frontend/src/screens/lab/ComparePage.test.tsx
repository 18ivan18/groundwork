import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import type { ComparePassage, CompareResponse } from "@/api/types";
import { mockApi, type FakeRequest } from "@/test/api";
import { makeLabIndex } from "@/test/fixtures";
import { renderApp } from "@/test/renderApp";

const ACTIVE = makeLabIndex({ id: 1, is_active: true });
const LLM = makeLabIndex({ id: 2, name: "window-320-header+llm", contextualizer: "header+llm" });
const BUILDING = makeLabIndex({ id: 3, name: "semantic-building", status: "building" });

// Fictional Northwind documents (the one corpus allowed invented content).
function passage(overrides: Partial<ComparePassage>): ComparePassage {
  return {
    rank: 1,
    document_id: "oncall",
    title: "On-call handbook",
    collection: "northwind",
    section: "Escalation › Paging the secondary",
    char_start: 0,
    char_end: 400,
    excerpt: "Page the secondary after 10 minutes.",
    dense_rank: 3,
    sparse_rank: 1,
    rrf_score: 0.0323,
    rerank_rank: 1,
    rerank_score: 0.91,
    evidence: false,
    ...overrides,
  };
}

const RESPONSE: CompareResponse = {
  a: {
    index_id: 1,
    name: "window-400-header",
    latency_ms: 540,
    best_similarity: 0.69,
    evidence_rank: 2,
    passages: [
      passage({ rank: 1 }),
      passage({
        rank: 2,
        document_id: "runbook",
        title: "Incident response runbook",
        section: "Escalation after 15 minutes",
        char_start: 1000,
        char_end: 1400,
        excerpt: "<b>Escalate</b> to the manager after 15 minutes.",
        dense_rank: 9,
        sparse_rank: null,
        rerank_rank: 2,
        evidence: true,
      }),
    ],
  },
  b: {
    index_id: 2,
    name: "window-320-header+llm",
    latency_ms: 480,
    best_similarity: 0.72,
    evidence_rank: 1,
    passages: [
      passage({
        rank: 1,
        document_id: "runbook",
        title: "Incident response runbook",
        section: "Escalation after 15 minutes",
        char_start: 1100,
        char_end: 1350,
        excerpt: "Escalate to the manager after 15 minutes.",
        evidence: true,
      }),
      passage({ rank: 2, char_start: 100, char_end: 420 }),
      passage({
        rank: 3,
        document_id: "postmortem",
        title: "Postmortem template",
        section: "Timeline",
      }),
    ],
  },
};

function compareApi() {
  const bodies: unknown[] = [];
  const fetchMock = mockApi({
    "GET /api/lab/indexes": [ACTIVE, LLM, BUILDING],
    "POST /api/lab/compare": ({ init }: FakeRequest) => {
      bodies.push(JSON.parse(String(init.body)));
      return RESPONSE;
    },
  });
  return { fetchMock, bodies };
}

function column(label: RegExp) {
  return screen.getByRole("region", { name: label });
}

describe("Lab compare screen", () => {
  it("runs the comparison in the URL and shows both rankings", async () => {
    const { bodies } = compareApi();
    await renderApp(
      "/lab/compare?q=When%20do%20I%20escalate%3F&as=hana&mode=hybrid&a=1&b=2&evidence=escalate",
      { user: "admin" },
    );

    await screen.findByRole("region", { name: /A · window-400-header/ });
    expect(bodies).toEqual([
      {
        question: "When do I escalate?",
        as_user: "hana",
        mode: "hybrid",
        index_a: 1,
        index_b: 2,
        evidence: "escalate",
      },
    ]);

    const a = within(column(/A · window-400-header/));
    expect(a.getByText(/evidence at rank 2/)).toBeTruthy();
    expect(a.getByText(/540 ms/)).toBeTruthy();
    expect(a.getByText("dense 9 · bm25 — · rrf 0.0323 · rr 2")).toBeTruthy();
    // Text from the server is shown as text, never as HTML.
    expect(a.getByText("<b>Escalate</b> to the manager after 15 minutes.")).toBeTruthy();

    const b = within(column(/B · window-320-header\+llm/));
    expect(b.getByText(/evidence at rank 1/)).toBeTruthy();
    const rows = b.getAllByRole("listitem");
    expect(within(rows[0]).getByText("Evidence")).toBeTruthy();
    expect(within(rows[0]).getByLabelText("Up 1 from rank 2")).toBeTruthy();
    expect(within(rows[1]).getByLabelText("Down 1 from rank 1")).toBeTruthy();
    expect(within(rows[1]).queryByText("Evidence")).toBeNull();
    expect(within(rows[2]).getByText("new")).toBeTruthy();
  });

  it("puts the form in the URL and searches as the chosen user", async () => {
    const { bodies } = compareApi();
    const { router } = await renderApp("/lab/compare", { user: "admin" });

    const form = within(await screen.findByRole("form", { name: "Compare indexes" }));
    // Defaults: the active index against another ready one; building indexes can't be searched.
    await waitFor(() => expect((form.getByLabelText("Index A") as HTMLSelectElement).value).toBe("1"));
    expect((form.getByLabelText("Index B") as HTMLSelectElement).value).toBe("2");
    expect(form.queryByRole("option", { name: /semantic-building/ })).toBeNull();
    expect(bodies).toHaveLength(0);

    fireEvent.change(form.getByLabelText("Question"), { target: { value: "Hotel limit?" } });
    await waitFor(() => expect(form.getByRole("option", { name: "Filip (Finance)" })).toBeTruthy());
    fireEvent.change(form.getByLabelText("Run as"), { target: { value: "filip" } });
    fireEvent.change(form.getByLabelText("Mode"), { target: { value: "dense" } });
    fireEvent.click(form.getByRole("button", { name: "Compare" }));

    await waitFor(() => expect(bodies).toHaveLength(1));
    expect(bodies[0]).toEqual({
      question: "Hotel limit?",
      as_user: "filip",
      mode: "dense",
      index_a: 1,
      index_b: 2,
    });
    expect(router.state.location.search).toMatchObject({ q: "Hotel limit?", as: "filip", a: "1", b: "2" });
  });
});
