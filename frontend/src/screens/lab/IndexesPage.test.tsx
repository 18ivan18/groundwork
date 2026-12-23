import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import type { LabIndex } from "@/api/types";
import { json, mockApi, type FakeHandler, type FakeRequest } from "@/test/api";
import { makeLabIndex } from "@/test/fixtures";
import { renderApp } from "@/test/renderApp";

const ACTIVE = makeLabIndex({ id: 1, is_active: true, generation: 14 });
const LLM = makeLabIndex({
  id: 2,
  name: "window-320-header+llm",
  chunker_params: { chunk_tokens: 320, chunk_overlap: 50 },
  contextualizer: "header+llm",
  chunks: 12104,
  generation: 2,
  build: {
    seconds: 2460,
    llm_cost_usd: 3.12,
    llm_input_tokens: 900000,
    llm_output_tokens: 40000,
    sentences_embedded: null,
  },
});
const SEMANTIC = makeLabIndex({
  id: 3,
  name: "semantic-p95-header",
  chunker: "semantic",
  chunker_params: { breakpoint: "percentile", threshold: 95, buffer: 1, min_tokens: 64, max_tokens: 320 },
});
const BUILDING = makeLabIndex({
  id: 4,
  name: "window-400-none",
  contextualizer: "none",
  status: "building",
  chunks: 0,
  generation: 0,
  build: { ...ACTIVE.build, seconds: null },
  job_id: "job-9",
});
const RETIRED = makeLabIndex({ id: 5, name: "window-200-header", status: "retired" });
const FAILED = makeLabIndex({
  id: 6,
  name: "semantic-std-llm",
  status: "failed",
  error: "Context does not fit the embedder's 512 tokens.",
});

function labApi(indexes: LabIndex[] | (() => LabIndex[]), extra: Record<string, FakeHandler> = {}) {
  const list = typeof indexes === "function" ? indexes : () => indexes;
  return mockApi({ "GET /api/lab/indexes": () => list(), ...extra });
}

async function row(name: string) {
  return (await screen.findByRole("cell", { name })).closest("tr") as HTMLElement;
}

afterEach(() => {
  vi.useRealTimers();
});

describe("Lab indexes screen", () => {
  it("lists each index with its spec, size, build cost and status", async () => {
    labApi([ACTIVE, LLM, SEMANTIC, BUILDING, RETIRED, FAILED]);
    await renderApp("/lab/indexes", { user: "admin" });

    const active = within(await row("window-400-header"));
    expect(active.getByText("window 400/60")).toBeTruthy();
    expect(active.getByText("bge-small-en-v1.5 · 384")).toBeTruthy();
    expect(active.getByText("9,870")).toBeTruthy();
    expect(active.getByText("6 m 10 s")).toBeTruthy();
    expect(active.getByText("14")).toBeTruthy();
    expect(active.getByText("Active")).toBeTruthy();
    expect(active.queryByRole("button", { name: /Make .* active/ })).toBeNull();
    expect(active.queryByRole("button", { name: /Delete/ })).toBeNull();

    const llm = within(await row("window-320-header+llm"));
    expect(llm.getByText("header + LLM")).toBeTruthy();
    expect(llm.getByText("41 m")).toBeTruthy();
    expect(llm.getByText("$3.12")).toBeTruthy();
    expect(llm.getByText("Ready")).toBeTruthy();
    expect(llm.getByRole("button", { name: "Make window-320-header+llm active" })).toBeTruthy();
    expect(llm.getByRole("link", { name: "Compare window-320-header+llm" }).getAttribute("href")).toBe(
      "/lab/compare?a=1&b=2",
    );

    expect(within(await row("semantic-p95-header")).getByText("semantic p95, buffer 1")).toBeTruthy();
    expect(within(await row("window-400-none")).getByText("Building")).toBeTruthy();
    expect(
      within(await row("window-200-header")).getByRole("button", { name: "Delete window-200-header" }),
    ).toBeTruthy();
    const failed = within(await row("semantic-std-llm"));
    expect(failed.getByText("Failed")).toBeTruthy();
    expect(failed.getByText("Context does not fit the embedder's 512 tokens.")).toBeTruthy();
  });

  it("offers a rebuild, not activation, for an index that lacks documents", async () => {
    labApi([ACTIVE, { ...LLM, missing_documents: 2 }]);
    await renderApp("/lab/indexes", { user: "admin" });

    const behind = within(await row("window-320-header+llm"));
    expect(behind.getByText("Lacks 2 documents added since it was built")).toBeTruthy();
    expect(behind.getByRole("button", { name: "Rebuild window-320-header+llm" })).toBeTruthy();
    expect(behind.queryByRole("button", { name: /Make .* active/ })).toBeNull();
  });

  it("asks before making an index active, naming both, then activates it", async () => {
    let indexes = [ACTIVE, LLM];
    const fetchMock = labApi(() => indexes, {
      "POST /api/lab/indexes/2/activate": () => {
        indexes = [{ ...ACTIVE, is_active: false }, { ...LLM, is_active: true, generation: 3 }];
        return indexes[1];
      },
    });
    await renderApp("/lab/indexes", { user: "admin" });

    fireEvent.click(
      within(await row("window-320-header+llm")).getByRole("button", {
        name: "Make window-320-header+llm active",
      }),
    );
    const dialog = await screen.findByRole("alertdialog");
    expect(dialog.textContent).toContain("window-400-header");
    expect(dialog.textContent).toContain("window-320-header+llm");
    // Nothing is sent before the admin confirms.
    expect(fetchMock.mock.calls.some(([input]) => String(input).includes("/activate"))).toBe(false);

    fireEvent.click(within(dialog).getByRole("button", { name: "Make active" }));
    await waitFor(() => expect(screen.queryByRole("alertdialog")).toBeNull());
    expect(await within(await row("window-320-header+llm")).findByText("Active")).toBeTruthy();
    const activations = fetchMock.mock.calls.filter(([input]) => String(input).includes("/activate"));
    expect(activations).toHaveLength(1);
    expect(activations[0][1]?.method).toBe("POST");
  });

  it("shows the server's reason when activation is refused", async () => {
    labApi([ACTIVE, LLM], {
      "POST /api/lab/indexes/2/activate": json(
        { detail: "This index was embedded with another model." },
        { status: 409 },
      ),
    });
    await renderApp("/lab/indexes", { user: "admin" });

    fireEvent.click(
      within(await row("window-320-header+llm")).getByRole("button", {
        name: "Make window-320-header+llm active",
      }),
    );
    const dialog = await screen.findByRole("alertdialog");
    fireEvent.click(within(dialog).getByRole("button", { name: "Make active" }));
    expect(await within(dialog).findByText("This index was embedded with another model.")).toBeTruthy();
  });

  it("builds a new semantic index from the form", async () => {
    const bodies: unknown[] = [];
    labApi([ACTIVE], {
      "POST /api/lab/indexes": ({ init }: FakeRequest) => {
        bodies.push(JSON.parse(String(init.body)));
        return json(BUILDING, { status: 202 });
      },
    });
    await renderApp("/lab/indexes", { user: "admin" });

    const form = within(await screen.findByRole("form", { name: "New index" }));
    fireEvent.change(form.getByLabelText("Chunker"), { target: { value: "semantic" } });
    fireEvent.change(form.getByLabelText("Breakpoint"), { target: { value: "std-1.5" } });
    fireEvent.change(form.getByLabelText("Buffer"), { target: { value: "0" } });
    fireEvent.change(form.getByLabelText("Min tokens"), { target: { value: "50" } });
    fireEvent.change(form.getByLabelText("Max tokens"), { target: { value: "300" } });
    fireEvent.change(form.getByLabelText("Context"), { target: { value: "header+llm" } });
    // LLM context costs money: the form says so.
    expect(form.getByText(/one model call per chunk/)).toBeTruthy();
    fireEvent.change(form.getByLabelText("Name"), { target: { value: "semantic-std15" } });
    fireEvent.click(form.getByRole("button", { name: "Build index" }));

    await waitFor(() => expect(bodies).toHaveLength(1));
    expect(bodies[0]).toEqual({
      chunker: "semantic",
      chunker_params: { breakpoint: "std", threshold: 1.5, buffer: 0, min_tokens: 50, max_tokens: 300 },
      contextualizer: "header+llm",
      contextualizer_params: {},
      name: "semantic-std15",
    });
  });

  it("sends a window index without a name when none is typed", async () => {
    const bodies: unknown[] = [];
    labApi([ACTIVE], {
      "POST /api/lab/indexes": ({ init }: FakeRequest) => {
        bodies.push(JSON.parse(String(init.body)));
        return json(BUILDING, { status: 202 });
      },
    });
    await renderApp("/lab/indexes", { user: "admin" });

    const form = within(await screen.findByRole("form", { name: "New index" }));
    fireEvent.change(form.getByLabelText("Chunk tokens"), { target: { value: "256" } });
    fireEvent.change(form.getByLabelText("Overlap"), { target: { value: "32" } });
    fireEvent.click(form.getByRole("button", { name: "Build index" }));

    await waitFor(() => expect(bodies).toHaveLength(1));
    expect(bodies[0]).toEqual({
      chunker: "window",
      chunker_params: { chunk_tokens: 256, chunk_overlap: 32 },
      contextualizer: "header",
      contextualizer_params: {},
    });
  });

  it("offers a failed index a rebuild of the same spec, and a delete", async () => {
    const bodies: unknown[] = [];
    let indexes = [ACTIVE, FAILED];
    labApi(() => indexes, {
      "POST /api/lab/indexes": ({ init }: FakeRequest) => {
        bodies.push(JSON.parse(String(init.body)));
        indexes = [ACTIVE, { ...FAILED, status: "building", error: null, job_id: "job-10" }];
        return json(indexes[1], { status: 202 });
      },
    });
    await renderApp("/lab/indexes", { user: "admin" });

    const failed = within(await row("semantic-std-llm"));
    expect(failed.getByRole("button", { name: "Delete semantic-std-llm" })).toBeTruthy();
    fireEvent.click(failed.getByRole("button", { name: "Rebuild semantic-std-llm" }));
    const dialog = await screen.findByRole("alertdialog");
    expect(bodies).toHaveLength(0);
    fireEvent.click(within(dialog).getByRole("button", { name: "Rebuild" }));

    await waitFor(() => expect(bodies).toHaveLength(1));
    expect(bodies[0]).toEqual({
      chunker: FAILED.chunker,
      chunker_params: FAILED.chunker_params,
      contextualizer: FAILED.contextualizer,
      contextualizer_params: FAILED.contextualizer_params,
      name: "semantic-std-llm",
    });
    expect(await within(await row("semantic-std-llm")).findByText("Building")).toBeTruthy();
  });

  it("shows why the server refused a new index", async () => {
    labApi([ACTIVE], {
      "POST /api/lab/indexes": json({ detail: "chunk_overlap must be below chunk_tokens." }, { status: 422 }),
    });
    await renderApp("/lab/indexes", { user: "admin" });

    const form = within(await screen.findByRole("form", { name: "New index" }));
    fireEvent.click(form.getByRole("button", { name: "Build index" }));
    expect(await form.findByText("chunk_overlap must be below chunk_tokens.")).toBeTruthy();
  });

  it("polls while an index builds, then stops", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    let indexes = [ACTIVE, BUILDING];
    const fetchMock = labApi(() => indexes);
    await renderApp("/lab/indexes", { user: "admin" });
    await screen.findByText("Building");
    const calls = () => fetchMock.mock.calls.filter(([input]) => String(input) === "/api/lab/indexes").length;

    const first = calls();
    await act(() => vi.advanceTimersByTimeAsync(2100));
    await waitFor(() => expect(calls()).toBe(first + 1));

    indexes = [ACTIVE, { ...BUILDING, status: "ready", chunks: 9001 }];
    await act(() => vi.advanceTimersByTimeAsync(2100));
    await waitFor(() => expect(screen.queryByText("Building")).toBeNull());
    const settled = calls();
    await act(() => vi.advanceTimersByTimeAsync(10_000));
    expect(calls()).toBe(settled);
  });

  it("is not found for anyone but an admin", async () => {
    labApi([ACTIVE]);
    await renderApp("/lab/indexes", { user: "alice" });
    expect(await screen.findByText(/not found/i)).toBeTruthy();
    expect(screen.queryByText("window-400-header", { selector: "td *, td" })).toBeNull();
  });
});
