import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import type { LabelClaim, LabelQueue } from "@/api/types";
import { mockApi, type FakeRequest } from "@/test/api";
import { renderApp } from "@/test/renderApp";

import { diffLines } from "./evals";

const RUN = {
  run: "nightly",
  started_at: "2026-12-24T02:17:00Z",
  index: "window-400-header",
  prompt_version: "answer-5",
  model: "some/model",
  corpora_version: "corpora-v1",
  asked: 2,
  questions: 126,
  correct: 1,
  cost_usd: 0.0123,
  judged_claims: 4,
  calibrated: false,
  faithfulness: null,
  citation_precision: null,
  groups: [
    {
      collection: "northwind",
      type: "multi_hop",
      questions: 2,
      correct: 1,
      refused: 1,
      errors: 0,
      context_precision: 0.5,
      context_recall: 0.75,
    },
  ],
};
const RESULT = {
  id: "q1",
  collection: "northwind",
  type: "multi_hop",
  question: "Who approves leave?",
  answer: "",
  refusal: "model",
  error: null,
  correct: false,
  missing_facts: ["manager"],
  context_recall: 0.5,
  suggested_failure: "retrieval_miss",
  label: null,
};

function claim(text: string, overrides: Partial<LabelClaim> = {}): LabelClaim {
  return {
    run: "nightly",
    question_id: "q2",
    question: "When is pay day?",
    claim: text,
    passages: [{ id: 1, title: "Handbook", section: "Pay", text: "Pay day is the 25th." }],
    label: null,
    note: "",
    judge: null,
    ...overrides,
  };
}

function labelApi(claims: LabelClaim[]) {
  const queue: LabelQueue = { claims, failures: [] };
  const saved: Record<string, unknown>[] = [];
  mockApi({
    "GET /api/lab/labels": () => queue,
    "POST /api/lab/labels": ({ init }: FakeRequest) => {
      const body = JSON.parse(String(init.body)) as { claim: string; label: string };
      saved.push(body);
      queue.claims = queue.claims.map((c) =>
        c.claim === body.claim
          ? { ...c, label: body.label, judge: { label: "partial", reason: "Half of it." } }
          : c,
      );
      return new Response(null, { status: 204 });
    },
  });
  return saved;
}

describe("Evaluations screen", () => {
  it("lists runs and the failures of the newest, and holds an uncalibrated score back", async () => {
    mockApi({
      "GET /api/lab/evals": [RUN],
      "GET /api/lab/evals/nightly": {
        ...RUN,
        results: [RESULT, { ...RESULT, id: "q2", correct: true, suggested_failure: null }],
      },
    });
    await renderApp("/lab/evals", { user: "admin" });

    expect(await screen.findByRole("link", { name: "needs labels" })).toBeTruthy();
    expect(await screen.findByText("nightly · 1 to look at of 2")).toBeTruthy();
    const row = within(screen.getByText("Who approves leave?").closest("tr") as HTMLElement);
    expect(row.getByText("Refused (model)")).toBeTruthy();
    expect(row.getByText(/Retrieval miss\?/)).toBeTruthy();
    expect(screen.getByRole("cell", { name: "0.75" })).toBeTruthy();
  });

  it("says how to make a run when there is none", async () => {
    mockApi({ "GET /api/lab/evals": [] });
    await renderApp("/lab/evals", { user: "admin" });
    expect(await screen.findByText("No scored runs")).toBeTruthy();
  });

  it("does not exist for anyone but an admin", async () => {
    mockApi();
    await renderApp("/lab/labelling", { user: "alice" });
    expect(await screen.findByText(/not found/i)).toBeTruthy();
  });
});

describe("Labelling screen", () => {
  it("labels with the keyboard, moves on, and only then shows the judge's verdict", async () => {
    const saved = labelApi([claim("First claim."), claim("Second claim.")]);
    await renderApp("/lab/labelling", { user: "admin" });

    expect(await screen.findByText("“First claim.”")).toBeTruthy();
    expect(screen.getByText("0 of 2 claims labelled")).toBeTruthy();
    const save = () => screen.getByRole<HTMLButtonElement>("button", { name: "Save and next" });
    expect(save().disabled).toBe(true);

    fireEvent.keyDown(document.body, { key: "2" });
    const chosen = screen.getByRole<HTMLInputElement>("radio", { name: "Partly" });
    expect(chosen.checked).toBe(true);
    // Enter in a focused radio submits its form; jsdom doesn't, so the test submits it.
    expect(document.activeElement).toBe(chosen);
    if (chosen.form) fireEvent.submit(chosen.form);

    expect(await screen.findByText("“Second claim.”")).toBeTruthy();
    expect(saved).toEqual([
      {
        kind: "claim",
        run: "nightly",
        question_id: "q2",
        claim: "First claim.",
        label: "partial",
        note: "",
      },
    ]);
    expect(screen.getByText("1 of 2 claims labelled")).toBeTruthy();
    expect(screen.queryByText(/The judge said/)).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: "Previous" }));
    expect(await screen.findByText(/The judge said/)).toBeTruthy();
  });

  it("takes a digit typed in the note as text", async () => {
    labelApi([claim("Only claim.")]);
    await renderApp("/lab/labelling", { user: "admin" });

    fireEvent.keyDown(await screen.findByLabelText("Note (optional)"), { key: "1" });

    expect(screen.getByRole<HTMLInputElement>("radio", { name: "Supported" }).checked).toBe(false);
  });

  it("offers the whole taxonomy for a failure", async () => {
    mockApi({
      "GET /api/lab/labels": {
        claims: [],
        failures: [{ ...RESULT, run: "nightly", question_id: "q1", suggested: "retrieval_miss", note: "" }],
      },
    });
    await renderApp("/lab/labelling?tab=failures", { user: "admin" });

    expect(await screen.findByRole("heading", { name: "Who approves leave?" })).toBeTruthy();
    await waitFor(() => expect(screen.getAllByRole("radio")).toHaveLength(9));
    expect(screen.getByText("Failures · 1 unlabelled")).toBeTruthy();
  });
});

describe("Prompts screen", () => {
  it("shows the version in use and its difference from another", async () => {
    mockApi({
      "GET /api/lab/prompts": [
        {
          name: "answer",
          versions: [
            { version: 2, description: "Asks for citations.", text: "Answer.\nCite." },
            { version: 1, description: "First version.", text: "Answer.\nBe brief." },
          ],
        },
      ],
    });
    await renderApp("/lab/prompts", { user: "admin" });

    const prompt = within(await screen.findByRole("region", { name: "answer v2" }));
    expect(prompt.getByText("Cite.")).toBeTruthy();
    expect(prompt.queryByText("Removed:")).toBeNull();

    fireEvent.change(screen.getByLabelText("Compare with"), { target: { value: "1" } });
    expect(prompt.getByText("Removed:").parentElement?.textContent).toContain("Be brief.");
    expect(prompt.getByText("Added:").parentElement?.textContent).toContain("Cite.");
  });

  it("diffs by line", () => {
    expect(diffLines("a\nb\nc", "a\nx\nc").map((line) => line.kind)).toEqual([
      "same",
      "removed",
      "added",
      "same",
    ]);
  });
});
