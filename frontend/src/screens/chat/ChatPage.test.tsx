import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import type { Conversation, Message } from "@/api/types";
import { json, liveStream, mockApi, requestsTo, type FakeRequest } from "@/test/api";
import {
  asPassage,
  makeApproval,
  makeAnswerEvent,
  makeConversation,
  makeMessage,
  makeNorthwindSource,
} from "@/test/fixtures";
import { renderApp } from "@/test/renderApp";

// Fictional Northwind conversations (the one corpus allowed invented content).
const CONVERSATIONS: Record<string, Conversation[]> = {
  alice: [
    makeConversation(),
    makeConversation({ id: "c-2", title: "On-call escalation steps" }),
  ],
  hana: [makeConversation({ id: "h-1", title: "Parental leave" })],
};

const HISTORY: Message[] = [
  makeMessage({ id: 1, content: "How much can I spend on a hotel night?" }),
  makeMessage({
    id: 2,
    role: "assistant",
    content: "Up to 150 EUR a night [1].",
    sources: [makeNorthwindSource(1)],
  }),
];

const FOLLOW_UP = "And in London?";

const NOT_COVERED = "The documents you can see don't cover this.";
const REFUSAL_TEXT = {
  gate: "Nothing you can see came close enough to the question to answer it.",
  model: "The closest passages were read, and none of them answers the question.",
  no_citations:
    "The model's reply didn't cite the passages it was given, so it isn't shown. Asking again may work.",
};
const REWRITTEN = "What is the hotel limit per night in London?";

function chatApi(extra: Record<string, unknown> = {}) {
  return mockApi({
    "GET /api/conversations": ({ user }: FakeRequest) => CONVERSATIONS[user] ?? [],
    "GET /api/conversations/c-1/messages": HISTORY,
    "GET /api/conversations/c-2/messages": [],
    "GET /api/library/facets": {
      collections: ["engineering", "northwind"],
      doc_types: [],
      formats: [],
      access_groups: [],
      owners: [],
    },
    ...extra,
  });
}

/** A fake stream endpoint for c-1 whose events the test sends one by one. */
function streamApi() {
  const stream = liveStream();
  const fetchMock = chatApi({ "POST /api/conversations/c-1/ask/stream": () => stream.response });
  return { stream, fetchMock };
}

async function openConversation(title: string) {
  const list = await screen.findByRole("navigation", { name: "Conversations" });
  fireEvent.click(await within(list).findByRole("button", { name: new RegExp(title) }));
}

async function ask(question: string) {
  fireEvent.change(screen.getByRole("textbox", { name: "Question" }), {
    target: { value: question },
  });
  fireEvent.click(screen.getByRole("button", { name: "Ask" }));
}

/** Send events on the stream and let the screen render them. */
async function send(stream: ReturnType<typeof liveStream>, event: string, data: unknown = {}) {
  await act(async () => {
    stream.send(event, data);
    await new Promise((resolve) => setTimeout(resolve, 0));
  });
}

/** The body of the last question asked in c-1. */
function askedWith(fetchMock: ReturnType<typeof chatApi>): unknown {
  const asked = fetchMock.mock.calls.findLast(([input]) => String(input).endsWith("/ask/stream"));
  return JSON.parse(String(asked?.[1]?.body));
}

function sourcesPanel() {
  return screen.getByRole("complementary", { name: "Sources" });
}

describe("chat: conversation list", () => {
  it("lists the user's conversations and loads one's messages when selected", async () => {
    const fetchMock = chatApi();
    await renderApp("/chat");

    const list = await screen.findByRole("navigation", { name: "Conversations" });
    expect(await within(list).findByText("Hotel limits on business trips")).toBeTruthy();
    expect(within(list).getByText("On-call escalation steps")).toBeTruthy();
    expect(screen.getByRole("heading", { name: "New chat", level: 1 })).toBeTruthy();

    await openConversation("Hotel limits");

    expect(await screen.findByText("How much can I spend on a hotel night?")).toBeTruthy();
    const answer = screen.getByRole("article", { name: "Answer" });
    expect(within(answer).getByText(/Up to 150 EUR a night/)).toBeTruthy();
    expect(screen.getByRole("heading", { name: "Hotel limits on business trips" })).toBeTruthy();
    expect(within(list).getByRole("button", { current: true }).textContent).toContain("Hotel");
    expect(within(sourcesPanel()).getByText("Expense policy · 2026-03-01")).toBeTruthy();
    expect(requestsTo(fetchMock, "/api/conversations/c-1/messages")).toHaveLength(1);

    fireEvent.click(within(list).getByRole("button", { name: "New chat" }));

    expect(screen.queryByText("How much can I spend on a hotel night?")).toBeNull();
    expect(screen.getByRole("heading", { name: "New chat", level: 1 })).toBeTruthy();
  });

  it("filters the list by title", async () => {
    chatApi();
    await renderApp("/chat");
    const list = await screen.findByRole("navigation", { name: "Conversations" });
    await within(list).findByText("On-call escalation steps");

    fireEvent.change(within(list).getByRole("searchbox", { name: "Search conversations" }), {
      target: { value: "on-call" },
    });

    expect(within(list).queryByText("Hotel limits on business trips")).toBeNull();
    expect(within(list).getByText("On-call escalation steps")).toBeTruthy();
  });

  it("shows a saved answer whose sources were not kept, and a saved refusal", async () => {
    chatApi({
      "GET /api/conversations/c-2/messages": [
        makeMessage({ id: 5, content: "Who approves trips?", rewrite: "Who approves business trips?" }),
        makeMessage({ id: 6, role: "assistant", content: "Your manager [1].", sources: null }),
        makeMessage({ id: 7, content: "Is there a ski allowance?" }),
        makeMessage({ id: 8, role: "assistant", content: "", refusal: "model" }),
      ],
    });
    await renderApp("/chat");

    await openConversation("On-call");

    // Without its source, [1] stays plain text rather than a link to nowhere.
    expect(await screen.findByText("Your manager [1].")).toBeTruthy();
    expect(screen.getByText("Searched as: “Who approves business trips?”")).toBeTruthy();
    const refusal = screen.getByRole("article", { name: "No answer" });
    expect(within(refusal).getByText(REFUSAL_TEXT.model)).toBeTruthy();
    expect(within(refusal).queryByText("model")).toBeNull();
  });

  it.each([
    ["gate", NOT_COVERED, REFUSAL_TEXT.gate],
    ["model", NOT_COVERED, REFUSAL_TEXT.model],
    ["no_citations", "This answer couldn't be checked.", REFUSAL_TEXT.no_citations],
    ["something_new", NOT_COVERED, "No answer could be written from the documents you can see."],
  ])("explains a %s refusal in words, never its code", async (code, title, detail) => {
    chatApi({
      "GET /api/conversations/c-2/messages": [
        makeMessage({ id: 7, content: "Is there a ski allowance?" }),
        makeMessage({ id: 8, role: "assistant", content: "", refusal: code }),
      ],
    });
    await renderApp("/chat");

    await openConversation("On-call");

    const refusal = await screen.findByRole("article", { name: "No answer" });
    expect(within(refusal).getByText(title)).toBeTruthy();
    expect(within(refusal).getByText(detail)).toBeTruthy();
    expect(refusal.textContent).not.toContain(code);
  });

  it("says a conversation is not found, the same as another user's", async () => {
    chatApi({
      "GET /api/conversations/c-2/messages": json(
        { detail: "Conversation not found." },
        { status: 404 },
      ),
    });
    await renderApp("/chat");

    await openConversation("On-call");

    expect((await screen.findByRole("alert")).textContent).toContain("Conversation not found");
  });

  it("loads the new user's conversations after switching user", async () => {
    const fetchMock = chatApi();
    await renderApp("/chat");
    const list = await screen.findByRole("navigation", { name: "Conversations" });
    await within(list).findByText("Hotel limits on business trips");

    const trigger = await screen.findByRole("button", { name: /^Switch user:/ });
    fireEvent.keyDown(trigger, { key: "Enter" });
    const menu = await screen.findByRole("menu");
    fireEvent.click(within(menu).getByRole("menuitemradio", { name: /Hana/ }));

    const hanaList = await screen.findByRole("navigation", { name: "Conversations" });
    expect(await within(hanaList).findByText("Parental leave")).toBeTruthy();
    expect(screen.queryByText("Hotel limits on business trips")).toBeNull();
    expect(requestsTo(fetchMock, "/api/conversations").map((request) => request.user)).toEqual([
      "alice",
      "hana",
    ]);
  });
});

describe("chat: asking", () => {
  it("shows the rewrite, streams a preview, then replaces it with the checked answer", async () => {
    const { stream, fetchMock } = streamApi();
    await renderApp("/chat");
    await openConversation("Hotel limits");
    await screen.findByText("How much can I spend on a hotel night?");
    await screen.findByRole("option", { name: "northwind" });
    fireEvent.change(screen.getByRole("combobox", { name: "Search in" }), {
      target: { value: "northwind" },
    });

    await ask(FOLLOW_UP);

    expect(screen.getByText(FOLLOW_UP)).toBeTruthy();
    expect(screen.getByText("Searching your documents…")).toBeTruthy();
    expect(screen.getByRole("button", { name: "Stop" })).toBeTruthy();
    const [request] = fetchMock.mock.calls.filter(([input]) => String(input).endsWith("/stream"));
    expect(JSON.parse(String(request[1]?.body))).toEqual({
      question: FOLLOW_UP,
      filters: { collections: ["northwind"] },
    });

    await send(stream, "rewrite", { question: FOLLOW_UP, rewritten: REWRITTEN });
    expect(screen.getByText(`Searched as: “${REWRITTEN}”`)).toBeTruthy();

    const source = makeNorthwindSource(1, {
      excerpt: "London is on the high-cost list. The limit there is 220 EUR per night.",
      highlights: [{ start: 33, end: 70 }],
    });
    await send(stream, "retrieval", { passages: [asPassage(source)], gate: "passed", cached: false });
    await send(stream, "token", { text: "London is on the " });
    await send(stream, "token", { text: "high-cost list [1]" });

    const preview = screen.getByRole("article", { name: "Answer, streaming" });
    expect(preview.textContent).toContain("London is on the high-cost list");
    expect(within(preview).queryByRole("link")).toBeNull();

    await send(
      stream,
      "answer",
      makeAnswerEvent({
        answer: "The limit in London is 220 EUR per night [1].",
        sources: [source],
        retrieved: [asPassage(source)],
        rewrite: REWRITTEN,
      }),
    );
    await send(stream, "done");

    expect(screen.queryByRole("article", { name: "Answer, streaming" })).toBeNull();
    expect(screen.queryByText(/high-cost list \[1\]/)).toBeNull();
    const answers = screen.getAllByRole("article", { name: "Answer" });
    const latest = answers[answers.length - 1];
    expect(latest.textContent).toContain("The limit in London is 220 EUR per night");
    expect(within(latest).getByRole("link", { name: "Source 1" })).toBeTruthy();
    expect(within(latest).getByText("1 citation checked")).toBeTruthy();
    expect(await screen.findByRole("button", { name: "Ask" })).toBeTruthy();
    // The panel shows the newest answer's source, with its supporting sentence marked.
    const mark = sourcesPanel().querySelector("mark");
    expect(mark?.textContent).toBe("The limit there is 220 EUR per night.");
  });

  it("starts an untitled conversation, and lists the title the server gives it", async () => {
    const stream = liveStream();
    let created = false;
    let answered = false;
    const fetchMock = chatApi({
      "GET /api/conversations": () =>
        created
          ? [makeConversation({ id: "new-1", title: answered ? "Who approves trips?" : null })]
          : [],
      "POST /api/conversations": () => {
        created = true;
        return json(makeConversation({ id: "new-1", title: null }), { status: 201 });
      },
      "POST /api/conversations/new-1/ask/stream": () => stream.response,
    });
    await renderApp("/chat");
    await screen.findByText(/No conversations yet/);

    await ask("Who approves trips?");
    await send(stream, "retrieval", { passages: [], gate: "passed", cached: false });
    answered = true;
    await send(stream, "answer", makeAnswerEvent({ answer: "Your manager [1]." }));
    await send(stream, "done");

    const [creation] = fetchMock.mock.calls.filter(
      ([input, init]) => String(input) === "/api/conversations" && init?.method === "POST",
    );
    // The server names the conversation after its first question; the client sends no title.
    expect(JSON.parse(String(creation[1]?.body))).toEqual({});
    const list = screen.getByRole("navigation", { name: "Conversations" });
    expect(
      await within(list).findByRole("button", { current: true, name: /Who approves trips\?/ }),
    ).toBeTruthy();
    expect(
      await screen.findByRole("heading", { name: "Who approves trips?", level: 1 }),
    ).toBeTruthy();
  });

  it("drops the preview and shows the error when the stream fails mid-answer", async () => {
    const { stream } = streamApi();
    await renderApp("/chat");
    await openConversation("Hotel limits");
    await screen.findByText("How much can I spend on a hotel night?");

    await ask(FOLLOW_UP);
    await send(stream, "retrieval", { passages: [], gate: "passed", cached: false });
    await send(stream, "token", { text: "London is" });
    expect(screen.getByText(/London is/)).toBeTruthy();
    await send(stream, "error", { message: "The model provider is having problems." });
    await send(stream, "done");

    const alert = screen.getByRole("alert");
    expect(alert.textContent).toContain("The answer was interrupted.");
    expect(alert.textContent).toContain("The model provider is having problems.");
    expect(screen.queryByText(/London is/)).toBeNull();
    expect(within(alert).getByRole("button", { name: "Try again" })).toBeTruthy();
  });

  it("shows a gate refusal with the closest passages, and never a preview", async () => {
    const { stream } = streamApi();
    await renderApp("/chat");
    await openConversation("Hotel limits");
    await screen.findByText("How much can I spend on a hotel night?");
    const closest = asPassage(makeNorthwindSource(3, { title: "On-call handbook" }));

    await ask("What is the ski allowance?");
    await send(stream, "retrieval", { passages: [closest], gate: "refused", cached: false });
    expect(screen.queryByRole("article", { name: "Answer, streaming" })).toBeNull();
    await send(
      stream,
      "answer",
      makeAnswerEvent({
        answer: "",
        insufficient_evidence: true,
        refusal: "gate",
        sources: [],
        retrieved: [closest],
      }),
    );
    await send(stream, "done");

    const refusal = screen.getByRole("article", { name: "No answer" });
    expect(within(refusal).getByText("No answer")).toBeTruthy();
    const passages = within(refusal).getByRole("list", { name: "Closest passages" });
    expect(within(passages).getByText("On-call handbook · Travel › Accommodation")).toBeTruthy();
  });

  it("scrolls to and highlights the source a citation chip points to", async () => {
    chatApi({
      "GET /api/conversations/c-1/messages": [
        HISTORY[0],
        { ...HISTORY[1], content: "Up to 150 EUR [1], with approval above it [2].", sources: [
          makeNorthwindSource(1),
          makeNorthwindSource(2),
        ] },
      ],
    });
    await renderApp("/chat");
    await openConversation("Hotel limits");

    fireEvent.click(await screen.findByRole("link", { name: "Source 2" }));

    const card = document.getElementById("src-2") as HTMLElement;
    await waitFor(() => expect(card.getAttribute("data-highlighted")).toBe("true"));
    expect(document.activeElement).toBe(card);
    expect(document.getElementById("src-1")?.getAttribute("data-highlighted")).toBe("false");
  });

  it("asks for a question of at least three characters", async () => {
    const fetchMock = chatApi();
    await renderApp("/chat");

    await ask("hi");

    expect(screen.getByRole("alert").textContent).toContain("at least 3 characters");
    expect(fetchMock.mock.calls.some(([, init]) => init?.method === "POST")).toBe(false);
  });
});

describe("chat: the agent", () => {
  const search = { id: "a", name: "search_docs", arguments: { query: "hotel limit" } };
  const sum = { id: "b", name: "calculate", arguments: { expression: "150 - 120" } };
  const found = {
    ...search, ok: true, summary: "2 passages: evidence [1], [2]", duration_ms: 410, draft: null,
  };
  const failed = {
    ...sum, ok: false, summary: "Only numbers are allowed", duration_ms: 2, draft: null,
  };
  const ticket = {
    id: "t",
    name: "create_ticket",
    arguments: {},
    ok: true,
    summary: "Drafted a ticket",
    duration_ms: 1,
    draft: { title: "Update <b>limits</b>", body: "Raise it to 150 EUR.", priority: "high" as const },
  };

  it("shows why it was chosen, its steps as they happen, then the checked answer", async () => {
    const { stream, fetchMock } = streamApi();
    await renderApp("/chat");
    await openConversation("Hotel limits");
    await screen.findByText("How much can I spend on a hotel night?");

    await ask("Compare the limits");
    await send(stream, "route", { reason: "It compares two policies." });
    await send(stream, "step", { step: 1, worker: null });
    await send(stream, "token", { text: "Let me look." });
    expect(screen.getByTestId("answer-preview").textContent).toContain("Let me look.");
    await send(stream, "tool_call", { step: 1, ...search });
    await send(stream, "tool_call", { step: 1, ...sum });

    // What it wrote before calling a tool was not the answer.
    expect(screen.queryByTestId("answer-preview")).toBeNull();
    expect(screen.getByText("Routed to the agent: It compares two policies.")).toBeTruthy();
    const steps = screen.getByRole("list", { name: "Agent steps" });
    expect(within(steps).getByText('search_docs(query="hotel limit")')).toBeTruthy();
    expect(within(steps).getAllByText("Running…")).toHaveLength(2);

    await send(stream, "tool_result", { step: 1, ...found });
    await send(stream, "tool_result", { step: 1, ...failed });
    expect(within(steps).getByText(/Step 1 · search_docs, calculate · 2 calls at once · 410 ms/)).toBeTruthy();
    expect(within(steps).getByText("Only numbers are allowed")).toBeTruthy();
    expect(steps.querySelector("details")?.open).toBe(true);

    await send(
      stream,
      "answer",
      makeAnswerEvent({
        answer: "It rose [1].",
        prompt_version: "agent-1",
        steps: [{ step: 1, worker: null, calls: [found, failed] }],
      }),
    );
    await send(stream, "done");

    expect(screen.getByText(/It rose/)).toBeTruthy();
    expect(screen.getByText(/agent-1 · 1 step with tools/)).toBeTruthy();
    expect(screen.getByRole("list", { name: "Agent steps" }).querySelector("details")?.open).toBe(false);
    // Unchecked, the server's router chooses.
    expect(askedWith(fetchMock)).toEqual({ question: "Compare the limits" });
  });

  it("asks for the agent when agent mode is on", async () => {
    const { fetchMock } = streamApi();
    await renderApp("/chat");
    await openConversation("Hotel limits");
    await screen.findByText("How much can I spend on a hotel night?");

    fireEvent.click(screen.getByRole("checkbox", { name: "Agent mode" }));
    await ask("Compare the limits");

    await waitFor(() =>
      expect(requestsTo(fetchMock, "/api/conversations/c-1/ask/stream")).toHaveLength(1),
    );
    expect(askedWith(fetchMock)).toEqual({ question: "Compare the limits", mode: "agent" });
  });

  it("shows a saved ticket draft as text, says nothing was created, and offers no approval", async () => {
    chatApi({
      "GET /api/conversations/c-1/messages": [
        makeMessage({ id: 1, content: "Open a ticket" }),
        makeMessage({
          id: 2,
          role: "assistant",
          content: "I drafted a ticket.",
          sources: [],
          steps: [{ step: 1, worker: null, calls: [ticket] }],
        }),
      ],
    });
    await renderApp("/chat");
    await openConversation("Hotel limits");

    const draft = await screen.findByRole("region", { name: "Ticket draft" });
    expect(within(draft).getByText("Update <b>limits</b>")).toBeTruthy();
    expect(within(draft).getByText("Only a draft: no ticket was created.")).toBeTruthy();
    expect(within(draft).queryByRole("button")).toBeNull();
  });

  it.each(["step_limit", "token_budget", "timeout"])("explains a run stopped by %s", async (code) => {
    const { stream } = streamApi();
    await renderApp("/chat");
    await openConversation("Hotel limits");
    await screen.findByText("How much can I spend on a hotel night?");

    await ask("Compare everything");
    await send(
      stream,
      "answer",
      makeAnswerEvent({
        answer: "", insufficient_evidence: true, refusal: code, sources: [], retrieved: [], steps: [],
      }),
    );

    expect(screen.getByText("The agent stopped before it had an answer.")).toBeTruthy();
    expect(screen.queryByText(code)).toBeNull();
  });
});

describe("chat: a run that waits for approval", () => {
  const call = { id: "t", name: "create_ticket", arguments: { title: "Update" } };
  const created = { ...call, ok: true, summary: "Ticket #7 created", duration_ms: 1, draft: null };
  const approved = makeApproval({ status: "approved", ticket_id: 7, decided_by: "alice" });
  const waiting = [
    makeMessage({ id: 1, content: "Create a ticket" }),
    makeMessage({
      id: 2, role: "assistant", content: "", sources: [], steps: [], approvals: [makeApproval()],
    }),
  ];
  const card = () => screen.findByRole("region", { name: "Ticket for approval" });
  const question = () => screen.getByRole("textbox", { name: "Question" }) as HTMLInputElement;

  async function openWaiting(extra: Record<string, unknown> = {}) {
    const resumed = liveStream();
    const fetchMock = chatApi({
      "GET /api/conversations/c-1/messages": waiting,
      "POST /api/agent/t-1/approve": () => resumed.response,
      ...extra,
    });
    await renderApp("/chat");
    await openConversation("Hotel limits");
    return { resumed, fetchMock, shown: await card() };
  }

  it("pauses on the draft, takes no other question, and goes on once approved", async () => {
    const asked = liveStream();
    const resumed = liveStream();
    chatApi({
      "POST /api/conversations/c-1/ask/stream": () => asked.response,
      "POST /api/agent/t-1/approve": () => resumed.response,
    });
    await renderApp("/chat");
    await openConversation("Hotel limits");
    await screen.findByText("How much can I spend on a hotel night?");
    await ask("Create a ticket");
    await send(asked, "route", { reason: "It creates a ticket." });
    await send(asked, "step", { step: 1, worker: null });
    await send(asked, "tool_call", { step: 1, ...call });
    await send(asked, "approval", {
      message_id: 2, approval: makeApproval(), rewrite: null, steps: [],
    });
    await send(asked, "done");

    const shown = await card();
    expect(within(shown).getByText("Awaiting your approval")).toBeTruthy();
    expect(screen.getByText("Paused: waiting for your approval")).toBeTruthy();
    expect(screen.getByText("Waiting for your approval")).toBeTruthy();
    expect(question().disabled).toBe(true);

    fireEvent.click(within(shown).getByRole("button", { name: "Approve and create" }));
    await send(resumed, "approved", approved);
    expect(await screen.findByText("Ticket #7 created")).toBeTruthy();
    // Stopping would only stop showing a run that the server finishes anyway.
    expect((screen.getByRole("button", { name: "Working…" }) as HTMLButtonElement).disabled).toBe(true);
    await send(resumed, "tool_result", { step: 1, ...created });
    await send(resumed, "step", { step: 2, worker: null });
    await send(resumed, "token", { text: "Done" });
    await send(
      resumed,
      "answer",
      makeAnswerEvent({
        answer: "Ticket #7 was created.", sources: [], retrieved: [],
        steps: [{ step: 1, worker: null, calls: [created] }],
      }),
    );
    await send(resumed, "done");

    expect(screen.getByText("Ticket #7 was created.")).toBeTruthy();
    expect(within(await card()).queryByRole("button")).toBeNull();
    expect(question().disabled).toBe(false);
  });

  it("resumes a run found waiting after a reload, with the draft as edited", async () => {
    const { resumed, fetchMock, shown } = await openWaiting();

    fireEvent.click(within(shown).getByRole("button", { name: "Edit" }));
    fireEvent.change(within(shown).getByRole("textbox", { name: "Title" }), {
      target: { value: "Raise both limits" },
    });
    fireEvent.change(within(shown).getByRole("combobox", { name: "Priority" }), {
      target: { value: "high" },
    });
    fireEvent.click(within(shown).getByRole("button", { name: "Approve and create" }));
    await send(resumed, "approved", approved);
    await send(resumed, "tool_result", { step: 1, ...created });

    const [sent] = requestsTo(fetchMock, "/api/agent/t-1/approve");
    expect(sent).toBeTruthy();
    const body = fetchMock.mock.calls.find(([input]) => String(input).endsWith("/approve"))?.[1]?.body;
    expect(JSON.parse(String(body))).toEqual({
      approval_id: 11,
      draft: { ...makeApproval().ticket, title: "Raise both limits", priority: "high" },
    });
    // Shown once, in its place, with the call that had been waiting.
    expect(screen.getAllByText("Create a ticket")).toHaveLength(1);
    expect(screen.getAllByText("Ticket #7 created").length).toBeGreaterThan(0);
  });

  it("says what went wrong when the server refuses, and still waits", async () => {
    const { shown } = await openWaiting({
      "POST /api/agent/t-1/approve": () =>
        json({ detail: "This was already approved or rejected." }, { status: 409 }),
    });

    fireEvent.click(within(shown).getByRole("button", { name: "Approve and create" }));

    expect(await within(shown).findByRole("alert")).toBeTruthy();
    expect(within(shown).getByText("This was already approved or rejected.")).toBeTruthy();
    expect(question().disabled).toBe(true);
  });

  it("rejects with a reason, creates nothing, and takes questions again", async () => {
    const rejected = makeApproval({
      status: "rejected", decided_by: "alice", reason: "Not my call",
    });
    const { fetchMock, shown } = await openWaiting({
      "POST /api/agent/t-1/reject": () => rejected,
    });

    fireEvent.click(within(shown).getByRole("button", { name: "Reject" }));
    fireEvent.change(within(shown).getByRole("textbox", { name: "Reason (optional)" }), {
      target: { value: " Not my call " },
    });
    fireEvent.click(within(shown).getByRole("button", { name: "Reject the ticket" }));

    expect(await screen.findByText("Rejected")).toBeTruthy();
    expect(screen.getByText(/rejected by alice · “Not my call”/)).toBeTruthy();
    expect(question().disabled).toBe(false);
    const body = fetchMock.mock.calls.find(([input]) => String(input).endsWith("/reject"))?.[1]?.body;
    expect(JSON.parse(String(body))).toEqual({ approval_id: 11, reason: "Not my call" });
  });

  it("does not offer to ask again when the connection is lost after approving", async () => {
    const { resumed, shown } = await openWaiting();
    fireEvent.click(within(shown).getByRole("button", { name: "Approve and create" }));
    await send(resumed, "approved", approved);
    await send(resumed, "error", { message: "The connection was lost." });

    expect(screen.getByText(/What you approved was created/)).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Try again" })).toBeNull();
  });

  it("marks the conversation in the list, and a link opens it", async () => {
    chatApi({
      "GET /api/conversations": [makeConversation({ awaiting_approval: true })],
      "GET /api/conversations/c-1/messages": waiting,
    });
    await renderApp("/chat?conversation=c-1");

    expect(await card()).toBeTruthy();
    expect(await screen.findByText("Agent · awaiting approval")).toBeTruthy();
  });

  it("names the worker of each step when a supervisor shares the work", async () => {
    const step = { step: 1, worker: "researcher", calls: [created] };
    await openWaiting({
      "GET /api/conversations/c-1/messages": [
        waiting[0],
        makeMessage({ id: 2, role: "assistant", content: "Done.", sources: [], steps: [step],
          approvals: [approved] }),
      ],
    });

    expect(screen.getByText(/Step 1 · researcher · create_ticket/)).toBeTruthy();
  });
});
