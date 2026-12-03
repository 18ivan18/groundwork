import { afterEach, describe, expect, it, vi } from "vitest";

import { setCurrentUser } from "@/lib/currentUser";
import { json, liveStream, sseEvent, sseResponse } from "@/test/api";
import { makeAnswerEvent } from "@/test/fixtures";

import { ApiError, askStream } from "./client";
import type { StreamEvent } from "./types";

function stubFetch(response: Response | Error) {
  const mock = vi.fn<(input: RequestInfo | URL, init?: RequestInit) => Promise<Response>>(() =>
    response instanceof Error ? Promise.reject(response) : Promise.resolve(response),
  );
  vi.stubGlobal("fetch", mock);
  return mock;
}

async function collect(stream: AsyncIterable<StreamEvent>): Promise<StreamEvent[]> {
  const events: StreamEvent[] = [];
  for await (const event of stream) events.push(event);
  return events;
}

const types = (events: StreamEvent[]) => events.map((event) => event.type);

describe("askStream", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("posts the question as the current user and yields the events in order", async () => {
    setCurrentUser("hana");
    const answer = makeAnswerEvent();
    const mock = stubFetch(
      sseResponse([
        sseEvent("rewrite", { question: "And London?", rewritten: "Hotel limit in London?" }),
        sseEvent("retrieval", { passages: answer.retrieved, gate: "passed", cached: false }),
        sseEvent("token", { text: "A hotel " }),
        sseEvent("token", { text: "night" }),
        sseEvent("answer", answer),
        sseEvent("done"),
      ]),
    );

    const events = await collect(askStream("c 1", { question: "And London?" }));

    expect(types(events)).toEqual(["rewrite", "retrieval", "token", "token", "answer", "done"]);
    expect(events[4]).toEqual({ type: "answer", data: answer });
    const [path, init] = mock.mock.calls[0];
    expect(path).toBe("/api/conversations/c%201/ask/stream");
    expect(init?.method).toBe("POST");
    expect(new Headers(init?.headers).get("X-User")).toBe("hana");
    expect(JSON.parse(String(init?.body))).toEqual({ question: "And London?" });
  });

  it("reads events however the body is split into pieces", async () => {
    const text = sseEvent("token", { text: "über" }) + sseEvent("error", { message: "x" });
    const bytes = new TextEncoder().encode(text);
    // One byte per piece splits the two-byte ü as well as every line.
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        for (const byte of bytes) controller.enqueue(new Uint8Array([byte]));
        controller.close();
      },
    });
    stubFetch(new Response(body));

    expect(await collect(askStream("c-1", { question: "x?" }))).toEqual([
      { type: "token", data: { text: "über" } },
      { type: "error", data: { message: "x" } },
      { type: "done", data: {} },
    ]);
  });

  it("passes on an error event from the server", async () => {
    stubFetch(
      sseResponse([
        sseEvent("token", { text: "Partial" }),
        sseEvent("error", { message: "The model provider is having problems." }),
        sseEvent("done"),
      ]),
    );

    const events = await collect(askStream("c-1", { question: "x?" }));

    expect(events.slice(1)).toEqual([
      { type: "error", data: { message: "The model provider is having problems." } },
      { type: "done", data: {} },
    ]);
  });

  it("skips events it does not know", async () => {
    stubFetch(
      sseResponse([sseEvent("ping", {}), sseEvent("answer", makeAnswerEvent()), sseEvent("done")]),
    );

    expect(types(await collect(askStream("c-1", { question: "x?" })))).toEqual(["answer", "done"]);
  });

  it("turns a dropped connection into an error and ends", async () => {
    const stream = liveStream();
    stubFetch(stream.response);
    const events: StreamEvent[] = [];
    const reading = (async () => {
      for await (const event of askStream("c-1", { question: "x?" })) {
        events.push(event);
        if (event.type === "token") stream.drop();
      }
    })();
    stream.send("token", { text: "Par" });
    await reading;

    expect(events).toEqual([
      { type: "token", data: { text: "Par" } },
      { type: "error", data: { message: expect.stringContaining("connection") } },
      { type: "done", data: {} },
    ]);
  });

  it("turns a stream that ends without its answer into an error", async () => {
    stubFetch(sseResponse([sseEvent("token", { text: "Par" })]));

    const events = await collect(askStream("c-1", { question: "x?" }));

    expect(types(events)).toEqual(["token", "error", "done"]);
  });

  it("stops quietly when aborted", async () => {
    const stream = liveStream();
    stubFetch(stream.response);
    const controller = new AbortController();
    const events: StreamEvent[] = [];
    const reading = (async () => {
      for await (const event of askStream("c-1", { question: "x?" }, controller.signal)) {
        events.push(event);
        controller.abort();
      }
    })();
    stream.send("token", { text: "Par" });
    await reading;

    expect(types(events)).toEqual(["token"]);
  });

  it("throws the server's message when the stream does not open", async () => {
    stubFetch(json({ detail: "Conversation not found." }, { status: 404 }));

    const error = await collect(askStream("c-1", { question: "x?" })).catch((caught: unknown) => caught);

    expect(error).toBeInstanceOf(ApiError);
    expect((error as ApiError).isNotFound).toBe(true);
    expect((error as ApiError).message).toBe("Conversation not found.");
  });
});
