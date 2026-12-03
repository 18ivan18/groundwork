// A fake API for component tests: answers fetch by method and path, and sees who is asking.
import { vi } from "vitest";

import { USERS } from "./fixtures";

export interface FakeRequest {
  url: URL;
  /** The X-User header. */
  user: string;
  init: RequestInit;
}

/** A body to send as JSON, a Response to send as it is, or a function of the request. */
export type FakeHandler = unknown;

export function json(body: unknown, init: ResponseInit = {}): Response {
  return new Response(JSON.stringify(body), {
    ...init,
    headers: { "Content-Type": "application/json", ...init.headers },
  });
}

/** One Server-Sent Event as the API writes it. */
export function sseEvent(event: string, data: unknown = {}): string {
  return `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`;
}

/** A text/event-stream response whose body arrives in exactly these pieces, then ends. */
export function sseResponse(chunks: string[]): Response {
  const encoder = new TextEncoder();
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(encoder.encode(chunk));
      controller.close();
    },
  });
  return new Response(body, { headers: { "Content-Type": "text/event-stream" } });
}

/**
 * A stream the test writes to while the screen reads it: `send` an event, then `close` it or
 * `drop` the connection. `response` is what the fake API answers with.
 */
export function liveStream() {
  const encoder = new TextEncoder();
  let controller!: ReadableStreamDefaultController<Uint8Array>;
  const body = new ReadableStream<Uint8Array>({
    start(started) {
      controller = started;
    },
  });
  return {
    response: new Response(body, { headers: { "Content-Type": "text/event-stream" } }),
    send(event: string, data: unknown = {}) {
      controller.enqueue(encoder.encode(sseEvent(event, data)));
    },
    close() {
      controller.close();
    },
    drop() {
      controller.error(new TypeError("network error"));
    },
  };
}

/** What the shell asks for on every page: /me, /users and /health. */
export function shellHandlers(): Record<string, FakeHandler> {
  return {
    "GET /api/users": USERS,
    "GET /api/me": ({ user }: FakeRequest) =>
      USERS.find((candidate) => candidate.user_id === user) ??
      json({ detail: "Unknown user." }, { status: 401 }),
    "GET /api/health": {
      status: "ok",
      llm_model: "fake",
      embedder: "fake-embedder",
      documents: 0,
      chunks: 0,
      active_index: "window-400-header",
    },
  };
}

/**
 * Stub fetch. Keys are "METHOD /api/path" (query string ignored; read it from `url`). Unknown
 * paths answer 404 like the API. Includes shellHandlers unless overridden.
 */
export function mockApi(handlers: Record<string, FakeHandler> = {}) {
  const all = { ...shellHandlers(), ...handlers };
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init: RequestInit = {}) => {
    const url = new URL(String(input), "http://localhost");
    const user = new Headers(init.headers).get("X-User") ?? "";
    const handler = all[`${(init.method ?? "GET").toUpperCase()} ${url.pathname}`];
    if (handler === undefined) return json({ detail: "Not found." }, { status: 404 });
    const result: unknown =
      typeof handler === "function"
        ? await (handler as (request: FakeRequest) => unknown)({ url, user, init })
        : handler;
    return result instanceof Response ? result : json(result);
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

/** The requests sent to a path, as [user, url]. */
export function requestsTo(fetchMock: ReturnType<typeof mockApi>, path: string) {
  return fetchMock.mock.calls.flatMap(([input, init]) => {
    const url = new URL(String(input), "http://localhost");
    if (url.pathname !== path) return [];
    return [{ user: new Headers(init?.headers).get("X-User"), url }];
  });
}
