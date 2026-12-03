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

/** What the shell asks for on every page: /me, /users and /health. */
export function shellHandlers(): Record<string, FakeHandler> {
  return {
    "GET /api/users": USERS,
    "GET /api/me": ({ user }: FakeRequest) =>
      USERS.find((candidate) => candidate.user_id === user) ??
      json({ detail: "Unknown user." }, { status: 401 }),
    "GET /api/health": {
      status: "ok",
      llm_provider: "fake",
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
