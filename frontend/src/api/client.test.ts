import { afterEach, describe, expect, it, vi } from "vitest";

import { makeDocument, makeDocumentDetail, makeJob, makeResponse } from "@/test/fixtures";

import {
  ApiError,
  askQuestion,
  cancelJob,
  deleteDocument,
  deleteDocuments,
  downloadDocument,
  filenameFromDisposition,
  getConfig,
  getDocument,
  isNotFoundError,
  listDocuments,
  listJobs,
  retryJob,
  updateDocument,
  uploadDocument,
} from "./client";

const DOCUMENT = makeDocument();
const getDocuments = () => listDocuments();

function stubFetch(response: Response | Error) {
  const mock = vi.fn(() =>
    response instanceof Error ? Promise.reject(response) : Promise.resolve(response),
  );
  vi.stubGlobal("fetch", mock);
  return mock;
}

function json(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), { status });
}

async function failure(call: () => Promise<unknown>): Promise<ApiError> {
  const error: unknown = await call().catch((caught: unknown) => caught);
  expect(error).toBeInstanceOf(ApiError);
  return error as ApiError;
}

describe("api client", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("returns the parsed body", async () => {
    stubFetch(json([DOCUMENT]));

    expect(await getDocuments()).toEqual({ items: [DOCUMENT], total: 1 });
  });

  it("reads the upload limits from the config endpoint", async () => {
    const mock = stubFetch(json({ upload_types: [".md", ".txt"], max_upload_mb: 20 }));

    expect(await getConfig()).toEqual({ upload_types: [".md", ".txt"], max_upload_mb: 20 });
    const [path] = mock.mock.calls[0] as unknown as [string];
    expect(path).toBe("/api/config");
  });

  it("sends the current user on every request, alongside the caller's headers", async () => {
    const mock = stubFetch(json(makeResponse()));
    localStorage.setItem("groundwork.user", "hana");

    await askQuestion({ question: "Who sells anvils?" });

    const [, init] = mock.mock.calls[0] as unknown as [string, RequestInit];
    const headers = new Headers(init.headers);
    expect(headers.get("X-User")).toBe("hana");
    expect(headers.get("Content-Type")).toBe("application/json");
    localStorage.clear();
  });

  it("acts as alice until a user is chosen", async () => {
    const mock = stubFetch(json([]));

    await getDocuments();

    const [, init] = mock.mock.calls[0] as unknown as [string, RequestInit];
    expect(new Headers(init.headers).get("X-User")).toBe("alice");
  });

  it("does not warn about a response that matches its schema", async () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    stubFetch(json(makeResponse()));

    await askQuestion({ question: "Who sells anvils?" });

    expect(warn).not.toHaveBeenCalled();
  });

  it("warns about an unexpected response but still returns it", async () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const renamed = { ...DOCUMENT, chunks: undefined, chunk_count: 12 };
    stubFetch(json([renamed]));

    expect((await getDocuments()).items).toEqual([renamed]);
    expect(warn).toHaveBeenCalledOnce();
    expect(warn.mock.calls[0]?.[0]).toBe("Unexpected response from /api/documents");
  });

  it("posts questions as JSON", async () => {
    const mock = stubFetch(json(makeResponse()));

    await askQuestion({ question: "Who sells anvils?" });

    const [path, init] = mock.mock.calls[0] as unknown as [string, RequestInit];
    expect(path).toBe("/api/ask");
    expect(init.body).toBe('{"question":"Who sells anvils?"}');
  });

  it("surfaces the friendly detail from the API", async () => {
    stubFetch(json({ detail: "The LLM provider rejected the API key." }, 502));

    const error = await failure(getDocuments);

    expect(error.status).toBe(502);
    expect(error.message).toBe("The LLM provider rejected the API key.");
  });

  it("hides FastAPI's validation list", async () => {
    stubFetch(json({ detail: [{ loc: ["body"], msg: "too short", type: "string" }] }, 422));

    expect((await failure(getDocuments)).message).toBe(
      "Please check what you entered and try again.",
    );
  });

  it("copes with an HTML error page from a proxy", async () => {
    stubFetch(new Response("<html>Bad gateway</html>", { status: 502 }));

    expect((await failure(getDocuments)).message).toContain("status 502");
  });

  it("reports a network failure without the raw error", async () => {
    stubFetch(new TypeError("Failed to fetch"));

    const error = await failure(getDocuments);

    expect(error.status).toBe(0);
    expect(error.message).toBe("Could not reach the server. Check that the API is running.");
  });

  it("reports a success body that is not JSON", async () => {
    stubFetch(new Response("<html></html>", { status: 200 }));

    expect((await failure(getDocuments)).message).toContain("could not be read");
  });

  it("leaves an empty date out of an upload", async () => {
    const mock = stubFetch(json({ job_id: "j", doc_id: "d" }, 202));
    const file = new File(["text"], "notes.txt");

    await uploadDocument(file, { collection: "uploads", doc_type: "notes", doc_date: "" });

    const [, init] = mock.mock.calls[0] as unknown as [string, RequestInit];
    const form = init.body as FormData;
    expect(form.get("collection")).toBe("uploads");
    expect(form.get("doc_type")).toBe("notes");
    expect(form.has("doc_date")).toBe(false);
  });

  it("sends the library's filters as repeated query params and reads the total", async () => {
    const mock = stubFetch(
      new Response(JSON.stringify([DOCUMENT]), { headers: { "X-Total-Count": "412" } }),
    );

    const page = await listDocuments({
      collection: ["northwind", "books"],
      doc_type: [],
      mine: false,
      access_group: ["hr"],
      q: "policy",
      sort: "-title",
      offset: 0,
      limit: 25,
    });

    const [path] = mock.mock.calls[0] as unknown as [string];
    expect(path).toBe(
      "/api/documents?collection=northwind&collection=books&access_group=hr&q=policy&sort=-title&offset=0&limit=25",
    );
    expect(page).toEqual({ items: [DOCUMENT], total: 412 });
  });

  it("marks a 404 as not found, with the server's detail", async () => {
    stubFetch(json({ detail: "No such document." }, 404));

    const error = await failure(() => getDocument("secret"));

    expect(error.isNotFound).toBe(true);
    expect(isNotFoundError(error)).toBe(true);
    expect(error.detail).toBe("No such document.");
  });

  it("reads a document's details", async () => {
    const detail = makeDocumentDetail({ can_edit: true, jobs: [makeJob()] });
    const mock = stubFetch(json(detail));

    expect(await getDocument("doc 1")).toEqual(detail);
    expect((mock.mock.calls[0] as unknown as [string])[0]).toBe("/api/documents/doc%201");
  });

  it("patches a document as JSON", async () => {
    const mock = stubFetch(json(DOCUMENT));

    await updateDocument("doc-1", { title: "Leave policy", access_groups: [] });

    const [path, init] = mock.mock.calls[0] as unknown as [string, RequestInit];
    expect(path).toBe("/api/documents/doc-1");
    expect(init.method).toBe("PATCH");
    expect(init.body).toBe('{"title":"Leave policy","access_groups":[]}');
  });

  it("deletes one document, whose response has no body", async () => {
    const mock = stubFetch(new Response(null, { status: 204 }));

    await deleteDocument("doc-1");

    const [path, init] = mock.mock.calls[0] as unknown as [string, RequestInit];
    expect(path).toBe("/api/documents/doc-1");
    expect(init.method).toBe("DELETE");
  });

  it("bulk-deletes and reports which ids were not deleted", async () => {
    const mock = stubFetch(json({ deleted: ["a"], not_found: ["b"] }));

    expect(await deleteDocuments(["a", "b"])).toEqual({ deleted: ["a"], not_found: ["b"] });
    const [path, init] = mock.mock.calls[0] as unknown as [string, RequestInit];
    expect(path).toBe("/api/documents/delete");
    expect(init.body).toBe('{"doc_ids":["a","b"]}');
  });

  it("sends each access group of an upload as its own field", async () => {
    const mock = stubFetch(json({ job_id: "j", doc_id: null }, 202));

    await uploadDocument(new File(["text"], "notes.txt"), {
      collection: "uploads",
      doc_type: "notes",
      doc_date: "2026-03-01",
      access_groups: ["hr", "finance"],
    });

    const form = (mock.mock.calls[0] as unknown as [string, RequestInit])[1].body as FormData;
    expect(form.getAll("access_groups")).toEqual(["hr", "finance"]);
    expect(form.get("doc_date")).toBe("2026-03-01");
  });

  it("filters jobs by status and posts retry and cancel", async () => {
    const mock = stubFetch(json([makeJob()]));
    await listJobs({ status: ["failed", "dead"] });
    expect((mock.mock.calls[0] as unknown as [string])[0]).toBe(
      "/api/jobs?status=failed&status=dead",
    );

    const retried = stubFetch(json(makeJob({ status: "queued" })));
    await retryJob("job-1");
    const [retryPath, retryInit] = retried.mock.calls[0] as unknown as [string, RequestInit];
    expect([retryPath, retryInit.method]).toEqual(["/api/jobs/job-1/retry", "POST"]);

    const cancelled = stubFetch(json(makeJob({ status: "cancelled" })));
    await cancelJob("job-1");
    expect((cancelled.mock.calls[0] as unknown as [string])[0]).toBe("/api/jobs/job-1/cancel");
  });

  it("downloads a file with X-User, under the server's file name", async () => {
    localStorage.setItem("groundwork.user", "hana");
    const mock = stubFetch(
      new Response("file text", {
        headers: { "Content-Disposition": 'attachment; filename="leave policy.md"' },
      }),
    );
    const createObjectURL = vi.fn(() => "blob:file");
    vi.stubGlobal("URL", Object.assign(URL, { createObjectURL, revokeObjectURL: vi.fn() }));
    const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => undefined);

    await downloadDocument("doc-1", "fallback.md");

    const [path, init] = mock.mock.calls[0] as unknown as [string, RequestInit];
    expect(path).toBe("/api/documents/doc-1/file");
    expect(new Headers(init.headers).get("X-User")).toBe("hana");
    expect(click).toHaveBeenCalledOnce();
    expect((click.mock.instances[0] as unknown as HTMLAnchorElement).download).toBe(
      "leave policy.md",
    );
    localStorage.clear();
  });

  it("reads plain and encoded file names from Content-Disposition", () => {
    expect(filenameFromDisposition('attachment; filename="a b.md"')).toBe("a b.md");
    expect(filenameFromDisposition("attachment; filename*=UTF-8''r%C3%A9sum%C3%A9.pdf")).toBe(
      "résumé.pdf",
    );
    expect(filenameFromDisposition(null)).toBeNull();
  });
});
