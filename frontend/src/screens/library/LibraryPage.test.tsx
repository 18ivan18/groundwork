import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import type { Job, LibraryDocument } from "@/api/types";
import { json, mockApi, requestsTo, type FakeRequest } from "@/test/api";
import { makeDocument, makeJob } from "@/test/fixtures";
import { renderApp } from "@/test/renderApp";

const FACETS = {
  collections: ["engineering", "northwind"],
  doc_types: ["notes", "policy"],
  formats: ["md"],
  access_groups: ["everyone", "hr"],
  owners: ["filip", "hana"],
};

/** GET /api/documents answering `documents` paged by offset/limit, with X-Total-Count. */
function documentsHandler(documents: LibraryDocument[], total = documents.length) {
  return ({ url }: FakeRequest) => {
    const offset = Number(url.searchParams.get("offset") ?? 0);
    const limit = Number(url.searchParams.get("limit") ?? 500);
    return json(documents.slice(offset, offset + limit), {
      headers: { "X-Total-Count": String(total) },
    });
  };
}

function libraryApi({
  documents = [makeDocument()],
  total,
  jobs = [],
}: { documents?: LibraryDocument[]; total?: number; jobs?: Job[] | (() => Job[]) } = {}) {
  return mockApi({
    "GET /api/documents": documentsHandler(documents, total),
    "GET /api/library/facets": FACETS,
    "GET /api/jobs": typeof jobs === "function" ? () => jobs() : jobs,
  });
}

function manyDocuments(count: number) {
  return Array.from({ length: count }, (_, index) =>
    makeDocument({ doc_id: `doc-${index}`, title: `Doc ${String(index).padStart(2, "0")}` }),
  );
}

/** The table's page requests (the header's count request asks for one row). */
function listRequests(fetchMock: ReturnType<typeof mockApi>) {
  return requestsTo(fetchMock, "/api/documents")
    .map(({ url }) => url.searchParams)
    .filter((params) => params.get("limit") !== "1");
}

/** The library table, once loaded (the loading skeleton is a table too). */
async function table() {
  const header = await screen.findByRole("columnheader", { name: /Title/ });
  return header.closest("table");
}

function rowNames() {
  const libraryTable = screen.getByRole("columnheader", { name: /Title/ }).closest("table");
  if (!libraryTable) throw new Error("No library table");
  return within(libraryTable)
    .getAllByRole("row")
    .slice(1)
    .map((row) => within(row).getAllByRole("cell")[1].textContent);
}

describe("library filters", () => {
  it("reads the filters from the URL and sends them to the API", async () => {
    const fetchMock = libraryApi({ documents: manyDocuments(60) });
    await renderApp(
      "/library?collection=northwind&type=policy&access=hr&owner=me&q=leave&sort=-doc_date&page=2",
    );
    await table();

    const params = listRequests(fetchMock).at(-1) ?? new URLSearchParams();
    expect(params.getAll("collection")).toEqual(["northwind"]);
    expect(params.getAll("doc_type")).toEqual(["policy"]);
    expect(params.getAll("access_group")).toEqual(["hr"]);
    expect(params.get("mine")).toBe("true");
    expect(params.get("q")).toBe("leave");
    expect(params.get("sort")).toBe("-doc_date");
    expect(params.get("offset")).toBe("25");
    expect(params.get("limit")).toBe("25");

    expect((screen.getByLabelText("Collection") as HTMLSelectElement).value).toBe("northwind");
    expect((screen.getByLabelText("Owner") as HTMLSelectElement).value).toBe("me");
    expect((screen.getByLabelText("Search titles") as HTMLInputElement).value).toBe("leave");
  });

  it("writes a chosen filter to the URL and goes back to page 1", async () => {
    const fetchMock = libraryApi({ documents: manyDocuments(60) });
    const { router } = await renderApp("/library?page=2");
    await table();
    await screen.findByRole("option", { name: "northwind" });

    fireEvent.change(screen.getByLabelText("Collection"), { target: { value: "northwind" } });
    await waitFor(() => expect(router.state.location.href).toBe("/library?collection=northwind"));
    await waitFor(() =>
      expect(listRequests(fetchMock).at(-1)?.getAll("collection")).toEqual(["northwind"]),
    );

    fireEvent.change(screen.getByLabelText("Owner"), { target: { value: "me" } });
    await waitFor(() =>
      expect(router.state.location.href).toBe("/library?collection=northwind&owner=me"),
    );
  });

  it("writes the search text to the URL after a pause in typing", async () => {
    const fetchMock = libraryApi();
    const { router } = await renderApp("/library");
    await table();

    fireEvent.change(screen.getByLabelText("Search titles"), { target: { value: "expense" } });
    await waitFor(() => expect(router.state.location.href).toBe("/library?q=expense"));
    await waitFor(() => expect(listRequests(fetchMock).at(-1)?.get("q")).toBe("expense"));
  });

  it("clears every filter but keeps the sort", async () => {
    libraryApi();
    const { router } = await renderApp("/library?collection=northwind&status=indexed&sort=-title");
    await table();

    fireEvent.click(screen.getByRole("button", { name: "Clear filters" }));
    await waitFor(() => expect(router.state.location.href).toBe("/library?sort=-title"));
  });
});

describe("library sort and pages", () => {
  it("sorts by a column header, and back the other way", async () => {
    const fetchMock = libraryApi();
    const { router } = await renderApp("/library");
    await table();

    const title = screen.getByRole("columnheader", { name: /Title/ });
    expect(title.getAttribute("aria-sort")).toBe("ascending");
    // Collection, Type and the others don't sort.
    expect(
      within(screen.getByRole("columnheader", { name: "Collection" })).queryByRole("button"),
    ).toBeNull();

    fireEvent.click(within(title).getByRole("button"));
    await waitFor(() => expect(router.state.location.href).toBe("/library?sort=-title"));
    expect(screen.getByRole("columnheader", { name: /Title/ }).getAttribute("aria-sort")).toBe(
      "descending",
    );

    // Dates start with the newest.
    fireEvent.click(within(screen.getByRole("columnheader", { name: /Date/ })).getByRole("button"));
    await waitFor(() => expect(router.state.location.href).toBe("/library?sort=-doc_date"));
    fireEvent.click(
      within(screen.getByRole("columnheader", { name: /Ingested/ })).getByRole("button"),
    );
    await waitFor(() => expect(router.state.location.href).toBe("/library?sort=-ingested_at"));
    await waitFor(() => expect(listRequests(fetchMock).at(-1)?.get("sort")).toBe("-ingested_at"));
  });

  it("pages through the documents with X-Total-Count", async () => {
    const fetchMock = libraryApi({ documents: manyDocuments(30) });
    const { router } = await renderApp("/library");
    await table();

    expect(screen.getByText("1–25 of 30")).toBeTruthy();
    expect((screen.getByRole("button", { name: "Previous" }) as HTMLButtonElement).disabled).toBe(
      true,
    );
    fireEvent.click(screen.getByRole("button", { name: "Next" }));

    await waitFor(() => expect(router.state.location.href).toBe("/library?page=2"));
    expect(await screen.findByText("26–30 of 30")).toBeTruthy();
    expect(listRequests(fetchMock).at(-1)?.get("offset")).toBe("25");
    expect((screen.getByRole("button", { name: "Next" }) as HTMLButtonElement).disabled).toBe(true);
  });

  it("counts only the documents the user can see in the header", async () => {
    libraryApi({ documents: [makeDocument()], total: 3 });
    await renderApp("/library", { user: "hana" });

    expect(await screen.findByText("Documents you can see. 3 documents.")).toBeTruthy();
    expect(screen.queryByText(/hidden/i)).toBeNull();
    expect(screen.queryByText(/chunks in the active index/)).toBeNull();
  });

  it("adds the active index's chunk total for an admin, who sees every document", async () => {
    libraryApi({ documents: [makeDocument()], total: 3 });
    await renderApp("/library", { user: "admin" });

    expect(
      await screen.findByText("Documents you can see. 3 documents · 0 chunks in the active index."),
    ).toBeTruthy();
  });

  it("opens a document in the drawer, keeping the filters", async () => {
    libraryApi();
    const { router } = await renderApp("/library?collection=northwind");
    await table();

    fireEvent.click(screen.getByRole("link", { name: "Expense policy" }));
    await waitFor(() =>
      expect(router.state.location.href).toBe("/library/doc-1?collection=northwind"),
    );
  });
});

describe("library bulk selection", () => {
  const documents = [
    makeDocument({ doc_id: "own", title: "My notes", owner_id: "hana", access_groups: [] }),
    makeDocument({
      doc_id: "filips",
      title: "Budget",
      owner_id: "filip",
      access_groups: ["everyone"],
    }),
    makeDocument({ doc_id: "corpus", title: "Expense policy", owner_id: null }),
  ];

  it("says how many the user may delete, and whose the others are", async () => {
    libraryApi({ documents });
    await renderApp("/library", { user: "hana" });
    await table();

    fireEvent.click(screen.getByRole("checkbox", { name: "Select My notes" }));
    fireEvent.click(screen.getByRole("checkbox", { name: "Select Budget" }));
    const bar = await screen.findByRole("region", { name: "Selected documents" });
    await waitFor(() =>
      expect(
        within(bar).getByText("You can delete 1 of them; the other belongs to filip."),
      ).toBeTruthy(),
    );
    expect(within(bar).getByText("2 selected")).toBeTruthy();
    expect(within(bar).getByRole("button", { name: "Delete 1 document" })).toBeTruthy();

    fireEvent.click(screen.getByRole("checkbox", { name: "Select all on this page" }));
    expect(within(bar).getByText("3 selected")).toBeTruthy();
    expect(
      within(bar).getByText(
        "You can delete 1 of them; the others belong to filip or come from a corpus.",
      ),
    ).toBeTruthy();

    fireEvent.click(within(bar).getByRole("button", { name: "Clear" }));
    expect(screen.queryByRole("region", { name: "Selected documents" })).toBeNull();
  });

  it("offers no delete when none of the selection is the user's", async () => {
    libraryApi({ documents });
    await renderApp("/library", { user: "alice" });
    await table();

    fireEvent.click(screen.getByRole("checkbox", { name: "Select Expense policy" }));
    const bar = await screen.findByRole("region", { name: "Selected documents" });
    expect(within(bar).getByText("You can't delete it; it comes from a corpus.")).toBeTruthy();
    expect(within(bar).queryByRole("button", { name: /Delete/ })).toBeNull();
  });
});

describe("library job rows", () => {
  const jobs = [
    makeJob({ job_id: "run", filename: "onboarding-notes.md", status: "embedding", progress: 62 }),
    makeJob({ job_id: "fail", filename: "signed-contract-scan.pdf", status: "failed" }),
    makeJob({ job_id: "done", filename: "old.md", status: "indexed", doc_id: "doc-old" }),
  ];

  it("lists uploads in progress and failed above the documents", async () => {
    libraryApi({ jobs });
    await renderApp("/library");
    await table();

    expect(rowNames()).toEqual([
      "onboarding-notes.md",
      "signed-contract-scan.pdf",
      "Expense policy",
    ]);
    expect(screen.getByRole("link", { name: /Embedding 62%/ }).getAttribute("href")).toBe("/jobs");
    expect(screen.getByRole("link", { name: /Failed/ }).getAttribute("href")).toBe(
      "/jobs?status=failed&status=dead",
    );
    // A job row has nothing to select.
    expect(screen.queryByRole("checkbox", { name: /onboarding/ })).toBeNull();
  });

  it("follows the status filter", async () => {
    const fetchMock = libraryApi({ jobs });
    const { unmount } = await renderApp("/library?status=failed");
    await table();
    expect(rowNames()).toEqual(["signed-contract-scan.pdf"]);
    // Documents are all indexed: the table doesn't ask for them.
    expect(listRequests(fetchMock)).toEqual([]);
    unmount();

    await renderApp("/library?status=in_progress");
    await table();
    expect(rowNames()).toEqual(["onboarding-notes.md"]);
    unmount();
  });

  it("shows only documents for status indexed", async () => {
    libraryApi({ jobs });
    await renderApp("/library?status=indexed");
    await table();
    expect(rowNames()).toEqual(["Expense policy"]);
  });

  it("refetches the documents when a job it watched is indexed", async () => {
    let finished = false;
    const fetchMock = libraryApi({
      jobs: () => [
        finished
          ? makeJob({ job_id: "run", status: "indexed", progress: 100, doc_id: "doc-2" })
          : makeJob({ job_id: "run", filename: "notes.md", status: "embedding", progress: 40 }),
      ],
    });
    await renderApp("/library");
    await screen.findByText("Embedding 40%");
    const before = listRequests(fetchMock).length;

    finished = true;
    await waitFor(() => expect(screen.queryByText("Embedding 40%")).toBeNull(), { timeout: 4000 });
    await waitFor(() => expect(listRequests(fetchMock).length).toBeGreaterThan(before));
  });
});

describe("library states", () => {
  it("shows the empty library with an upload button", async () => {
    libraryApi({ documents: [] });
    await renderApp("/library");

    expect(await screen.findByRole("heading", { name: "No documents yet" })).toBeTruthy();
    expect(screen.queryByText("No documents match these filters.")).toBeNull();
  });

  it("says filters match nothing, and clears them", async () => {
    libraryApi({ documents: [] });
    const { router } = await renderApp("/library?collection=books");

    expect(await screen.findByText("No documents match these filters.")).toBeTruthy();
    expect(screen.queryByRole("heading", { name: "No documents yet" })).toBeNull();

    const clear = screen.getAllByRole("button", { name: "Clear filters" });
    fireEvent.click(clear[clear.length - 1]);
    await waitFor(() => expect(router.state.location.href).toBe("/library"));
  });

  it("shows a loading skeleton, then an error banner when the list fails", async () => {
    mockApi({
      "GET /api/documents": json({ detail: "The library is unavailable." }, { status: 500 }),
      "GET /api/library/facets": FACETS,
      "GET /api/jobs": [],
    });
    await renderApp("/library");

    expect(await screen.findByRole("alert")).toBeTruthy();
    expect(screen.getByText(/The library is unavailable/)).toBeTruthy();
    expect(screen.queryByRole("table")).toBeNull();
  });
});
