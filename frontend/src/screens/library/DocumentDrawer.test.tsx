import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import type { DocumentDetail } from "@/api/types";
import { json, mockApi, type FakeHandler, type FakeRequest } from "@/test/api";
import { makeDocumentDetail, makeJob } from "@/test/fixtures";
import { renderApp } from "@/test/renderApp";

// hana is in everyone and hr; this upload of hers is also shared with finance, which she isn't in.
function hanasUpload(overrides: Partial<DocumentDetail> = {}): DocumentDetail {
  return makeDocumentDetail({
    doc_id: "doc-7",
    title: "Onboarding notes",
    collection_id: "uploads",
    doc_type: "notes",
    doc_date: "2026-11-12",
    filename: "onboarding-notes.md",
    owner_id: "hana",
    access_groups: ["finance", "hr"],
    chunks: 9,
    can_edit: true,
    can_delete: true,
    jobs: [makeJob({ owner_id: "hana", status: "failed", error: "The file has no text." })],
    ...overrides,
  });
}

/** Saves echo the patch onto the document, as the API does. */
function saveHandler(base: DocumentDetail) {
  return ({ init }: FakeRequest) => ({ ...base, ...(JSON.parse(String(init.body)) as object) });
}

async function openDrawer(
  detail: FakeHandler,
  { user = "hana", path = "/library/doc-7", handlers = {} as Record<string, FakeHandler> } = {},
) {
  const fetchMock = mockApi({
    "GET /api/documents": () => json([], { headers: { "X-Total-Count": "0" } }),
    "GET /api/library/facets": {
      collections: [],
      doc_types: [],
      formats: [],
      access_groups: [],
      owners: [],
    },
    "GET /api/collections": [],
    "GET /api/documents/doc-7": detail,
    ...handlers,
  });
  const view = await renderApp(path, { user });
  const drawer = await screen.findByRole("dialog");
  return { ...view, fetchMock, drawer };
}

function patchBodies(fetchMock: ReturnType<typeof mockApi>): unknown[] {
  return fetchMock.mock.calls
    .filter(([, init]) => init?.method === "PATCH")
    .map(([, init]) => JSON.parse(String(init?.body)) as unknown);
}

const titleField = (drawer: HTMLElement) => within(drawer).findByRole("textbox", { name: "Title" });

describe("DocumentDrawer", () => {
  it("offers only the editor's own groups and keeps the others on save", async () => {
    const { drawer, fetchMock } = await openDrawer(hanasUpload(), {
      handlers: { "PATCH /api/documents/doc-7": saveHandler(hanasUpload()) },
    });

    const groups = await within(drawer).findByRole("group", { name: "Who can see it" });
    const boxes = within(groups).getAllByRole("checkbox");
    expect(boxes.map((box) => box.closest("label")?.textContent)).toEqual(["everyone", "hr"]);
    expect((within(groups).getByRole("checkbox", { name: "hr" }) as HTMLInputElement).checked).toBe(true);
    expect(within(groups).queryByRole("checkbox", { name: "finance" })).toBeNull();
    expect(within(groups).getByText("finance")).toBeTruthy();

    fireEvent.click(within(groups).getByRole("checkbox", { name: "everyone" }));
    fireEvent.click(within(drawer).getByRole("button", { name: "Save changes" }));

    expect(await screen.findByText("Saved Onboarding notes")).toBeTruthy();
    expect(patchBodies(fetchMock)).toEqual([{ access_groups: ["everyone", "finance", "hr"] }]);
  });

  it("warns when the editor removes their last group", async () => {
    const { drawer } = await openDrawer(hanasUpload());
    fireEvent.click(await within(drawer).findByRole("checkbox", { name: "hr" }));
    expect(within(drawer).getByRole("alert").textContent).toContain(
      "you will no longer see this document",
    );
  });

  it("keeps Save disabled until something changes, then sends only what changed", async () => {
    const { drawer, fetchMock } = await openDrawer(hanasUpload(), {
      handlers: { "PATCH /api/documents/doc-7": saveHandler(hanasUpload()) },
    });
    const title = await titleField(drawer);
    const save = within(drawer).getByRole<HTMLButtonElement>("button", { name: "Save changes" });
    expect(save.disabled).toBe(true);

    fireEvent.change(title, { target: { value: "Onboarding notes 2026 " } });
    expect(save.disabled).toBe(false);
    fireEvent.change(title, { target: { value: "Onboarding notes" } });
    expect(save.disabled).toBe(true);

    fireEvent.change(title, { target: { value: "" } });
    expect(save.disabled).toBe(true);
    expect(within(drawer).getByText("Enter a title.")).toBeTruthy();

    fireEvent.change(title, { target: { value: "Onboarding notes 2026 " } });
    fireEvent.click(save);
    await screen.findByText("Saved Onboarding notes 2026");
    expect(patchBodies(fetchMock)).toEqual([{ title: "Onboarding notes 2026" }]);
    await waitFor(() => expect(save.disabled).toBe(true));
  });

  it("shows the server's reason when a save fails", async () => {
    const { drawer } = await openDrawer(hanasUpload(), {
      handlers: {
        "PATCH /api/documents/doc-7": () =>
          json(
            { detail: "You can share only with your own groups, not finance." },
            { status: 403 },
          ),
      },
    });
    fireEvent.change(await titleField(drawer), { target: { value: "New title" } });
    fireEvent.click(within(drawer).getByRole("button", { name: "Save changes" }));
    expect((await within(drawer).findByRole("alert")).textContent).toContain(
      "Not saved. You can share only with your own groups, not finance.",
    );
  });

  it("is read-only for someone who can't edit it", async () => {
    const corpus = makeDocumentDetail({ doc_id: "doc-7", access_groups: ["everyone"] });
    const { drawer } = await openDrawer(corpus, { user: "alice" });

    expect(await within(drawer).findByText(/nobody edits them here/)).toBeTruthy();
    expect(within(drawer).queryByRole("textbox")).toBeNull();
    expect(within(drawer).queryByRole("checkbox")).toBeNull();
    expect(within(drawer).queryByRole("button", { name: "Save changes" })).toBeNull();
    expect(within(drawer).queryByRole("button", { name: "Delete" })).toBeNull();
    expect(within(drawer).getByRole("button", { name: "Download" })).toBeTruthy();
  });

  it("shows the indexes and the last job with its reason", async () => {
    const { drawer } = await openDrawer(hanasUpload());
    expect(await within(drawer).findByText("window-400-header")).toBeTruthy();
    expect(within(drawer).getByText("Failed")).toBeTruthy();
    expect(within(drawer).getByText("The file has no text.")).toBeTruthy();
    expect(within(drawer).getByRole("link", { name: "Open Jobs" }).getAttribute("href")).toBe("/jobs");
  });

  it("says not found for a document the user can't see, as for a missing one", async () => {
    const { drawer } = await openDrawer(() => json({ detail: "No such document." }, { status: 404 }), {
      user: "alice",
    });
    expect(await within(drawer).findByText("Document not found")).toBeTruthy();
    expect(within(drawer).queryByText("No such document.")).toBeNull();
  });

  it("asks before discarding unsaved changes, and closes back to the same search", async () => {
    const { drawer, router } = await openDrawer(hanasUpload(), {
      path: "/library/doc-7?q=notes",
    });
    fireEvent.change(await titleField(drawer), { target: { value: "Changed" } });

    fireEvent.click(within(drawer).getByRole("button", { name: "Close" }));
    const confirm = await screen.findByRole("alertdialog", { name: "Discard your changes?" });
    fireEvent.click(within(confirm).getByRole("button", { name: "Keep editing" }));
    await waitFor(() => expect(screen.queryByRole("alertdialog")).toBeNull());
    expect(router.state.location.pathname).toBe("/library/doc-7");
    expect(((await titleField(drawer)) as HTMLInputElement).value).toBe("Changed");

    fireEvent.keyDown(drawer, { key: "Escape" });
    const again = await screen.findByRole("alertdialog", { name: "Discard your changes?" });
    fireEvent.click(within(again).getByRole("button", { name: "Discard changes" }));
    await waitFor(() => expect(router.state.location.pathname).toBe("/library"));
    expect(router.state.location.search).toEqual({ q: "notes" });
  });

  it("closes without asking when nothing changed", async () => {
    const { drawer, router } = await openDrawer(hanasUpload());
    await titleField(drawer);
    fireEvent.click(within(drawer).getByRole("button", { name: "Close" }));
    await waitFor(() => expect(router.state.location.pathname).toBe("/library"));
    expect(screen.queryByRole("alertdialog")).toBeNull();
  });

  it("deletes the document and closes back to the library", async () => {
    const { drawer, router, fetchMock } = await openDrawer(hanasUpload(), {
      path: "/library/doc-7?q=notes",
      handlers: { "DELETE /api/documents/doc-7": () => new Response(null, { status: 204 }) },
    });
    fireEvent.click(await within(drawer).findByRole("button", { name: "Delete" }));

    const confirm = await screen.findByRole("alertdialog", { name: "Delete “Onboarding notes”?" });
    expect(confirm.textContent).toContain("removes the file and its 9 chunks from every index");
    await waitFor(() =>
      expect(document.activeElement).toBe(within(confirm).getByRole("button", { name: "Cancel" })),
    );
    fireEvent.click(within(confirm).getByRole("button", { name: "Delete document" }));

    await waitFor(() => expect(router.state.location.pathname).toBe("/library"));
    expect(router.state.location.search).toEqual({ q: "notes" });
    expect(fetchMock.mock.calls.filter(([, init]) => init?.method === "DELETE")).toHaveLength(1);
    expect(await screen.findByText("Deleted Onboarding notes")).toBeTruthy();
  });
});
