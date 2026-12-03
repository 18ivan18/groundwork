import {
  createMemoryHistory,
  createRootRoute,
  createRoute,
  createRouter,
  Outlet,
  RouterProvider,
} from "@tanstack/react-router";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { AppProviders } from "@/app/AppProviders";
import { setCurrentUser } from "@/lib/currentUser";
import { json, mockApi, type FakeHandler, type FakeRequest } from "@/test/api";
import { testQueryClient } from "@/test/renderApp";

import { UploadButton } from "./UploadButton";

const CONFIG = { upload_types: [".html", ".md", ".pdf", ".txt"], max_upload_mb: 1 };
const COLLECTIONS = [
  { id: "northwind", name: "northwind", description: null, protected: true },
  { id: "team-notes", name: "team-notes", description: null, protected: false },
];

function file(name: string, size = 10): File {
  return new File([new Uint8Array(size)], name, { lastModified: 1 });
}

/** UploadButton on a page, with /jobs and the document drawer route to land on. */
async function renderUpload(handlers: Record<string, FakeHandler> = {}, user = "hana") {
  setCurrentUser(user);
  const fetchMock = mockApi({
    // As the API answers: every user is also in `everyone` and their own private group.
    "GET /api/me": ({ user: who }: FakeRequest) => ({
      user_id: who,
      display_name: who,
      groups: who === "hana" ? ["everyone", "hr", "private:hana"] : ["everyone", `private:${who}`],
    }),
    "GET /api/config": CONFIG,
    "GET /api/collections": COLLECTIONS,
    ...handlers,
  });
  const rootRoute = createRootRoute({
    component: () => (
      <>
        <UploadButton />
        <Outlet />
      </>
    ),
  });
  const routeTree = rootRoute.addChildren([
    createRoute({ getParentRoute: () => rootRoute, path: "/", component: () => <p>Library</p> }),
    createRoute({ getParentRoute: () => rootRoute, path: "/jobs", component: () => <p>Jobs page</p> }),
    createRoute({
      getParentRoute: () => rootRoute,
      path: "/library/$documentId",
      component: () => <p>Document page</p>,
    }),
  ]);
  const router = createRouter({
    routeTree,
    history: createMemoryHistory({ initialEntries: ["/"] }),
  });
  const queryClient = testQueryClient();
  render(
    <AppProviders queryClient={queryClient}>
      <RouterProvider router={router} />
    </AppProviders>,
  );
  await router.load();
  return { fetchMock, router, queryClient };
}

async function openDialog() {
  const opener = await screen.findByRole("button", { name: "Upload documents" });
  opener.focus();
  fireEvent.click(opener);
  const dialog = await screen.findByRole("dialog", { name: "Upload documents" });
  // The limits line shows once GET /api/config has answered.
  await within(dialog).findByText(/up to 1 MB each/);
  return { opener, dialog };
}

function pick(dialog: HTMLElement, files: File[]) {
  fireEvent.change(within(dialog).getByLabelText("Choose files"), { target: { files } });
}

function uploadsSent(fetchMock: ReturnType<typeof mockApi>): FormData[] {
  return fetchMock.mock.calls.flatMap(([input, init]) =>
    String(input).endsWith("/api/documents") && init?.method === "POST" ? [init.body as FormData] : [],
  );
}

describe("UploadDialog", () => {
  it("rejects unsupported, empty and oversized files in the browser, with reasons", async () => {
    await renderUpload();
    const { dialog } = await openDialog();

    pick(dialog, [file("notes.md"), file("diagram.png"), file("empty.txt", 0), file("big.pdf", 2 * 1024 * 1024)]);

    const row = (name: string) => within(dialog).getByText(name).closest("tr") as HTMLElement;
    expect(within(row("notes.md")).getByText("Ready")).toBeTruthy();
    expect(within(row("diagram.png")).getByText("Unsupported type")).toBeTruthy();
    expect(within(row("empty.txt")).getByText("Empty file")).toBeTruthy();
    expect(within(row("big.pdf")).getByText("Larger than 1 MB")).toBeTruthy();
    // Only the valid file counts, and nothing can be sent until a type is given.
    const upload = within(dialog).getByRole("button", { name: "Upload 1 file" });
    expect((upload as HTMLButtonElement).disabled).toBe(true);
    expect(within(dialog).getByText("Enter a type to upload.")).toBeTruthy();

    fireEvent.click(within(dialog).getByRole("button", { name: "Remove diagram.png" }));
    expect(within(dialog).queryByText("diagram.png")).toBeNull();
  });

  it("offers only the uploader's own groups, with Only me ticked by default", async () => {
    await renderUpload();
    const { dialog } = await openDialog();
    const group = within(dialog).getByRole("group", { name: "Who can see them" });

    await within(group).findByRole("checkbox", { name: "hr" });
    const boxes = within(group).getAllByRole("checkbox") as HTMLInputElement[];
    expect(boxes.map((box) => [box.labels?.[0]?.textContent, box.checked])).toEqual([
      ["Only me private:hana", true],
      ["everyone", false],
      ["hr", false],
    ]);
    expect(within(group).queryByText("finance")).toBeNull();
  });

  it("does not offer the protected corpus collections", async () => {
    await renderUpload();
    const { dialog } = await openDialog();
    const select = within(dialog).getByLabelText("Collection") as HTMLSelectElement;
    await within(select).findByRole("option", { name: "team-notes" });
    expect(select.value).toBe("uploads");
    expect(Array.from(select.options).map((option) => option.value)).toEqual(["uploads", "team-notes"]);
  });

  it("sends each valid file with the batch's fields, then closes and points to Jobs", async () => {
    let next = 0;
    const { fetchMock, router, queryClient } = await renderUpload({
      "POST /api/documents": () => json({ job_id: `job-${++next}`, doc_id: null }, { status: 202 }),
    });
    const invalidate = vi.spyOn(queryClient, "invalidateQueries");
    const { opener, dialog } = await openDialog();

    pick(dialog, [file("a.md"), file("b.txt"), file("c.png")]);
    fireEvent.change(within(dialog).getByLabelText("Collection"), { target: { value: "team-notes" } });
    fireEvent.change(within(dialog).getByLabelText("Type"), { target: { value: " notes " } });
    fireEvent.change(within(dialog).getByLabelText("Date"), { target: { value: "2026-11-12" } });
    fireEvent.click(await within(dialog).findByRole("checkbox", { name: "hr" }));
    fireEvent.click(within(dialog).getByRole("button", { name: "Upload 2 files" }));

    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    const sent = uploadsSent(fetchMock);
    expect(sent.map((form) => (form.get("file") as File).name)).toEqual(["a.md", "b.txt"]);
    for (const form of sent) {
      expect(form.get("collection")).toBe("team-notes");
      expect(form.get("doc_type")).toBe("notes");
      expect(form.get("doc_date")).toBe("2026-11-12");
      expect(form.getAll("access_groups")).toEqual(["hr", "private:hana"]);
    }
    expect(document.activeElement).toBe(opener);
    expect(invalidate).toHaveBeenCalledWith({ queryKey: ["jobs"] });
    expect(invalidate).toHaveBeenCalledWith({ queryKey: ["documents"] });

    expect(await screen.findByText("Uploading 2 files")).toBeTruthy();
    expect(screen.getByText("Progress continues in Jobs.")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Open Jobs" }));
    await waitFor(() => expect(router.state.location.pathname).toBe("/jobs"));
  });

  it("sends only the private group by default and no date when none is given", async () => {
    const { fetchMock } = await renderUpload({
      "POST /api/documents": json({ job_id: "job-1", doc_id: null }, { status: 202 }),
    });
    const { dialog } = await openDialog();
    pick(dialog, [file("a.md")]);
    fireEvent.change(within(dialog).getByLabelText("Type"), { target: { value: "notes" } });
    fireEvent.click(within(dialog).getByRole("button", { name: "Upload 1 file" }));

    await waitFor(() => expect(uploadsSent(fetchMock)).toHaveLength(1));
    const [form] = uploadsSent(fetchMock);
    expect(form.get("collection")).toBe("uploads");
    expect(form.has("doc_date")).toBe(false);
    expect(form.getAll("access_groups")).toEqual(["private:hana"]);
  });

  it("says a file is already in the library and links to that document", async () => {
    const { router } = await renderUpload({
      "POST /api/documents": json({ job_id: "job-9", doc_id: "doc-7" }, { status: 202 }),
    });
    const { dialog } = await openDialog();
    pick(dialog, [file("a.md")]);
    fireEvent.change(within(dialog).getByLabelText("Type"), { target: { value: "notes" } });
    fireEvent.click(within(dialog).getByRole("button", { name: "Upload 1 file" }));

    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(await screen.findByText("Already in your library")).toBeTruthy();
    // Nothing new was queued, so there is no "uploading" toast.
    expect(screen.queryByText(/^Uploading/)).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Open document" }));
    await waitFor(() => expect(router.state.location.pathname).toBe("/library/doc-7"));
  });

  it("keeps a file the server refused in the dialog, with the server's reason", async () => {
    const { fetchMock } = await renderUpload({
      "POST /api/documents": ({ init }: FakeRequest) => {
        const name = ((init.body as FormData).get("file") as File).name;
        return name === "scan.pdf"
          ? json({ detail: "No text was found in this file." }, { status: 422 })
          : json({ job_id: "job-1", doc_id: null }, { status: 202 });
      },
    });
    const { dialog } = await openDialog();
    pick(dialog, [file("a.md"), file("scan.pdf")]);
    fireEvent.change(within(dialog).getByLabelText("Type"), { target: { value: "notes" } });
    fireEvent.click(within(dialog).getByRole("button", { name: "Upload 2 files" }));

    expect(await within(dialog).findByText("No text was found in this file.")).toBeTruthy();
    expect(within(dialog).queryByText("a.md")).toBeNull();
    expect(within(dialog).getByText("1 file could not be uploaded.")).toBeTruthy();
    expect(screen.getByText("Uploading 1 file")).toBeTruthy();
    expect(uploadsSent(fetchMock)).toHaveLength(2);
  });
});
