import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { useState } from "react";
import { describe, expect, it, vi } from "vitest";

import type { LibraryDocument } from "@/api/types";
import { AppProviders } from "@/app/AppProviders";
import { setCurrentUser } from "@/lib/currentUser";
import { mockApi, type FakeRequest } from "@/test/api";
import { makeDocument, USERS } from "@/test/fixtures";
import { testQueryClient } from "@/test/renderApp";

import { DeleteDocumentsDialog } from "./DeleteDocumentsDialog";
import { canDelete } from "./permissions";

const upload = (id: number, owner = "hana"): LibraryDocument =>
  makeDocument({
    doc_id: `up-${id}`,
    title: `Notes ${id}`,
    collection_id: "uploads",
    owner_id: owner,
    access_groups: [`private:${owner}`],
    chunks: 2,
  });

function Harness({
  documents,
  onDeleted,
}: {
  documents: LibraryDocument[];
  onDeleted?: (ids: string[]) => void;
}) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <button type="button" onClick={() => setOpen(true)}>
        Delete selected
      </button>
      <DeleteDocumentsDialog
        documents={documents}
        open={open}
        onOpenChange={setOpen}
        onDeleted={onDeleted}
      />
    </>
  );
}

async function openDialog(
  documents: LibraryDocument[],
  { user = "hana", handlers = {}, onDeleted = vi.fn() } = {},
) {
  setCurrentUser(user);
  const fetchMock = mockApi(handlers);
  const queryClient = testQueryClient();
  render(
    <AppProviders queryClient={queryClient}>
      <Harness documents={documents} onDeleted={onDeleted} />
    </AppProviders>,
  );
  const opener = screen.getByRole("button", { name: "Delete selected" });
  opener.focus();
  fireEvent.click(opener);
  const dialog = await screen.findByRole("alertdialog");
  // Wait for /api/me: until then nothing is deletable.
  await waitFor(() => expect(dialog.textContent).not.toContain("Checking what you can delete"));
  return { dialog, fetchMock, opener, onDeleted };
}

function bodiesOf(fetchMock: ReturnType<typeof mockApi>, path: string): unknown[] {
  return fetchMock.mock.calls
    .filter(([input]) => new URL(String(input), "http://localhost").pathname === path)
    .map(([, init]) => JSON.parse(String(init?.body)) as unknown);
}

describe("canDelete", () => {
  const [alice, hana, , admin] = USERS;
  it("lets owners and admins delete uploads, and nobody delete a corpus document", () => {
    expect(canDelete(upload(1), hana)).toBe(true);
    expect(canDelete(upload(1), alice)).toBe(false);
    expect(canDelete(upload(1), admin)).toBe(true);
    expect(canDelete(makeDocument({ owner_id: null }), admin)).toBe(false);
    expect(canDelete(upload(1), undefined)).toBe(false);
  });
});

describe("DeleteDocumentsDialog", () => {
  it("starts on Cancel, names what is removed, and Escape cancels", async () => {
    const { dialog, fetchMock, opener } = await openDialog([upload(1)]);

    expect(within(dialog).getByRole("heading").textContent).toBe("Delete “Notes 1”?");
    expect(dialog.textContent).toContain(
      "This removes the file and its 2 chunks from every index. It can't be undone.",
    );
    await waitFor(() =>
      expect(document.activeElement).toBe(within(dialog).getByRole("button", { name: "Cancel" })),
    );

    fireEvent.keyDown(dialog, { key: "Escape" });
    await waitFor(() => expect(screen.queryByRole("alertdialog")).toBeNull());
    expect(document.activeElement).toBe(opener);
    expect(fetchMock.mock.calls.some(([, init]) => init?.method === "DELETE")).toBe(false);
  });

  it("with mixed ownership names what the user can't delete and deletes only the rest", async () => {
    const theirs = upload(3, "filip");
    const corpus = makeDocument({ doc_id: "nw-1", title: "Expense policy (2024)", chunks: 11 });
    const { dialog, fetchMock, onDeleted } = await openDialog(
      [upload(1), theirs, upload(2), corpus],
      {
        handlers: {
          "POST /api/documents/delete": ({ init }: FakeRequest) => {
            const { doc_ids } = JSON.parse(String(init.body)) as { doc_ids: string[] };
            // One of them went away meanwhile: the API says "not found", never why.
            return { deleted: doc_ids.slice(0, 1), not_found: doc_ids.slice(1) };
          },
        },
      },
    );

    expect(within(dialog).getByRole("heading").textContent).toBe("Delete 2 documents?");
    expect(dialog.textContent).toContain("their 4 chunks from every index");
    const kept = within(dialog).getByRole("list", { name: "Documents you can't delete" });
    expect(kept.textContent).toContain("“Notes 3” belongs to filip");
    expect(kept.textContent).toContain("“Expense policy (2024)” comes from a corpus");
    expect(dialog.textContent).toContain("2 other selected documents are left unchanged");

    fireEvent.click(within(dialog).getByRole("button", { name: "Delete 2 documents" }));

    expect(await screen.findByText("Deleted Notes 1")).toBeTruthy();
    expect(screen.getByText("1 other document could not be deleted.")).toBeTruthy();
    expect(bodiesOf(fetchMock, "/api/documents/delete")).toEqual([{ doc_ids: ["up-1", "up-2"] }]);
    expect(onDeleted).toHaveBeenCalledWith(["up-1"]);
    await waitFor(() => expect(screen.queryByRole("alertdialog")).toBeNull());
  });

  it("can't delete anything when none is the user's", async () => {
    const { dialog } = await openDialog([upload(1, "filip")], { user: "alice" });
    expect(within(dialog).getByRole("heading").textContent).toBe("You can't delete these documents");
    expect(
      within(dialog).getByRole<HTMLButtonElement>("button", { name: "Delete document" }).disabled,
    ).toBe(true);
  });

  it("asks to type the number before deleting more than ten", async () => {
    const many = Array.from({ length: 12 }, (_, index) => upload(index + 1));
    const { dialog, fetchMock } = await openDialog(many, {
      handlers: {
        "POST /api/documents/delete": ({ init }: FakeRequest) => ({
          deleted: (JSON.parse(String(init.body)) as { doc_ids: string[] }).doc_ids,
          not_found: [],
        }),
      },
    });
    const confirm = within(dialog).getByRole<HTMLButtonElement>("button", {
      name: "Delete 12 documents",
    });
    const typed = within(dialog).getByRole("textbox", { name: "Type 12 to confirm" });
    expect(confirm.disabled).toBe(true);

    fireEvent.change(typed, { target: { value: "11" } });
    expect(confirm.disabled).toBe(true);
    fireEvent.change(typed, { target: { value: "12" } });
    expect(confirm.disabled).toBe(false);

    fireEvent.click(confirm);
    expect(await screen.findByText("12 documents deleted")).toBeTruthy();
    expect(bodiesOf(fetchMock, "/api/documents/delete")).toHaveLength(1);
  });

  it("keeps the dialog open with the reason when the delete fails", async () => {
    const { dialog } = await openDialog([upload(1)], {
      handlers: {
        "DELETE /api/documents/up-1": () =>
          new Response(JSON.stringify({ detail: "No such document." }), { status: 404 }),
      },
    });
    fireEvent.click(within(dialog).getByRole("button", { name: "Delete document" }));
    expect((await within(dialog).findByRole("alert")).textContent).toBe(
      "It could not be deleted: it may already be gone.",
    );
  });
});
