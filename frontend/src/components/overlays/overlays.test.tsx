import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { useState } from "react";
import { describe, expect, it, vi } from "vitest";

import { ToastProvider, useToast } from "@/components/toast/ToastProvider";

import { ConfirmDialog } from "./ConfirmDialog";
import { Drawer } from "./Drawer";

function DrawerHarness() {
  const [open, setOpen] = useState(false);
  return (
    <>
      {/* A plain button, not a Radix Trigger, as a table row would be. */}
      <button type="button" onClick={() => setOpen(true)}>
        Open row
      </button>
      <Drawer open={open} onOpenChange={setOpen} title="Expense policy">
        <input aria-label="Title" />
      </Drawer>
    </>
  );
}

function ConfirmHarness({ onConfirm }: { onConfirm: () => unknown }) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <button type="button" onClick={() => setOpen(true)}>
        Delete
      </button>
      <ConfirmDialog
        open={open}
        onOpenChange={setOpen}
        title="Delete 1 document?"
        description="It is removed from every index."
        confirmLabel="Delete document"
        onConfirm={onConfirm}
      />
    </>
  );
}

describe("Drawer", () => {
  it("focuses Close, closes on Escape and returns focus to what opened it", async () => {
    render(<DrawerHarness />);
    const opener = screen.getByRole("button", { name: "Open row" });
    opener.focus();
    fireEvent.click(opener);

    const dialog = await screen.findByRole("dialog", { name: "Expense policy" });
    await waitFor(() =>
      expect(document.activeElement).toBe(screen.getByRole("button", { name: "Close" })),
    );

    fireEvent.keyDown(dialog, { key: "Escape" });

    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(document.activeElement).toBe(opener);
  });
});

describe("ConfirmDialog", () => {
  it("starts on Cancel and returns focus on cancel", async () => {
    render(<ConfirmHarness onConfirm={vi.fn()} />);
    const opener = screen.getByRole("button", { name: "Delete" });
    opener.focus();
    fireEvent.click(opener);

    await screen.findByRole("alertdialog", { name: "Delete 1 document?" });
    await waitFor(() =>
      expect(document.activeElement).toBe(screen.getByRole("button", { name: "Cancel" })),
    );

    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    await waitFor(() => expect(screen.queryByRole("alertdialog")).toBeNull());
    expect(document.activeElement).toBe(opener);
  });

  it("stays open when the confirmed action fails, and closes when it succeeds", async () => {
    const onConfirm = vi
      .fn()
      .mockRejectedValueOnce(new Error("Server down"))
      .mockResolvedValueOnce(undefined);
    render(<ConfirmHarness onConfirm={onConfirm} />);
    fireEvent.click(screen.getByRole("button", { name: "Delete" }));
    const confirm = await screen.findByRole("button", { name: "Delete document" });

    await act(async () => fireEvent.click(confirm));
    expect(screen.getByRole("alertdialog")).toBeTruthy();

    await act(async () => fireEvent.click(confirm));
    await waitFor(() => expect(screen.queryByRole("alertdialog")).toBeNull());
    expect(onConfirm).toHaveBeenCalledTimes(2);
  });
});

describe("toast", () => {
  it("shows a message with its action", async () => {
    const onClick = vi.fn();
    function Uploader() {
      const { toast } = useToast();
      return (
        <button
          type="button"
          onClick={() =>
            toast({
              title: "2 files uploading",
              action: { label: "Open Jobs", onClick },
            })
          }
        >
          Upload
        </button>
      );
    }
    render(
      <ToastProvider>
        <Uploader />
      </ToastProvider>,
    );

    fireEvent.click(screen.getByRole("button", { name: "Upload" }));
    const action = await screen.findByRole("button", { name: "Open Jobs" });
    expect(screen.getAllByText("2 files uploading").length).toBeGreaterThan(0);

    fireEvent.click(action);
    expect(onClick).toHaveBeenCalledOnce();
  });
});
