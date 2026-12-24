import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import type { UserMemory } from "@/api/types";
import { json, mockApi, requestsTo } from "@/test/api";
import { renderApp } from "@/test/renderApp";

const MEMORY: UserMemory = {
  id: 3,
  content: "Prefers answers that name the policy date.",
  source: "conversation:c-1",
  conversation_title: "Hotel limits",
  created_at: "2026-03-02T09:30:00Z",
};

async function askToDelete() {
  fireEvent.click(await screen.findByRole("button", { name: `Delete memory: ${MEMORY.content}` }));
  return screen.findByRole("alertdialog", { name: "Delete this memory?" });
}

describe("settings: memories", () => {
  it("lists where each came from, and deletes one once confirmed", async () => {
    let memories = [MEMORY];
    const fetchMock = mockApi({
      "GET /api/memories": () => memories,
      "DELETE /api/memories/3": () => {
        memories = [];
        return new Response(null, { status: 204 });
      },
    });
    await renderApp("/settings");
    expect(await screen.findByText(/from “Hotel limits” · Mar 2/)).toBeTruthy();

    const dialog = await askToDelete();
    expect(requestsTo(fetchMock, "/api/memories/3")).toHaveLength(0);
    fireEvent.click(within(dialog).getByRole("button", { name: "Delete memory" }));

    expect(await screen.findByText("Nothing is remembered.")).toBeTruthy();
  });

  it("keeps the dialog open when deleting fails", async () => {
    mockApi({
      "GET /api/memories": [MEMORY],
      "DELETE /api/memories/3": () => json({ detail: "Something went wrong." }, { status: 500 }),
    });
    await renderApp("/settings");

    const dialog = await askToDelete();
    fireEvent.click(within(dialog).getByRole("button", { name: "Delete memory" }));

    await waitFor(() => expect(within(dialog).getByRole("alert")).toBeTruthy());
  });
});
