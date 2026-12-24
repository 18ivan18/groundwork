import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import type { Approval } from "@/api/types";
import { liveStream, mockApi, requestsTo } from "@/test/api";
import { makeApproval } from "@/test/fixtures";
import { renderApp } from "@/test/renderApp";

const TICKET = {
  title: "Update hotel limits in the expense tool",
  body: "Raise the nightly limit from 120 to 150 EUR.",
  priority: "normal" as const,
};
const WAITING = makeApproval();
const CREATED = makeApproval({
  id: 12,
  thread_id: "t-2",
  status: "approved",
  ticket_id: 42,
  ticket: { ...TICKET, title: "Probe <b>timeouts</b>", priority: "high" },
  decided_by: "hana",
  decided_at: "2026-03-03T10:00:00Z",
});
const REJECTED = makeApproval({
  id: 13,
  thread_id: "t-3",
  status: "rejected",
  ticket: { ...TICKET, title: "Share the leave policy" },
  decided_by: "hana",
  decided_at: "2026-03-01T10:00:00Z",
  reason: "Not my call",
});

function row(title: string) {
  return screen.getByRole("row", { name: (name) => name.includes(title) });
}

describe("tickets", () => {
  it("lists every draft and gives a number only to a created ticket", async () => {
    mockApi({ "GET /api/tickets": [WAITING, CREATED, REJECTED] });
    await renderApp("/tickets");

    // The model's text is shown as text.
    await screen.findByRole("cell", { name: "Probe <b>timeouts</b>" });
    expect(within(row("Probe <b>timeouts</b>")).getByText("42")).toBeTruthy();
    expect(within(row(TICKET.title)).getByText("Awaiting approval")).toBeTruthy();
    expect(within(row(TICKET.title)).getAllByText("—")).toHaveLength(2);
    expect(within(row("Share the leave policy")).getByText(/hana · “Not my call”/)).toBeTruthy();
    const link = screen.getByRole("link", { name: "Open conversation" });
    expect(link.getAttribute("href")).toBe("/chat?conversation=c-1");
  });

  it("filters by status and priority", async () => {
    mockApi({ "GET /api/tickets": [CREATED, REJECTED] });
    await renderApp("/tickets");
    await screen.findByRole("cell", { name: "Share the leave policy" });

    fireEvent.change(screen.getByRole("combobox", { name: "Status" }), {
      target: { value: "approved" },
    });
    expect(screen.queryByRole("cell", { name: "Share the leave policy" })).toBeNull();
    expect(screen.getByRole("cell", { name: "Probe <b>timeouts</b>" })).toBeTruthy();

    fireEvent.change(screen.getByRole("combobox", { name: "Priority" }), {
      target: { value: "low" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Clear filters" }));
    expect(screen.getAllByRole("row")).toHaveLength(3);
  });

  it("creates the ticket on approval, without waiting for the run to end", async () => {
    let list: Approval[] = [WAITING];
    const stream = liveStream();
    const decided = { ...WAITING, status: "approved" as const, ticket_id: 7, decided_by: "hana" };
    const fetchMock = mockApi({
      "GET /api/tickets": () => list,
      "POST /api/agent/t-1/approve": () => {
        list = [decided];
        stream.send("approved", decided);
        return stream.response;
      },
    });
    await renderApp("/tickets");

    fireEvent.click(await screen.findByRole("button", { name: "Approve and create" }));

    expect(await screen.findByText("7")).toBeTruthy();
    expect(screen.queryByRole("region", { name: "Ticket for approval" })).toBeNull();
    expect(requestsTo(fetchMock, "/api/agent/t-1/approve")).toHaveLength(1);
  });

  it("shows the next draft of the same run, not the one before it", async () => {
    let list: Approval[] = [WAITING];
    const stream = liveStream();
    mockApi({
      "GET /api/tickets": () => list,
      "POST /api/agent/t-1/approve": () => {
        const next = makeApproval({ id: 14, ticket: { ...TICKET, title: "Tell finance" } });
        const decided = { ...WAITING, status: "approved" as const, ticket_id: 7, decided_by: "hana" };
        list = [next, decided];
        stream.send("approved", decided);
        return stream.response;
      },
    });
    await renderApp("/tickets");

    fireEvent.click(await screen.findByRole("button", { name: "Approve and create" }));

    await screen.findByRole("cell", { name: "Tell finance" });
    const card = screen.getByRole("region", { name: "Ticket for approval" });
    expect(within(card).getByText("Tell finance")).toBeTruthy();
  });

  it("explains itself when there are none", async () => {
    mockApi({ "GET /api/tickets": [] });
    await renderApp("/tickets");

    await waitFor(() => expect(screen.getByText("No tickets yet")).toBeTruthy());
    expect(screen.queryByRole("table")).toBeNull();
  });
});
