import { useQuery } from "@tanstack/react-query";
import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { listDocuments } from "@/api/client";
import { queryKeys } from "@/api/queryKeys";
import { AppProviders } from "@/app/AppProviders";
import { UserBoundary } from "@/app/user";
import { UserSwitcher } from "@/components/shell/UserSwitcher";
import { setCurrentUser } from "@/lib/currentUser";
import { mockApi, requestsTo, type FakeRequest } from "@/test/api";
import { makeDocument } from "@/test/fixtures";
import { testQueryClient } from "@/test/renderApp";

const LIBRARIES: Record<string, string[]> = {
  alice: ["Alice's notes"],
  hana: ["Leave policy"],
};

function DocumentTitles() {
  const documents = useQuery({
    queryKey: queryKeys.documents.list(),
    queryFn: () => listDocuments(),
  });
  if (!documents.data) return <p>Loading</p>;
  return (
    <ul aria-label="Documents">
      {documents.data.items.map((document) => (
        <li key={document.doc_id}>{document.title}</li>
      ))}
    </ul>
  );
}

function renderSwitcher() {
  setCurrentUser("alice");
  const fetchMock = mockApi({
    "GET /api/documents": ({ user }: FakeRequest) =>
      (LIBRARIES[user] ?? []).map((title, index) => makeDocument({ doc_id: `${user}-${index}`, title })),
  });
  const queryClient = testQueryClient();
  render(
    <AppProviders queryClient={queryClient}>
      <UserSwitcher />
      <UserBoundary>
        <DocumentTitles />
      </UserBoundary>
    </AppProviders>,
  );
  return { fetchMock, queryClient };
}

async function switchTo(name: string) {
  const trigger = await screen.findByRole("button", { name: /^Switch user:/ });
  fireEvent.keyDown(trigger, { key: "Enter" });
  const menu = await screen.findByRole("menu");
  fireEvent.click(within(menu).getByRole("menuitemradio", { name: new RegExp(name) }));
}

describe("switching user", () => {
  it("shows the current user's groups", async () => {
    mockApi();
    setCurrentUser("hana");
    render(
      <AppProviders queryClient={testQueryClient()}>
        <UserSwitcher />
      </AppProviders>,
    );

    const trigger = await screen.findByRole("button", { name: "Switch user: Hana (HR)" });
    expect(within(trigger).getByText("hr")).toBeTruthy();
    expect(within(trigger).getByText("everyone")).toBeTruthy();
  });

  it("never shows the previous user's data and refetches on switching back", async () => {
    const { fetchMock, queryClient } = renderSwitcher();
    expect(await screen.findByText("Alice's notes")).toBeTruthy();

    await switchTo("Hana");

    // At once, before hana's list arrives, alice's is gone from the page and the cache.
    expect(screen.queryByText("Alice's notes")).toBeNull();
    expect(localStorage.getItem("groundwork.user")).toBe("hana");
    expect(await screen.findByText("Leave policy")).toBeTruthy();
    expect(screen.queryByText("Alice's notes")).toBeNull();
    const cached = JSON.stringify(queryClient.getQueryCache().getAll().map((q) => q.state.data));
    expect(cached).not.toContain("Alice's notes");

    await switchTo("Alice");

    expect(screen.queryByText("Leave policy")).toBeNull();
    expect(await screen.findByText("Alice's notes")).toBeTruthy();
    expect(requestsTo(fetchMock, "/api/documents").map((request) => request.user)).toEqual([
      "alice",
      "hana",
      "alice",
    ]);
  });
});
