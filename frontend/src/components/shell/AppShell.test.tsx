import { fireEvent, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { mockApi } from "@/test/api";
import { renderApp } from "@/test/renderApp";

const CHAT_API = { "GET /api/documents": [] };

async function nav() {
  return screen.findByRole("navigation", { name: "Main" });
}

describe("app shell", () => {
  it("hides Lab and Admin from a user outside the admin group", async () => {
    mockApi(CHAT_API);
    await renderApp("/chat", { user: "alice" });

    const main = await nav();
    await screen.findByRole("button", { name: "Switch user: Alice" });
    expect(within(main).getByRole("link", { name: "Library" })).toBeTruthy();
    expect(within(main).queryByRole("heading", { name: "Lab" })).toBeNull();
    expect(within(main).queryByRole("link", { name: "Indexes" })).toBeNull();
    expect(within(main).queryByRole("link", { name: "Metrics" })).toBeNull();
  });

  it("shows Lab and Admin to an admin", async () => {
    mockApi(CHAT_API);
    await renderApp("/chat", { user: "admin" });

    const main = await nav();
    expect(await within(main).findByRole("link", { name: "Indexes" })).toBeTruthy();
    expect(within(main).getByRole("heading", { name: "Admin" })).toBeTruthy();
    expect(within(main).getByRole("link", { name: "Metrics" })).toBeTruthy();
  });

  it("answers a Lab page for a non-admin exactly like an unknown URL", async () => {
    mockApi(CHAT_API);
    const lab = await renderApp("/lab/indexes", { user: "alice" });
    const labText = (await screen.findByRole("heading", { name: "Page not found" })).closest(
      "div",
    )?.textContent;
    lab.unmount();

    await renderApp("/no-such-page", { user: "alice" });
    const unknownText = (await screen.findByRole("heading", { name: "Page not found" })).closest(
      "div",
    )?.textContent;

    expect(labText).toBe(unknownText);
  });

  it("opens a Lab page for an admin", async () => {
    mockApi(CHAT_API);
    await renderApp("/lab/indexes", { user: "admin" });

    expect(await screen.findByRole("heading", { name: "Indexes", level: 1 })).toBeTruthy();
  });

  it("redirects / to the chat and marks it as the current page", async () => {
    mockApi(CHAT_API);
    const { router } = await renderApp("/");

    expect(router.state.location.pathname).toBe("/chat");
    const chat = within(await nav()).getByRole("link", { name: "Chat" });
    expect(chat.getAttribute("aria-current")).toBe("page");
  });

  it("names the active index in the header", async () => {
    mockApi(CHAT_API);
    await renderApp("/chat");

    expect(await screen.findByText("index · window-400-header")).toBeTruthy();
  });

  it("focuses the page's search input on /, but not while typing", async () => {
    mockApi(CHAT_API);
    await renderApp("/chat");
    await nav();
    const search = document.createElement("input");
    search.setAttribute("data-search-input", "");
    document.querySelector("main")?.append(search);

    fireEvent.keyDown(document.body, { key: "/" });
    expect(document.activeElement).toBe(search);

    const other = screen.getByRole("textbox", { name: /question/i });
    other.focus();
    fireEvent.keyDown(other, { key: "/" });
    expect(document.activeElement).toBe(other);
  });
});
