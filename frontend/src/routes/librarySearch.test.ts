import { createMemoryHistory } from "@tanstack/react-router";
import { describe, expect, it } from "vitest";

import { parseSearch } from "@/lib/searchParams";
import { createAppRouter } from "@/router";
import { testQueryClient } from "@/test/renderApp";

import {
  LIBRARY_SEARCH_DEFAULTS,
  libraryDocumentParams,
  parseLibrarySearch,
  type LibrarySearch,
} from "./librarySearch";

async function routerAt(path: string) {
  const router = createAppRouter({
    queryClient: testQueryClient(),
    history: createMemoryHistory({ initialEntries: [path] }),
  });
  await router.load();
  return router;
}

describe("library search params", () => {
  it("fills in the defaults when the URL has none", () => {
    expect(parseLibrarySearch({})).toEqual({ ...LIBRARY_SEARCH_DEFAULTS, owner: undefined });
  });

  it("reads one or several values from the URL, dropping invalid ones", () => {
    const raw = parseSearch(
      "?collection=northwind&collection=books&collection=northwind&type=policy" +
        "&access=hr&status=failed&status=bogus&owner=me&q=leave&sort=-title&page=3",
    );

    expect(parseLibrarySearch(raw)).toEqual({
      collection: ["northwind", "books"],
      type: ["policy"],
      access: ["hr"],
      status: ["failed"],
      owner: "me",
      q: "leave",
      sort: "-title",
      page: 3,
    } satisfies LibrarySearch);
  });

  it("falls back to the defaults for values it can't use", () => {
    const search = parseLibrarySearch(parseSearch("?page=0&sort=size&owner=bob"));

    expect(search.page).toBe(1);
    expect(search.sort).toBe("title");
    expect(search.owner).toBeUndefined();
    expect(parseLibrarySearch(parseSearch("?page=abc")).page).toBe(1);
  });

  it("round-trips through the URL, leaving the defaults out", async () => {
    const router = await routerAt("/library?collection=northwind&status=failed&page=2");

    // The validated search the library page reads.
    expect(router.state.matches.at(-1)?.search).toEqual({
      collection: ["northwind"],
      status: ["failed"],
      type: [],
      access: [],
      owner: undefined,
      page: 2,
      sort: "title",
      q: "",
    });

    await router.navigate({
      to: "/library",
      search: { collection: ["northwind"], status: ["failed"], page: 1, q: "", sort: "title" },
    });
    expect(router.state.location.href).toBe("/library?collection=northwind&status=failed");

    await router.navigate({
      to: "/library",
      search: { collection: ["northwind", "books"], status: ["failed"], sort: "-doc_date" },
    });
    expect(router.state.location.href).toBe(
      "/library?collection=northwind&collection=books&status=failed&sort=-doc_date",
    );

    const fullDefaults = router.buildLocation({ to: "/library", search: LIBRARY_SEARCH_DEFAULTS });
    expect(fullDefaults.href).toBe("/library");
  });

  it("keeps the filters when the document drawer opens", async () => {
    const router = await routerAt("/library?collection=northwind");

    await router.navigate({
      to: "/library/$documentId",
      params: { documentId: "doc-1" },
      // Keep the current search: the library's filters stay under the drawer.
      search: true,
    });

    expect(router.state.location.href).toBe("/library/doc-1?collection=northwind");
  });

  it("maps a view onto the document list API", () => {
    const search = parseLibrarySearch(
      parseSearch("?collection=northwind&type=policy&access=hr&owner=me&q=%20leave%20&page=3"),
    );

    expect(libraryDocumentParams(search, 10)).toEqual({
      collection: ["northwind"],
      doc_type: ["policy"],
      access_group: ["hr"],
      mine: true,
      q: "leave",
      sort: "title",
      offset: 20,
      limit: 10,
    });
  });
});
