import { createRoute, stripSearchParams, type SearchSchemaInput } from "@tanstack/react-router";

import { DocumentDrawer } from "@/screens/library/DocumentDrawer";
import { LibraryPage } from "@/screens/library/LibraryPage";

import {
  LIBRARY_SEARCH_DEFAULTS,
  parseLibrarySearch,
  type LibrarySearch,
} from "./librarySearch";
import { rootRoute } from "./root";

export const libraryRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/library",
  // Typed so links may give any subset of the params; the page always reads a full LibrarySearch.
  validateSearch: (raw: Partial<LibrarySearch> & SearchSchemaInput) => parseLibrarySearch(raw),
  search: { middlewares: [stripSearchParams(LIBRARY_SEARCH_DEFAULTS)] },
  component: LibraryPage,
});

/** The document drawer, rendered by LibraryPage's <Outlet /> over the table. Keeps the filters. */
export const libraryDocumentRoute = createRoute({
  getParentRoute: () => libraryRoute,
  path: "$documentId",
  component: DocumentDrawer,
});
