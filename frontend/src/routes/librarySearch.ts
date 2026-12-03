// The library's filters, sort, search and page, held in the URL (03-library.html):
// `/library?collection=northwind&status=failed&page=2`. Values equal to the defaults are left out
// of the URL by the route's stripSearchParams middleware.
import { z } from "zod";

import type { DocumentListParams, DocumentSort } from "@/api/types";
import { searchList } from "@/lib/searchParams";

export const LIBRARY_STATUSES = ["indexed", "in_progress", "failed"] as const;
export type LibraryStatus = (typeof LIBRARY_STATUSES)[number];

export const LIBRARY_SORTS = [
  "title",
  "-title",
  "ingested_at",
  "-ingested_at",
  "doc_date",
  "-doc_date",
] as const satisfies readonly DocumentSort[];

export const LIBRARY_PAGE_SIZE = 25;

const text = z.string().trim().min(1);

export const librarySearchSchema = z.object({
  collection: searchList(text),
  /** Document types. */
  type: searchList(text),
  /** Access groups. */
  access: searchList(text),
  status: searchList(z.enum(LIBRARY_STATUSES)),
  /** `me`: only the user's own uploads. */
  owner: z.literal("me").optional().catch(undefined),
  /** Text in the title or file name. */
  q: z.string().default("").catch(""),
  sort: z.enum(LIBRARY_SORTS).default("title").catch("title"),
  /** 1-based. */
  page: z.coerce.number().int().min(1).default(1).catch(1),
});

export type LibrarySearch = z.output<typeof librarySearchSchema>;

/** Left out of the URL when equal. */
export const LIBRARY_SEARCH_DEFAULTS = {
  collection: [],
  type: [],
  access: [],
  status: [],
  q: "",
  sort: "title",
  page: 1,
} satisfies Partial<LibrarySearch>;

export function parseLibrarySearch(raw: unknown): LibrarySearch {
  return librarySearchSchema.parse(raw ?? {});
}

/** True when any filter or the search text narrows the list. */
export function hasLibraryFilters(search: LibrarySearch): boolean {
  return (
    search.collection.length + search.type.length + search.access.length + search.status.length >
      0 ||
    search.owner !== undefined ||
    search.q.trim() !== ""
  );
}

/**
 * The GET /api/documents params for a library view. `status` has no API param: documents still
 * being indexed come from the jobs, which the library screen merges in.
 */
export function libraryDocumentParams(
  search: LibrarySearch,
  pageSize = LIBRARY_PAGE_SIZE,
): DocumentListParams {
  return {
    collection: search.collection,
    doc_type: search.type,
    access_group: search.access,
    mine: search.owner === "me" || undefined,
    q: search.q.trim() || undefined,
    sort: search.sort,
    offset: (search.page - 1) * pageSize,
    limit: pageSize,
  };
}
