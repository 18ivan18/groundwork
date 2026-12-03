import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { getRouteApi, Outlet } from "@tanstack/react-router";
import { Library } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";

import { getHealth, getLibraryFacets, listDocuments } from "@/api/client";
import { queryKeys } from "@/api/queryKeys";
import type { DocumentListParams, DocumentSort, LibraryDocument } from "@/api/types";
import { useCurrentUser, useIsAdmin, useMe } from "@/app/user";
import { PageHeader } from "@/components/PageHeader";
import { EmptyState, ErrorBanner, NoMatch, TableSkeleton } from "@/components/states";
import {
  hasLibraryFilters,
  LIBRARY_PAGE_SIZE,
  libraryDocumentParams,
  type LibrarySearch,
} from "@/routes/librarySearch";
import { DeleteDocumentsDialog } from "@/screens/library/delete/DeleteDocumentsDialog";
import { UploadButton } from "@/screens/library/upload/UploadButton";

import { BulkBar } from "./table/BulkBar";
import { LibraryFilters, type FilterPatch } from "./table/LibraryFilters";
import { LibraryTable } from "./table/LibraryTable";
import { deletableSelection, jobRows, showsDocuments } from "./table/libraryRows";
import { Pagination } from "./table/Pagination";
import { useLibraryJobs } from "./table/useLibraryJobs";

// Read the route's typed search params through getRouteApi, not by importing the route, so the
// route file can import this component without a cycle.
const route = getRouteApi("/library");

/** Asks only for the count: the X-Total-Count of the unfiltered list. */
const COUNT_PARAMS: DocumentListParams = { limit: 1 };

const count = (value: number) => value.toLocaleString("en-US");

/**
 * "Documents you can see. 412 documents." The count is of the documents this user can read,
 * never the active index's total from /api/health, which would tell them how many they can't
 * (rule 8). Only an admin, who reads every document, also gets the index's chunk total.
 */
function HeaderText({ documents, chunks }: { documents?: number; chunks?: number }) {
  if (documents === undefined) return <>Documents you can see.</>;
  return (
    <>
      Documents you can see. {count(documents)} document{documents === 1 ? "" : "s"}
      {chunks === undefined ? "" : ` · ${count(chunks)} chunks in the active index`}.
    </>
  );
}

/** The library (03-library.html): filters, sort and page live in the URL; the drawer opens over it. */
export function LibraryPage() {
  const search = route.useSearch();
  const navigate = route.useNavigate();
  const { userId } = useCurrentUser();
  const me = useMe();
  const isAdmin = useIsAdmin();

  const filtered = hasLibraryFilters(search);
  const withDocuments = showsDocuments(search);
  const params = libraryDocumentParams(search);

  const documents = useQuery({
    queryKey: queryKeys.documents.list(params),
    queryFn: () => listDocuments(params),
    enabled: withDocuments,
    placeholderData: keepPreviousData,
  });
  // Unfiltered, the list's own total is the count; filtered, one more request asks for it.
  const unfiltered = useQuery({
    queryKey: queryKeys.documents.list(COUNT_PARAMS),
    queryFn: () => listDocuments(COUNT_PARAMS),
    enabled: filtered,
  });
  const facets = useQuery({ queryKey: queryKeys.libraryFacets(), queryFn: getLibraryFacets });
  // The shell already reads /api/health; only an admin's header shows its chunk total.
  const health = useQuery({ queryKey: queryKeys.health(), queryFn: getHealth });
  const indexChunks = isAdmin === true ? (health.data?.chunks ?? undefined) : undefined;
  const jobs = useLibraryJobs();

  const visible = filtered
    ? unfiltered.data?.total
    : documents.isPlaceholderData
      ? undefined
      : documents.data?.total;

  // --- URL changes ---------------------------------------------------------------------------

  const setFilters = useCallback(
    (patch: FilterPatch, options: { replace?: boolean } = {}) =>
      void navigate({
        to: "/library",
        search: (previous) => ({ ...previous, ...patch, page: 1 }),
        replace: options.replace,
      }),
    [navigate],
  );
  const clearFilters = () =>
    void navigate({ to: "/library", search: (previous) => ({ sort: previous.sort }) });
  const setSort = (sort: DocumentSort) =>
    void navigate({ to: "/library", search: (previous) => ({ ...previous, sort, page: 1 }) });
  const setPage = (page: number) =>
    void navigate({ to: "/library", search: (previous) => ({ ...previous, page }) });
  const openDocument = (documentId: string) =>
    void navigate({
      to: "/library/$documentId",
      params: { documentId },
      search: (previous) => previous,
    });

  // --- Selection -----------------------------------------------------------------------------

  const [selected, setSelected] = useState<Map<string, LibraryDocument>>(() => new Map());
  const [deleting, setDeleting] = useState(false);
  const deleteButton = useRef<HTMLButtonElement>(null);

  // A new filter or sort starts a new selection; turning pages keeps it.
  const view = JSON.stringify({ ...search, page: undefined } satisfies Partial<LibrarySearch>);
  useEffect(() => setSelected(new Map()), [view]);

  const select = (rows: LibraryDocument[], on: boolean) =>
    setSelected((previous) => {
      const next = new Map(previous);
      for (const row of rows) {
        if (on) next.set(row.doc_id, row);
        else next.delete(row.doc_id);
      }
      return next;
    });
  const unselect = (ids: string[]) =>
    setSelected((previous) => {
      const next = new Map(previous);
      for (const id of ids) next.delete(id);
      return next;
    });
  const selectedDocuments = useMemo(() => [...selected.values()], [selected]);
  const selectedIds = useMemo(() => new Set(selected.keys()), [selected]);
  const { deletable, message } = deletableSelection(selectedDocuments, me.data);

  // --- Rows ----------------------------------------------------------------------------------

  const items = withDocuments ? (documents.data?.items ?? []) : [];
  const total = withDocuments ? (documents.data?.total ?? 0) : 0;
  // Uploads without a document yet sit above the documents, on the first page only.
  const pendingRows =
    withDocuments && search.page > 1 ? [] : jobRows(jobs.data ?? [], search, userId);

  // A page past the end (after a delete, or from an old link) moves back to the last one.
  const lastPage = Math.max(1, Math.ceil(total / LIBRARY_PAGE_SIZE));
  const pastEnd =
    withDocuments && documents.isSuccess && !documents.isPlaceholderData && search.page > lastPage;
  useEffect(() => {
    if (!pastEnd) return;
    void navigate({
      to: "/library",
      search: (previous) => ({ ...previous, page: lastPage }),
      replace: true,
    });
  }, [pastEnd, lastPage, navigate]);

  const loading = (withDocuments && documents.isPending) || jobs.isPending;
  const error = (withDocuments ? documents.error : null) ?? jobs.error;
  const retry = () => {
    if (withDocuments) void documents.refetch();
    void jobs.refetch();
  };

  let body: ReactNode = null;
  if (withDocuments && documents.isError) {
    // The error banner says what happened.
  } else if (loading || pastEnd) {
    body = <TableSkeleton rows={6} columns={11} label="Loading documents" />;
  } else if (items.length === 0 && pendingRows.length === 0) {
    body = filtered ? (
      <NoMatch onClearFilters={clearFilters} />
    ) : (
      <EmptyState
        icon={<Library />}
        title="No documents yet"
        description="Upload TXT, Markdown, HTML or PDF files. Only you can see them unless you share them with a group."
        action={<UploadButton />}
      />
    );
  } else {
    body = (
      <>
        <LibraryTable
          documents={items}
          jobs={pendingRows}
          sort={search.sort}
          onSort={setSort}
          selected={selectedIds}
          onSelect={select}
          onOpen={openDocument}
        />
        {withDocuments && total > 0 && (
          <Pagination
            page={search.page}
            pageSize={LIBRARY_PAGE_SIZE}
            total={total}
            onPage={setPage}
          />
        )}
      </>
    );
  }

  return (
    <>
      <PageHeader
        title="Library"
        description={<HeaderText documents={visible} chunks={indexChunks} />}
        actions={<UploadButton />}
      />
      <div className="mt-5 flex flex-col gap-4">
        <LibraryFilters
          search={search}
          facets={facets.data}
          onChange={setFilters}
          onClear={clearFilters}
        />
        {error && <ErrorBanner error={error} onRetry={retry} />}
        {selected.size > 0 && (
          <BulkBar
            ref={deleteButton}
            count={selected.size}
            deletable={deletable.length}
            message={message}
            onClear={() => setSelected(new Map())}
            onDelete={() => setDeleting(true)}
          />
        )}
        {body}
      </div>
      <DeleteDocumentsDialog
        documents={selectedDocuments}
        open={deleting}
        onOpenChange={setDeleting}
        onDeleted={unselect}
        returnFocusTo={deleteButton.current}
      />
      {/* The document drawer, at /library/$documentId. */}
      <Outlet />
    </>
  );
}
