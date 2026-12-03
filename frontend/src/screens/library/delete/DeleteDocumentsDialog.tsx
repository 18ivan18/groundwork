import { useQueryClient } from "@tanstack/react-query";
import { useEffect, useId, useMemo, useState } from "react";

import { ApiError, deleteDocument, deleteDocuments } from "@/api/client";
import { queryKeys } from "@/api/queryKeys";
import type { LibraryDocument } from "@/api/types";
import { useMe } from "@/app/user";
import { ConfirmDialog } from "@/components/overlays";
import { useToast } from "@/components/toast/ToastProvider";
import { plural } from "@/lib/format";

import { canDelete } from "./permissions";

export interface DeleteDocumentsDialogProps {
  /** The documents asked for. Those this user can't delete are named and left alone. */
  documents: LibraryDocument[];
  open: boolean;
  onOpenChange: (open: boolean) => void;
  /** The ids the server deleted. */
  onDeleted?: (deletedIds: string[]) => void;
  /** Focused on close when what opened the dialog is gone, such as a deleted row. */
  returnFocusTo?: HTMLElement | null;
}

/** More deletable documents than this: type their number to confirm. */
export const TYPE_TO_CONFIRM_ABOVE = 10;

const LIST = "m-0 pl-[18px] text-[13px] text-secondary-foreground";

/** Why this user can't delete it. Both are visible in the library row already. */
function reason(document: LibraryDocument): string {
  return document.owner_id === null ? "comes from a corpus" : `belongs to ${document.owner_id}`;
}

/**
 * Asks before deleting documents (05-library-delete.html): names what is removed, says which of
 * the chosen documents this user can't delete, and deletes only the others. Focus starts on
 * Cancel; Escape cancels.
 */
export function DeleteDocumentsDialog({
  documents,
  open,
  onOpenChange,
  onDeleted,
  returnFocusTo,
}: DeleteDocumentsDialogProps) {
  const me = useMe();
  const queryClient = useQueryClient();
  const { toast } = useToast();
  const [typed, setTyped] = useState("");
  const [error, setError] = useState<string | null>(null);
  const typedId = useId();
  const returnFocusRef = useMemo(() => ({ current: returnFocusTo ?? null }), [returnFocusTo]);

  // Each opening starts afresh.
  useEffect(() => {
    if (open) {
      setTyped("");
      setError(null);
    }
  }, [open]);

  const ready = me.data !== undefined;
  const deletable = documents.filter((document) => canDelete(document, me.data));
  const blocked = ready ? documents.filter((document) => !canDelete(document, me.data)) : [];
  const count = deletable.length;
  const chunks = deletable.reduce((sum, document) => sum + document.chunks, 0);
  const typeToConfirm = count > TYPE_TO_CONFIRM_ABOVE;
  const single = count === 1 ? deletable[0] : undefined;

  async function refresh(deleted: string[]) {
    // A deleted document's detail is marked stale but not refetched while a drawer still shows
    // it: it would only answer 404. Opening it again fetches it, and says "not found".
    const gone = new Set(deleted);
    await Promise.all([
      queryClient.invalidateQueries({ queryKey: queryKeys.documents.lists() }),
      queryClient.invalidateQueries({
        queryKey: queryKeys.documents.details(),
        predicate: (query) => !gone.has(String(query.queryKey[2])),
      }),
      ...deleted.map((docId) =>
        queryClient.invalidateQueries({
          queryKey: queryKeys.documents.detail(docId),
          refetchType: "none",
        }),
      ),
      queryClient.invalidateQueries({ queryKey: queryKeys.libraryFacets() }),
      // Deleting cancels a document's unfinished ingestion job.
      queryClient.invalidateQueries({ queryKey: queryKeys.jobs.all() }),
    ]);
  }

  async function remove() {
    setError(null);
    let deleted: string[];
    let missing: string[] = [];
    try {
      if (single) {
        await deleteDocument(single.doc_id);
        deleted = [single.doc_id];
      } else {
        const result = await deleteDocuments(deletable.map((document) => document.doc_id));
        deleted = result.deleted;
        missing = result.not_found;
      }
    } catch (caught) {
      if (caught instanceof ApiError && caught.isNotFound) {
        // Gone already, or never this user's: the server doesn't say which, and neither do we.
        setError("It could not be deleted: it may already be gone.");
        void refresh([]);
      } else {
        setError(caught instanceof Error ? caught.message : "Nothing was deleted. Try again.");
      }
      throw caught;
    }

    const deletedIds = new Set(deleted);
    const removed = deletable.filter((document) => deletedIds.has(document.doc_id));
    toast({
      title:
        removed.length === 1
          ? `Deleted ${removed[0].title}`
          : `${plural(removed.length, "document")} deleted`,
      // Never why: one can be missing because it is gone or because it was never theirs.
      description:
        missing.length > 0
          ? `${plural(missing.length, "other document")} could not be deleted.`
          : undefined,
    });
    onDeleted?.(deleted);
    void refresh(deleted);
  }

  const title = !ready
    ? "Delete documents"
    : count === 0
      ? "You can't delete these documents"
      : single
        ? `Delete “${single.title}”?`
        : `Delete ${plural(count, "document")}?`;

  const description = !ready
    ? "Checking what you can delete…"
    : count === 0
      ? "Only a document's owner or an admin can delete it, and nobody deletes a corpus document here."
      : `This removes ${count === 1 ? "the file and its" : "the files and their"} ${plural(chunks, "chunk")} from every index. It can't be undone.`;

  return (
    <ConfirmDialog
      open={open}
      onOpenChange={onOpenChange}
      title={title}
      description={description}
      confirmLabel={count > 1 ? `Delete ${plural(count, "document")}` : "Delete document"}
      onConfirm={remove}
      confirmDisabled={count === 0 || (typeToConfirm && typed.trim() !== String(count))}
      returnFocusTo={returnFocusRef}
    >
      {count > 1 && (
        <ul aria-label="Documents to delete" className={`${LIST} max-h-48 overflow-auto`}>
          {deletable.map((document) => (
            <li key={document.doc_id}>
              {document.title}{" "}
              <span className="text-muted-foreground">· {plural(document.chunks, "chunk")}</span>
            </li>
          ))}
        </ul>
      )}
      {count > 0 && (
        <ul className={LIST}>
          <li>
            {count === 1
              ? "If it is still being indexed, its job is cancelled."
              : "Any still being indexed has its job cancelled."}
          </li>
        </ul>
      )}
      {blocked.length === 1 && (
        <div role="note" className="rounded-lg bg-chip px-3.5 py-3 text-[13px] text-primary">
          {count > 0 ? "1 other selected document, " : "The selected document, "}“
          {blocked[0].title}”, {reason(blocked[0])} and is left unchanged.
        </div>
      )}
      {blocked.length > 1 && (
        <div role="note" className="flex flex-col gap-1.5 rounded-lg bg-chip px-3.5 py-3 text-[13px] text-primary">
          {count > 0
            ? `${blocked.length} other selected documents are left unchanged:`
            : `The ${blocked.length} selected documents are left unchanged:`}
          <ul aria-label="Documents you can't delete" className="m-0 max-h-32 overflow-auto pl-[18px]">
            {blocked.map((document) => (
              <li key={document.doc_id}>
                “{document.title}” {reason(document)}
              </li>
            ))}
          </ul>
        </div>
      )}
      {typeToConfirm && (
        <label htmlFor={typedId} className="flex flex-col gap-1.5 text-[13px] font-medium">
          Type {count} to confirm
          <input
            id={typedId}
            inputMode="numeric"
            autoComplete="off"
            value={typed}
            onChange={(event) => setTyped(event.target.value)}
            className="h-9 rounded-lg border border-input bg-card px-3 font-normal focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary"
          />
        </label>
      )}
      {error && (
        <p
          role="alert"
          className="m-0 rounded-lg border border-error-border bg-error-bg px-3.5 py-3 text-[13px] text-error-fg"
        >
          {error}
        </p>
      )}
    </ConfirmDialog>
  );
}
