import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { getRouteApi } from "@tanstack/react-router";
import { Download, Trash2 } from "lucide-react";
import { useState } from "react";

import { downloadDocument, getDocument, isNotFoundError, updateDocument } from "@/api/client";
import { queryKeys } from "@/api/queryKeys";
import type { DocumentDetail, DocumentPatch } from "@/api/types";
import { useMe } from "@/app/user";
import { ConfirmDialog, Drawer } from "@/components/overlays";
import { BUTTON, ErrorBanner, LoadingLines, NotFound } from "@/components/states";
import { useToast } from "@/components/toast/ToastProvider";

import { DeleteDocumentsDialog } from "./delete/DeleteDocumentsDialog";
import { DocumentIndexes, LastJob, dateTime } from "./drawer/DocumentFacts";
import { EditableFields, MetadataList, ReadOnlyFields } from "./drawer/DocumentFields";
import {
  accessWarning,
  formValuesOf,
  patchOf,
  validate,
  type DocumentFormValues,
} from "./drawer/documentForm";

const route = getRouteApi("/library/$documentId");

const PRIMARY =
  "inline-flex min-h-9 items-center justify-center gap-2 rounded-lg border border-primary bg-primary px-3.5 font-medium text-primary-foreground hover:bg-primary/90 disabled:opacity-50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary";
const DANGER_OUTLINE =
  "inline-flex min-h-9 items-center justify-center gap-2 rounded-lg border border-error-border bg-card px-3.5 font-medium text-error-fg hover:bg-error-bg focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary";

interface FormState {
  docId: string;
  /** What the server holds. */
  saved: DocumentFormValues;
  /** What the form shows. */
  values: DocumentFormValues;
}

/**
 * The document drawer at /library/$documentId (04-library-drawer.html): edit a document's tags and
 * groups, see its indexes and last job, download or delete it. A document that doesn't exist and
 * one this user can't see both render "not found" (rule 8). Closing returns to the library with
 * its filters.
 */
export function DocumentDrawer() {
  const { documentId } = route.useParams();
  const navigate = route.useNavigate();
  const queryClient = useQueryClient();
  const { toast } = useToast();
  const me = useMe();
  const detail = useQuery({
    queryKey: queryKeys.documents.detail(documentId),
    queryFn: () => getDocument(documentId),
  });

  const [form, setForm] = useState<FormState | null>(null);
  const [confirmDiscard, setConfirmDiscard] = useState(false);
  const [deleting, setDeleting] = useState(false);

  // Start the form from the document once it has loaded (React's "adjust state on new data").
  const document = detail.data;
  if (document && form?.docId !== document.doc_id) {
    const values = formValuesOf(document);
    setForm({ docId: document.doc_id, saved: values, values });
  }
  const current = form && document && form.docId === document.doc_id ? form : null;

  const patch: DocumentPatch = current ? patchOf(current.saved, current.values) : {};
  const errors = current ? validate(current.saved, current.values) : {};
  const changed = Object.keys(patch).length > 0 || Object.keys(errors).length > 0;
  const editable = document?.can_edit === true && me.data !== undefined;

  function close() {
    // Back to the library, keeping its filters.
    void navigate({ to: "/library", search: (previous) => previous });
  }

  function requestClose() {
    if (editable && changed) setConfirmDiscard(true);
    else close();
  }

  const save = useMutation({
    mutationFn: (changes: DocumentPatch) => updateDocument(documentId, changes),
    onSuccess: (updated, changes) => {
      const lostAccess =
        changes.access_groups !== undefined &&
        me.data !== undefined &&
        accessWarning(changes.access_groups, me.data) === "loses-access";
      toast({
        title: `Saved ${updated.title}`,
        description: lostAccess ? "You no longer see it." : undefined,
      });
      const values = formValuesOf(updated);
      setForm({ docId: updated.doc_id, saved: values, values });
      if (lostAccess) {
        // Its detail would now answer 404: don't fetch it again while closing.
        queryClient.removeQueries({ queryKey: queryKeys.documents.detail(documentId) });
        close();
      }
      void queryClient.invalidateQueries({ queryKey: queryKeys.documents.all() });
      void queryClient.invalidateQueries({ queryKey: queryKeys.libraryFacets() });
    },
  });

  const download = useMutation({
    mutationFn: (target: DocumentDetail) => downloadDocument(target.doc_id, target.filename),
    onError: (error) =>
      toast({ title: "Download failed", description: error.message, variant: "error" }),
  });

  const title = document?.title ?? "Document";

  return (
    <Drawer
      open
      onOpenChange={(open) => {
        if (!open) requestClose();
      }}
      title={title}
      meta={document && <DocumentMeta document={document} />}
      footer={
        document &&
        current && (
          <>
            <div className="flex gap-2">
              {document.downloadable && (
                <button
                  type="button"
                  className={BUTTON}
                  disabled={download.isPending}
                  aria-busy={download.isPending}
                  onClick={() => download.mutate(document)}
                >
                  <Download className="size-3.5" aria-hidden="true" />
                  Download
                </button>
              )}
              {document.can_delete && (
                <button
                  type="button"
                  className={DANGER_OUTLINE}
                  onClick={() => setDeleting(true)}
                >
                  <Trash2 className="size-3.5" aria-hidden="true" />
                  Delete
                </button>
              )}
            </div>
            {editable && (
              <div className="flex gap-2">
                <button type="button" className={BUTTON} onClick={requestClose}>
                  Cancel
                </button>
                <button
                  type="button"
                  className={PRIMARY}
                  disabled={
                    Object.keys(patch).length === 0 ||
                    Object.keys(errors).length > 0 ||
                    save.isPending
                  }
                  aria-busy={save.isPending}
                  onClick={() => save.mutate(patch)}
                >
                  {save.isPending ? "Saving…" : "Save changes"}
                </button>
              </div>
            )}
          </>
        )
      }
    >
      {detail.isPending ? (
        <LoadingLines lines={5} label="Loading document" />
      ) : detail.isError ? (
        isNotFoundError(detail.error) ? (
          <NotFound what="document" />
        ) : (
          <ErrorBanner error={detail.error} onRetry={() => void detail.refetch()} />
        )
      ) : current && me.data ? (
        <>
          {editable ? (
            <EditableFields
              values={current.values}
              errors={errors}
              editor={me.data}
              disabled={save.isPending}
              onChange={(values) => setForm({ ...current, values })}
            />
          ) : (
            <ReadOnlyFields document={detail.data} />
          )}
          {save.isError && (
            <p
              role="alert"
              className="m-0 rounded-lg border border-error-border bg-error-bg px-3.5 py-3 text-[13px] text-error-fg"
            >
              <b>Not saved.</b> {save.error.message}
            </p>
          )}
          <MetadataList metadata={detail.data.metadata} />
          <DocumentIndexes indexes={detail.data.indexes} />
          <LastJob job={detail.data.jobs[0]} />
        </>
      ) : (
        <LoadingLines lines={5} label="Loading document" />
      )}

      <ConfirmDialog
        open={confirmDiscard}
        onOpenChange={setConfirmDiscard}
        title="Discard your changes?"
        description={`Your changes to “${title}” haven't been saved.`}
        confirmLabel="Discard changes"
        cancelLabel="Keep editing"
        onConfirm={close}
      />
      {document?.can_delete && (
        <DeleteDocumentsDialog
          documents={[document]}
          open={deleting}
          onOpenChange={setDeleting}
          onDeleted={close}
        />
      )}
    </Drawer>
  );
}

function DocumentMeta({ document }: { document: DocumentDetail }) {
  const added = dateTime(document.ingested_at).slice(0, 10);
  return (
    <span className="text-[13px] text-muted-foreground wrap-anywhere">
      {document.collection_id} · {document.filename} · added {added}
      {document.owner_id === null ? " from the corpus" : ` by ${document.owner_id}`}
    </span>
  );
}
