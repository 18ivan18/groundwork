import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useNavigate } from "@tanstack/react-router";
import { Upload, X } from "lucide-react";
import { Dialog } from "radix-ui";
import { useId, useRef, useState, type DragEvent } from "react";

import { getCollections, getConfig } from "@/api/client";
import { queryKeys } from "@/api/queryKeys";
import type { Collection } from "@/api/types";
import { useCurrentUser, useMe } from "@/app/user";
import { useReturnFocus } from "@/components/overlays";
import { BUTTON, PRIMARY_BUTTON } from "@/components/states";
import { useToast } from "@/components/toast/ToastProvider";
import { fileSize, plural, uploadLimits } from "@/lib/format";

import { addFiles, checkFile, fileKey, type FileCheck } from "./fileChecks";
import { uploadFiles } from "./uploadBatch";

/** Where uploads go unless the uploader picks another collection (the API's default too). */
export const DEFAULT_COLLECTION = "uploads";
const PRIVATE_PREFIX = "private:";

const FIELD = "flex flex-col gap-1.5";
const FIELD_LABEL = "text-[13px] font-medium";
const INPUT =
  "min-h-9 rounded-lg border border-input bg-card px-2.5 text-sm focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-primary";
const CHECK = "size-4 accent-primary";
const BADGE = "inline-flex items-center rounded-md px-2 py-0.5 text-xs font-semibold whitespace-nowrap";
const BADGE_OK = `${BADGE} bg-success-bg text-success-fg`;
const BADGE_ERR = `${BADGE} border border-error-border bg-error-bg text-error-fg`;
const BADGE_INFO = `${BADGE} bg-chip text-primary`;
const CHIP_GROUP = "rounded-full bg-chip px-2 py-0.5 font-mono text-[11px] text-primary";
const CHIP_PRIVATE =
  "rounded-full border border-dashed border-input bg-muted px-2 py-0.5 font-mono text-[11px] text-secondary-foreground";

/**
 * The collections an upload may go to. Protected collections hold the corpora, which change only
 * through the corpora (D30), so they are not offered. `uploads` is always offered: it may not exist
 * until the first upload creates it.
 */
export function uploadCollections(collections: Collection[] | undefined): string[] {
  const open = (collections ?? []).filter((c) => !c.protected).map((c) => c.id);
  return [...new Set([DEFAULT_COLLECTION, ...open])];
}

export interface UploadDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
}

/**
 * Upload several files with one set of tags and access groups (06-upload.html). Files are checked
 * in the browser against GET /api/config, and the server checks again. Uploading closes the dialog
 * and the jobs carry on in Jobs; files the server refused stay listed with its reason.
 */
export function UploadDialog({ open, onOpenChange }: UploadDialogProps) {
  const [busy, setBusy] = useState(false);
  const onCloseAutoFocus = useReturnFocus(open);
  return (
    <Dialog.Root open={open} onOpenChange={(next) => !busy && onOpenChange(next)}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-50 bg-foreground/35" />
        <Dialog.Content
          aria-describedby={undefined}
          onCloseAutoFocus={onCloseAutoFocus}
          className="fixed top-1/2 left-1/2 z-50 flex max-h-[calc(100vh-32px)] w-[min(640px,calc(100%-32px))] -translate-x-1/2 -translate-y-1/2 flex-col overflow-y-auto rounded-[14px] bg-card shadow-[0_24px_60px_rgba(21,23,28,0.25)] outline-none"
        >
          {/* Mounted only while open, so every opening starts with an empty form. */}
          <UploadForm busy={busy} setBusy={setBusy} onClose={() => onOpenChange(false)} />
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}

interface UploadFormProps {
  busy: boolean;
  setBusy: (busy: boolean) => void;
  onClose: () => void;
}

function UploadForm({ busy, setBusy, onClose }: UploadFormProps) {
  const queryClient = useQueryClient();
  const navigate = useNavigate();
  const { toast } = useToast();
  const { userId } = useCurrentUser();
  const me = useMe();
  // The server's limits change only on a restart.
  const config = useQuery({ queryKey: queryKeys.config(), queryFn: getConfig, staleTime: Infinity });
  const collections = useQuery({ queryKey: queryKeys.collections(), queryFn: getCollections });

  const privateGroup = `${PRIVATE_PREFIX}${userId}`;
  // Only the uploader's own groups; their private group is the "Only me" box.
  const sharedGroups = (me.data?.groups ?? []).filter((group) => !group.startsWith(PRIVATE_PREFIX));

  const [files, setFiles] = useState<File[]>([]);
  // The server's reason for each file it refused, by fileKey.
  const [refused, setRefused] = useState<Record<string, string>>({});
  const [sending, setSending] = useState<string | null>(null);
  const [collection, setCollection] = useState(DEFAULT_COLLECTION);
  const [docType, setDocType] = useState("");
  const [docDate, setDocDate] = useState("");
  const [access, setAccess] = useState<string[]>([privateGroup]);
  const [dragging, setDragging] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const ids = useId();

  const rows = files.map((file) => {
    const key = fileKey(file);
    const reason = refused[key];
    const check: FileCheck = reason ? { ok: false, reason } : checkFile(file, config.data);
    return { file, key, check };
  });
  const ready = rows.filter((row) => row.check.ok).map((row) => row.file);
  const problem =
    ready.length === 0
      ? null
      : !docType.trim()
        ? "Enter a type to upload."
        : access.length === 0
          ? "Choose who can see them."
          : null;

  function pick(picked: File[]) {
    setFiles((current) => addFiles(current, picked));
  }

  function remove(key: string) {
    setFiles((current) => current.filter((file) => fileKey(file) !== key));
  }

  function toggleGroup(group: string, checked: boolean) {
    setAccess((current) =>
      checked ? [...current.filter((g) => g !== group), group] : current.filter((g) => g !== group),
    );
  }

  function handleDrop(event: DragEvent) {
    event.preventDefault();
    setDragging(false);
    pick(Array.from(event.dataTransfer.files));
  }

  async function submit() {
    if (problem || ready.length === 0 || busy) return;
    setBusy(true);
    const outcomes = await uploadFiles(
      ready,
      {
        collection,
        doc_type: docType.trim(),
        doc_date: docDate,
        // Sorted so the request does not depend on the order the boxes were ticked.
        access_groups: [...access].sort(),
      },
      (index) => setSending(fileKey(ready[index])),
    );
    setSending(null);
    setBusy(false);
    // Not awaited: the lists refetch in the background while the dialog closes.
    void queryClient.invalidateQueries({ queryKey: queryKeys.jobs.all() });
    void queryClient.invalidateQueries({ queryKey: queryKeys.documents.all() });
    void queryClient.invalidateQueries({ queryKey: queryKeys.libraryFacets() });

    const queued = outcomes.filter((outcome) => outcome.kind === "queued");
    if (queued.length > 0) {
      toast({
        title: `Uploading ${plural(queued.length, "file")}`,
        description: "Progress continues in Jobs.",
        action: { label: "Open Jobs", onClick: () => void navigate({ to: "/jobs" }) },
      });
    }
    for (const outcome of outcomes) {
      if (outcome.kind !== "existing") continue;
      toast({
        title: "Already in your library",
        description: `${outcome.file.name} was not uploaded again.`,
        action: {
          label: "Open document",
          onClick: () =>
            void navigate({
              to: "/library/$documentId",
              params: { documentId: outcome.docId },
            }),
        },
      });
    }

    const failed = outcomes.flatMap((outcome) => (outcome.kind === "failed" ? [outcome] : []));
    if (failed.length === 0) {
      onClose();
      return;
    }
    // Keep the dialog open on what the server refused, with its reason; drop what was sent.
    const sent = new Set(outcomes.filter((o) => o.kind !== "failed").map((o) => fileKey(o.file)));
    setRefused((current) => ({
      ...current,
      ...Object.fromEntries(failed.map((outcome) => [fileKey(outcome.file), outcome.message])),
    }));
    setFiles((current) => current.filter((file) => !sent.has(fileKey(file))));
  }

  const refusedCount = rows.filter((row) => refused[row.key]).length;
  const footer = problem
    ? problem
    : ready.length > 0
      ? `${plural(ready.length, "file")} will be uploaded · progress continues in Jobs`
      : refusedCount > 0
        ? `${plural(refusedCount, "file")} could not be uploaded.`
        : "Add files to upload.";

  return (
    <>
      <div className="flex items-start justify-between gap-3 px-[22px] pt-5">
        <Dialog.Title className="text-lg font-semibold">Upload documents</Dialog.Title>
        <Dialog.Close
          aria-label="Close"
          disabled={busy}
          className="-mt-1.5 -mr-2 inline-flex size-9 items-center justify-center rounded-lg hover:bg-muted focus-visible:outline-2 focus-visible:outline-primary"
        >
          <X aria-hidden="true" className="size-4" />
        </Dialog.Close>
      </div>

      <div className="flex flex-col gap-3 px-[22px] py-3.5">
        <div
          onDragOver={(event) => {
            event.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={handleDrop}
          className={`flex flex-col items-center gap-1.5 rounded-xl border-2 border-dashed p-[22px] text-center ${
            dragging ? "border-primary bg-chip" : "border-dropzone-border bg-dropzone-bg"
          }`}
        >
          <Upload aria-hidden="true" className="size-[22px]" />
          <p className="font-semibold">
            Drop files here or{" "}
            <button
              type="button"
              onClick={() => input.current?.click()}
              className="text-primary underline underline-offset-2 focus-visible:outline-2 focus-visible:outline-primary"
            >
              browse
            </button>
          </p>
          {config.data && (
            <p className="text-xs text-muted-foreground">{uploadLimits(config.data)}</p>
          )}
          <input
            ref={input}
            type="file"
            multiple
            aria-label="Choose files"
            tabIndex={-1}
            accept={config.data?.upload_types.join(",")}
            onChange={(event) => {
              pick(Array.from(event.target.files ?? []));
              // Lets the same file be chosen again after it is removed.
              event.target.value = "";
            }}
            className="hidden"
          />
        </div>

        <div className="flex flex-wrap gap-3">
          <div className={`${FIELD} min-w-[150px] flex-1`}>
            <label htmlFor={`${ids}-collection`} className={FIELD_LABEL}>
              Collection
            </label>
            <select
              id={`${ids}-collection`}
              value={collection}
              onChange={(event) => setCollection(event.target.value)}
              className={INPUT}
            >
              {uploadCollections(collections.data).map((id) => (
                <option key={id} value={id}>
                  {id}
                </option>
              ))}
            </select>
          </div>
          <div className={`${FIELD} min-w-[150px] flex-1`}>
            <label htmlFor={`${ids}-type`} className={FIELD_LABEL}>
              Type
            </label>
            <input
              id={`${ids}-type`}
              required
              maxLength={50}
              placeholder="e.g. policy, notes, runbook"
              value={docType}
              onChange={(event) => setDocType(event.target.value)}
              className={INPUT}
            />
          </div>
          <div className={`${FIELD} flex-[0_0_150px]`}>
            <label htmlFor={`${ids}-date`} className={FIELD_LABEL}>
              Date
            </label>
            <input
              id={`${ids}-date`}
              type="date"
              value={docDate}
              onChange={(event) => setDocDate(event.target.value)}
              className={INPUT}
            />
          </div>
        </div>

        <fieldset className={`${FIELD} m-0 border-0 p-0`}>
          <legend className={`${FIELD_LABEL} mb-1.5`}>Who can see them</legend>
          <div className="flex flex-wrap items-center gap-x-4 gap-y-2 text-sm">
            <label className="flex min-h-9 items-center gap-1.5">
              <input
                type="checkbox"
                className={CHECK}
                checked={access.includes(privateGroup)}
                onChange={(event) => toggleGroup(privateGroup, event.target.checked)}
              />
              Only me <span className={CHIP_PRIVATE}>{privateGroup}</span>
            </label>
            {sharedGroups.map((group) => (
              <label key={group} className="flex min-h-9 items-center gap-1.5">
                <input
                  type="checkbox"
                  className={CHECK}
                  checked={access.includes(group)}
                  onChange={(event) => toggleGroup(group, event.target.checked)}
                />
                <span className={CHIP_GROUP}>{group}</span>
              </label>
            ))}
          </div>
        </fieldset>

        {rows.length > 0 && (
          <div className="rounded-xl border bg-card py-1">
            <table className="w-full border-collapse text-sm">
              <caption className="sr-only">Files to upload</caption>
              <tbody>
                {rows.map(({ file, key, check }) => (
                  <tr key={key} className="border-b last:border-b-0">
                    <td className="px-3 py-2 wrap-anywhere">{file.name}</td>
                    <td className="px-3 py-2 text-xs whitespace-nowrap text-muted-foreground">
                      {fileSize(file.size)}
                    </td>
                    <td className="px-3 py-2">
                      {sending === key ? (
                        <span className={BADGE_INFO}>Uploading…</span>
                      ) : check.ok ? (
                        <span className={BADGE_OK}>Ready</span>
                      ) : (
                        <span className={BADGE_ERR}>{check.reason}</span>
                      )}
                    </td>
                    <td className="px-2 py-1 text-right">
                      <button
                        type="button"
                        aria-label={`Remove ${file.name}`}
                        disabled={busy}
                        onClick={() => remove(key)}
                        className="inline-flex size-9 items-center justify-center rounded-lg hover:bg-muted focus-visible:outline-2 focus-visible:outline-primary disabled:opacity-50"
                      >
                        <X aria-hidden="true" className="size-3.5" />
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      <div className="flex flex-wrap items-center justify-end gap-2 px-[22px] pt-3.5 pb-5">
        <p role="status" className="mr-auto text-xs text-muted-foreground">
          {footer}
        </p>
        <Dialog.Close className={BUTTON} disabled={busy}>
          Cancel
        </Dialog.Close>
        <button
          type="button"
          onClick={() => void submit()}
          disabled={busy || ready.length === 0 || problem !== null}
          aria-busy={busy}
          className={`${PRIMARY_BUTTON} disabled:opacity-50`}
        >
          {busy ? "Uploading…" : `Upload ${plural(ready.length, "file")}`}
        </button>
      </div>
    </>
  );
}
