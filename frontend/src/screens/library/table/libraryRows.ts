// What the library table shows besides the documents themselves: the user's uploads still being
// indexed or that failed (from their jobs), and what the bulk bar says about a selection.
import type { Job, JobStatus, LibraryDocument, User } from "@/api/types";
import type { LibrarySearch } from "@/routes/librarySearch";
import { canDelete } from "@/screens/library/delete/permissions";

/** A job still working on its file. */
export const ACTIVE_JOB_STATUSES: readonly JobStatus[] = ["queued", "parsing", "embedding"];
/** A job that gave up: shown as "Failed". */
export const FAILED_JOB_STATUSES: readonly JobStatus[] = ["failed", "dead"];

export function isActiveJob(job: Pick<Job, "status">): boolean {
  return ACTIVE_JOB_STATUSES.includes(job.status);
}

export function isFailedJob(job: Pick<Job, "status">): boolean {
  return FAILED_JOB_STATUSES.includes(job.status);
}

/** Whether the view lists stored documents (status "indexed", or no status filter). */
export function showsDocuments(search: Pick<LibrarySearch, "status">): boolean {
  return search.status.length === 0 || search.status.includes("indexed");
}

/**
 * The jobs shown as rows: uploads in progress or failed that have no stored document yet (a job
 * with a `doc_id` is already listed as its document). Jobs carry no collection, type or access
 * groups, so any of those filters hides them; the search text matches the file name.
 */
export function jobRows(jobs: Job[], search: LibrarySearch, userId: string): Job[] {
  const wantsActive = search.status.length === 0 || search.status.includes("in_progress");
  const wantsFailed = search.status.length === 0 || search.status.includes("failed");
  if (!wantsActive && !wantsFailed) return [];
  if (search.collection.length + search.type.length + search.access.length > 0) return [];
  const text = search.q.trim().toLowerCase();
  return jobs.filter(
    (job) =>
      job.doc_id === null &&
      job.filename !== null &&
      ((wantsActive && isActiveJob(job)) || (wantsFailed && isFailedJob(job))) &&
      (search.owner !== "me" || job.owner_id === userId) &&
      (!text || job.filename.toLowerCase().includes(text)),
  );
}

/** "Embedding 62%", "Queued" or "Failed". */
export function jobStatusLabel(job: Pick<Job, "status" | "progress">): string {
  if (isFailedJob(job)) return "Failed";
  if (job.status === "queued") return "Queued";
  const verb = job.status === "parsing" ? "Parsing" : "Embedding";
  return `${verb} ${Math.round(job.progress)}%`;
}

function names(values: string[]): string {
  if (values.length <= 1) return values.join("");
  return `${values.slice(0, -1).join(", ")} and ${values.at(-1)}`;
}

export interface Deletable {
  /** The selected documents this user may delete. */
  deletable: LibraryDocument[];
  /** One sentence for the bulk bar, such as "You can delete 1 of them; the other belongs to hana." */
  message: string;
}

/**
 * Which selected documents the user may delete, and why not the rest: another user owns them,
 * or they are corpus documents, which nobody deletes through the library (D30). Only rows the
 * user can already see are named, so this says nothing about other documents (rule 8).
 */
export function deletableSelection(
  selected: LibraryDocument[],
  user: Pick<User, "user_id" | "groups"> | null | undefined,
): Deletable {
  const deletable = selected.filter((document) => canDelete(document, user));
  const rest = selected.filter((document) => !canDelete(document, user));
  const total = selected.length;

  if (rest.length === 0) {
    return {
      deletable,
      message: total === 1 ? "You can delete it." : "You can delete all of them.",
    };
  }

  const owners = [
    ...new Set(rest.flatMap((document) => (document.owner_id === null ? [] : [document.owner_id]))),
  ].sort();
  const corpus = rest.some((document) => document.owner_id === null);
  const many = rest.length > 1;

  let why: string;
  if (owners.length > 0 && corpus) why = `belong to ${names(owners)} or come from a corpus`;
  else if (owners.length > 0) why = `${many ? "belong" : "belongs"} to ${names(owners)}`;
  else why = many ? "come from a corpus" : "comes from a corpus";

  let message: string;
  if (deletable.length === 0) {
    message =
      total === 1
        ? `You can't delete it; it ${why}.`
        : `You can't delete any of them; they ${why}.`;
  } else {
    message = `You can delete ${deletable.length} of them; the other${many ? "s" : ""} ${why}.`;
  }
  return { deletable, message };
}
