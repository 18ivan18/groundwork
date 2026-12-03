// What the Jobs screen and the nav count know about a job, from its status
// (backend/src/groundwork/ingestion/jobs.py): which states are active, what each is called, and
// which actions the API accepts for it.
import type { Job, JobStatus } from "@/api/types";

/** Waiting for a worker (a first run or a retry after a failed attempt) or running. */
export const ACTIVE_STATUSES = ["queued", "parsing", "embedding"] as const satisfies JobStatus[];

/** Polling interval while a job is active, in milliseconds. */
export const POLL_MS = 2000;

export function isActive(job: Job): boolean {
  return (ACTIVE_STATUSES as readonly JobStatus[]).includes(job.status);
}

/** Queued again after a failed attempt: the worker sets the error and re-queues it with backoff. */
export function isRetrying(job: Job): boolean {
  return job.status === "queued" && job.attempts > 0 && job.error !== null;
}

export type Tone = "ok" | "warn" | "err" | "info" | "neutral";

export function statusLabel(job: Job): { label: string; tone: Tone } {
  if (isRetrying(job)) return { label: "Retrying", tone: "warn" };
  switch (job.status) {
    case "queued":
      return { label: "Queued", tone: "neutral" };
    case "parsing":
      return { label: "Parsing", tone: "info" };
    case "embedding":
      return { label: "Embedding", tone: "info" };
    case "indexed":
      return { label: "Indexed", tone: "ok" };
    case "failed":
      return { label: "Failed", tone: "err" };
    case "dead":
      return { label: "Dead", tone: "err" };
    case "cancelled":
      return { label: "Cancelled", tone: "neutral" };
  }
}

/** The reason shown under the status: only for jobs that failed, or failed an attempt. */
export function errorReason(job: Job): string | null {
  if (job.status === "failed" || job.status === "dead" || isRetrying(job)) return job.error;
  return null;
}

/**
 * Whether Retry is offered. The API retries failed and dead jobs, but only `dead` (attempts
 * used up on errors that may pass) can be helped by it: the worker marks a job `failed` only
 * for a permanent failure (no text in the file, the file gone), which a retry repeats.
 */
export type RetryState = { show: false } | { show: true; disabledReason: string | null };

export const PERMANENT_FAILURE = "Retrying won't help: this failure is permanent.";

export function retryState(job: Job): RetryState {
  if (job.status === "dead") return { show: true, disabledReason: null };
  if (job.status === "failed") return { show: true, disabledReason: PERMANENT_FAILURE };
  return { show: false };
}

/** Cancel is offered for queued and running jobs; a running one takes a moment to stop. */
export type CancelState = { show: false } | { show: true; pending: boolean };

export function cancelState(job: Job): CancelState {
  if (!isActive(job)) return { show: false };
  return { show: true, pending: job.cancel_requested };
}

/** The first characters of the id, as in the mockup: "a3f9…". */
export function shortId(jobId: string): string {
  return jobId.length > 4 ? `${jobId.slice(0, 4)}…` : jobId;
}

/** "14:21" for today, "Nov 10" for another day, in the browser's time zone. */
export function startedLabel(iso: string, now = new Date()): string {
  const date = new Date(iso);
  if (date.toDateString() === now.toDateString()) {
    return date.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" });
  }
  return date.toLocaleDateString("en-US", { month: "short", day: "numeric" });
}

export interface StatusTab {
  label: string;
  /** The `status` search param; empty for All. */
  statuses: JobStatus[];
  /** Show the number of matching jobs after the label. */
  counted: boolean;
}

export const STATUS_TABS: StatusTab[] = [
  { label: "All", statuses: [], counted: false },
  { label: "Active", statuses: [...ACTIVE_STATUSES], counted: true },
  { label: "Failed", statuses: ["failed"], counted: true },
  { label: "Dead", statuses: ["dead"], counted: true },
];

export function matchesStatuses(job: Job, statuses: readonly JobStatus[]): boolean {
  return statuses.length === 0 || statuses.includes(job.status);
}

export function sameStatuses(a: readonly JobStatus[], b: readonly JobStatus[]): boolean {
  return a.length === b.length && a.every((status) => b.includes(status));
}
