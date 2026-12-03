import { getRouteApi, Link } from "@tanstack/react-router";
import { Check, Clock, RefreshCw, X } from "lucide-react";
import type { ReactNode } from "react";

import type { Job } from "@/api/types";
import { useIsAdmin } from "@/app/user";
import { PageHeader } from "@/components/PageHeader";
import {
  BUTTON,
  CARD,
  EmptyState,
  ErrorBanner,
  NoMatch,
  TableSkeleton,
} from "@/components/states";
import { plural } from "@/lib/format";

import {
  cancelState,
  errorReason,
  isActive,
  matchesStatuses,
  retryState,
  sameStatuses,
  shortId,
  startedLabel,
  STATUS_TABS,
  statusLabel,
  type Tone,
} from "./jobs";
import { useJobActions, useJobList } from "./useJobs";

const route = getRouteApi("/jobs");

const TONES: Record<Tone, string> = {
  ok: "bg-success-bg text-success-fg",
  warn: "bg-warning-bg text-warning-fg",
  err: "border border-error-border bg-error-bg text-error-fg",
  info: "bg-chip text-primary",
  neutral: "bg-secondary text-secondary-foreground",
};

function Badge({ tone, children }: { tone: Tone; children: ReactNode }) {
  return (
    <span
      className={`inline-flex items-center gap-[5px] rounded-md px-2 py-0.5 text-xs font-semibold whitespace-nowrap ${TONES[tone]}`}
    >
      {children}
    </span>
  );
}

const SMALL_BUTTON = `${BUTTON} min-h-[30px] px-2.5 text-[13px] disabled:cursor-not-allowed disabled:opacity-60 disabled:hover:bg-card`;
const TH =
  "border-b bg-card px-3 py-2.5 text-left text-[11px] font-semibold tracking-[0.05em] whitespace-nowrap text-muted-foreground uppercase";
const TD = "border-b px-3 py-2.5 align-middle group-last:border-b-0";

function StatusTabs({ jobs }: { jobs: Job[] | undefined }) {
  const { status } = route.useSearch();
  return (
    <nav aria-label="Job status" className="flex gap-1 border-b">
      {STATUS_TABS.map((tab) => {
        const current = sameStatuses(status, tab.statuses);
        const count = jobs?.filter((job) => matchesStatuses(job, tab.statuses)).length;
        return (
          <Link
            key={tab.label}
            to="/jobs"
            search={{ status: tab.statuses }}
            aria-current={current ? "page" : undefined}
            // The router would mark every tab active: they share the path and differ in search.
            activeOptions={{ exact: true, includeSearch: true }}
            className={`-mb-px border-b-2 px-3 py-2 font-medium no-underline ${
              current
                ? "border-primary text-primary"
                : "border-transparent text-muted-foreground hover:text-foreground"
            }`}
          >
            {tab.label}
            {tab.counted && count !== undefined && ` · ${count}`}
          </Link>
        );
      })}
    </nav>
  );
}

function StatusCell({ job }: { job: Job }) {
  const { label, tone } = statusLabel(job);
  const reason = errorReason(job);
  const failed = job.status === "failed" || job.status === "dead";
  return (
    <div className="flex flex-col items-start gap-1">
      <Badge tone={tone}>
        {job.status === "indexed" && <Check className="size-3.5" aria-hidden="true" />}
        {failed && <X className="size-3.5" aria-hidden="true" />}
        {label}
      </Badge>
      {reason && <span className="max-w-[320px] text-xs text-error-fg">{reason}</span>}
    </div>
  );
}

function ProgressCell({ job }: { job: Job }) {
  if (isActive(job)) {
    return (
      <div className="flex items-center gap-2">
        {/* Not ui/progress: its Root is never given the value, so it reads as indeterminate. */}
        <div
          role="progressbar"
          aria-label={`Progress of ${job.filename ?? shortId(job.job_id)}`}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={job.progress}
          className="h-1.5 w-[120px] min-w-20 overflow-hidden rounded-full bg-secondary"
        >
          <div className="h-full rounded-full bg-primary" style={{ width: `${job.progress}%` }} />
        </div>
        <span className="font-mono text-xs">{job.progress}%</span>
      </div>
    );
  }
  if (job.status === "indexed" && job.chunks !== null) {
    return <span className="text-xs text-muted-foreground">{plural(job.chunks, "chunk")}</span>;
  }
  return <span className="text-muted-foreground">—</span>;
}

function Actions({ job }: { job: Job }) {
  const { retry, cancel } = useJobActions();
  const retryable = retryState(job);
  const cancellable = cancelState(job);
  const name = job.filename ?? shortId(job.job_id);
  const retrying = retry.isPending && retry.variables.job_id === job.job_id;
  const cancelling = cancel.isPending && cancel.variables.job_id === job.job_id;

  return (
    <div className="flex justify-end gap-2">
      {retryable.show && (
        <button
          type="button"
          className={SMALL_BUTTON}
          disabled={retryable.disabledReason !== null || retrying}
          title={retryable.disabledReason ?? undefined}
          aria-label={`Retry ${name}`}
          aria-description={retryable.disabledReason ?? undefined}
          onClick={() => retry.mutate(job)}
        >
          Retry
        </button>
      )}
      {cancellable.show &&
        (cancellable.pending ? (
          <button type="button" className={SMALL_BUTTON} disabled aria-label={`Cancelling ${name}`}>
            Cancelling…
          </button>
        ) : (
          <button
            type="button"
            className={SMALL_BUTTON}
            disabled={cancelling}
            aria-label={`Cancel ${name}`}
            onClick={() => cancel.mutate(job)}
          >
            Cancel
          </button>
        ))}
    </div>
  );
}

function JobRow({ job, showOwner, now }: { job: Job; showOwner: boolean; now: Date }) {
  return (
    <tr className="group">
      <td className={`${TD} font-mono text-xs`} title={job.job_id}>
        {shortId(job.job_id)}
      </td>
      <td className={TD}>{job.kind}</td>
      <td className={TD}>
        {job.doc_id ? (
          <Link
            to="/library/$documentId"
            params={{ documentId: job.doc_id }}
            className="text-primary underline-offset-2 hover:underline"
          >
            {job.filename ?? job.doc_id}
          </Link>
        ) : (
          (job.filename ?? <span className="text-muted-foreground">—</span>)
        )}
      </td>
      <td className={TD}>
        <StatusCell job={job} />
      </td>
      <td className={TD}>
        <ProgressCell job={job} />
      </td>
      <td className={`${TD} text-right font-mono whitespace-nowrap tabular-nums`}>
        {job.attempts} / {job.max_attempts}
      </td>
      <td className={`${TD} text-xs whitespace-nowrap text-muted-foreground`}>
        <time dateTime={job.created_at}>{startedLabel(job.created_at, now)}</time>
      </td>
      {showOwner && <td className={TD}>{job.owner_id ?? "—"}</td>}
      <td className={TD}>
        <Actions job={job} />
      </td>
    </tr>
  );
}

function JobsTable({ jobs, showOwner }: { jobs: Job[]; showOwner: boolean }) {
  const now = new Date();
  return (
    <div className={`${CARD} overflow-x-auto`}>
      <table className="w-full border-collapse text-[13.5px]">
        <thead>
          <tr>
            <th className={TH}>Job</th>
            <th className={TH}>Kind</th>
            <th className={TH}>Document</th>
            <th className={TH}>Status</th>
            <th className={TH}>Progress</th>
            <th className={`${TH} text-right`}>Attempts</th>
            <th className={TH}>Started</th>
            {showOwner && <th className={TH}>Started by</th>}
            <th className={TH}>
              <span className="sr-only">Actions</span>
            </th>
          </tr>
        </thead>
        <tbody>
          {jobs.map((job) => (
            <JobRow key={job.job_id} job={job} showOwner={showOwner} now={now} />
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** The user's ingestion jobs, everyone's for an admin (docs/design/07-jobs.html). */
export function JobsPage() {
  const { status } = route.useSearch();
  const navigate = route.useNavigate();
  const showOwner = useIsAdmin() === true;
  const jobs = useJobList();
  const live = jobs.data?.some(isActive) ?? false;
  const shown = jobs.data?.filter((job) => matchesStatuses(job, status)) ?? [];

  let body: ReactNode;
  if (jobs.isPending) {
    body = <TableSkeleton columns={8} label="Loading jobs" />;
  } else if (jobs.isError) {
    body = <ErrorBanner error={jobs.error} onRetry={() => void jobs.refetch()} />;
  } else if (jobs.data.length === 0) {
    body = (
      <EmptyState
        icon={<Clock />}
        title="No jobs yet"
        description="When you upload documents, their indexing shows here."
        action={
          <Link to="/library" className={BUTTON}>
            Go to the library
          </Link>
        }
      />
    );
  } else if (shown.length === 0) {
    body = (
      <NoMatch
        message="No jobs with this status."
        onClearFilters={() => void navigate({ search: { status: [] } })}
      />
    );
  } else {
    body = <JobsTable jobs={shown} showOwner={showOwner} />;
  }

  return (
    <>
      <PageHeader
        title="Jobs"
        description={`${showOwner ? "Everyone's" : "Your"} indexing work. Refreshes every 2 seconds while a job is active.`}
        actions={
          live && (
            <Badge tone="info">
              <RefreshCw className="size-3.5" aria-hidden="true" />
              Live
            </Badge>
          )
        }
      />
      <StatusTabs jobs={jobs.data} />
      {body}
    </>
  );
}
