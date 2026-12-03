import { useQuery } from "@tanstack/react-query";
import { Link } from "@tanstack/react-router";

import { getHealth } from "@/api/client";
import { queryKeys } from "@/api/queryKeys";
import type { Job, JobStatus } from "@/api/types";
import { plural } from "@/lib/format";

const LABEL = "text-[11px] font-semibold tracking-[0.06em] text-muted-foreground uppercase";
const BADGE = "inline-flex items-center rounded-md px-2 py-0.5 text-xs font-semibold whitespace-nowrap";

const STATUS: Record<JobStatus, { label: string; tone: string }> = {
  queued: { label: "Queued", tone: "bg-secondary text-secondary-foreground" },
  parsing: { label: "Parsing", tone: "bg-chip text-primary" },
  embedding: { label: "Embedding", tone: "bg-chip text-primary" },
  indexed: { label: "Indexed", tone: "bg-success-bg text-success-fg" },
  failed: { label: "Failed", tone: "border border-error-border bg-error-bg text-error-fg" },
  dead: { label: "Dead", tone: "border border-error-border bg-error-bg text-error-fg" },
  cancelled: { label: "Cancelled", tone: "bg-secondary text-secondary-foreground" },
};

/** "2026-11-02 10:14" in the viewer's time zone. */
export function dateTime(iso: string): string {
  const date = new Date(iso);
  const pad = (value: number) => String(value).padStart(2, "0");
  return (
    `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())} ` +
    `${pad(date.getHours())}:${pad(date.getMinutes())}`
  );
}

/** The chunk indexes that hold the document, the active one marked. */
export function DocumentIndexes({ indexes }: { indexes: string[] }) {
  const health = useQuery({ queryKey: queryKeys.health(), queryFn: getHealth });
  const active = health.data?.active_index;
  return (
    <section className="flex flex-col gap-2" aria-labelledby="drawer-indexes">
      <h3 id="drawer-indexes" className={LABEL}>
        In indexes
      </h3>
      {indexes.length === 0 ? (
        <p className="m-0 text-[13px] text-muted-foreground">Not in any index yet.</p>
      ) : (
        <ul className="m-0 flex list-none flex-col rounded-xl border bg-card p-0">
          {indexes.map((name) => (
            <li
              key={name}
              className="flex items-center justify-between gap-3 border-b px-3 py-2.5 font-mono text-[13px] last:border-b-0"
            >
              {name}
              {name === active && (
                <span className={`${BADGE} bg-success-bg font-sans text-success-fg`}>active</span>
              )}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

/** The newest ingestion job: its status, when, and why it failed. */
export function LastJob({ job }: { job: Job | undefined }) {
  return (
    <section className="flex flex-col gap-2" aria-labelledby="drawer-last-job">
      <h3 id="drawer-last-job" className={LABEL}>
        Last job
      </h3>
      {job ? (
        <>
          <div className="flex flex-wrap items-center gap-2 text-[13px]">
            <span className={`${BADGE} ${STATUS[job.status].tone}`}>
              {STATUS[job.status].label}
              {job.status === "embedding" ? ` ${job.progress}%` : ""}
            </span>
            <span className="text-muted-foreground">
              {job.kind} · {dateTime(job.updated_at)} · {plural(job.attempts, "attempt")}
              {job.chunks !== null ? ` · ${plural(job.chunks, "chunk")}` : ""}
            </span>
          </div>
          {job.error && (
            <p className="m-0 rounded-lg border border-error-border bg-error-bg px-3.5 py-3 text-[13px] text-error-fg">
              {job.error}
            </p>
          )}
          <Link to="/jobs" className="self-start text-[13px] text-primary underline">
            Open Jobs
          </Link>
        </>
      ) : (
        <p className="m-0 text-[13px] text-muted-foreground">
          No ingestion job recorded.
        </p>
      )}
    </section>
  );
}
