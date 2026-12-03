// The jobs queries and mutations. Both lists poll every 2 seconds while they hold an active job
// and stop when none is; mutations refresh every jobs and documents query.
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef } from "react";

import { cancelJob, listJobs, retryJob } from "@/api/client";
import { queryKeys } from "@/api/queryKeys";
import type { Job, JobListParams } from "@/api/types";
import { useToast } from "@/components/toast/ToastProvider";

import { ACTIVE_STATUSES, isActive, POLL_MS } from "./jobs";

/**
 * The newest 100 jobs, every status; the screen filters them by tab. The same key as the
 * library's job rows (screens/library/table/useLibraryJobs.ts), so the two share one cache entry.
 */
const LIST_PARAMS: JobListParams = { limit: 100 };
const ACTIVE_PARAMS: JobListParams = { status: [...ACTIVE_STATUSES] };

/** The user's jobs (everyone's for an admin), newest first. */
export function useJobList() {
  return useQuery({
    queryKey: queryKeys.jobs.list(LIST_PARAMS),
    queryFn: () => listJobs(LIST_PARAMS),
    refetchInterval: (query) => (query.state.data?.some(isActive) ? POLL_MS : false),
  });
}

/**
 * The active jobs, for the nav count. When a job leaves this list it has finished, so the
 * documents are refreshed: an indexed upload appears in the library without a reload.
 */
export function useActiveJobs() {
  const queryClient = useQueryClient();
  const query = useQuery({
    queryKey: queryKeys.jobs.list(ACTIVE_PARAMS),
    queryFn: () => listJobs(ACTIVE_PARAMS),
    refetchInterval: (current) => (current.state.data?.length ? POLL_MS : false),
  });

  const previous = useRef<Set<string>>(new Set());
  useEffect(() => {
    if (!query.data) return;
    const now = new Set(query.data.map((job) => job.job_id));
    const finished = [...previous.current].some((jobId) => !now.has(jobId));
    previous.current = now;
    if (finished) void queryClient.invalidateQueries({ queryKey: queryKeys.documents.all() });
  }, [query.data, queryClient]);

  return query;
}

function jobName(job: Job): string {
  return job.filename ?? `Job ${job.job_id.slice(0, 8)}`;
}

/** Retry and cancel, each with a toast; server errors toast the server's message. */
export function useJobActions() {
  const queryClient = useQueryClient();
  const { toast } = useToast();

  const refresh = () =>
    Promise.all([
      queryClient.invalidateQueries({ queryKey: queryKeys.jobs.all() }),
      queryClient.invalidateQueries({ queryKey: queryKeys.documents.all() }),
    ]);

  const retry = useMutation({
    mutationFn: (job: Job) => retryJob(job.job_id),
    onSuccess: (_result, job) => toast({ title: "Job queued again", description: jobName(job) }),
    onError: (error, job) =>
      toast({ title: `Could not retry ${jobName(job)}`, description: error.message, variant: "error" }),
    onSettled: refresh,
  });

  const cancel = useMutation({
    mutationFn: (job: Job) => cancelJob(job.job_id),
    onSuccess: (result, job) =>
      toast(
        result.status === "cancelled"
          ? { title: "Job cancelled", description: jobName(job) }
          : { title: "Cancelling…", description: `${jobName(job)} stops before its next batch.` },
      ),
    onError: (error, job) =>
      toast({ title: `Could not cancel ${jobName(job)}`, description: error.message, variant: "error" }),
    onSettled: refresh,
  });

  return { retry, cancel };
}
