import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef } from "react";

import { listJobs } from "@/api/client";
import { queryKeys } from "@/api/queryKeys";
import type { JobListParams } from "@/api/types";

import { isActiveJob } from "./libraryRows";

/** Every status: the library also needs to see a job finish, to refresh the documents. */
const JOB_PARAMS: JobListParams = { limit: 100 };
const POLL_MS = 2000;

/**
 * The user's jobs (everyone's for an admin), polled every 2 s while any is still working. When a
 * job that was working is done, the documents, facets and counts are refetched so its document
 * replaces its job row.
 */
export function useLibraryJobs() {
  const queryClient = useQueryClient();
  const query = useQuery({
    queryKey: queryKeys.jobs.list(JOB_PARAMS),
    queryFn: () => listJobs(JOB_PARAMS),
    refetchInterval: (current) => (current.state.data?.some(isActiveJob) ? POLL_MS : false),
  });

  const active = useRef<Set<string> | null>(null);
  useEffect(() => {
    if (!query.data) return;
    const now = new Set(query.data.filter(isActiveJob).map((job) => job.job_id));
    const before = active.current;
    active.current = now;
    if (!before) return;
    const finished = query.data.some((job) => before.has(job.job_id) && job.status === "indexed");
    if (finished) {
      void queryClient.invalidateQueries({ queryKey: queryKeys.documents.all() });
      void queryClient.invalidateQueries({ queryKey: queryKeys.libraryFacets() });
      void queryClient.invalidateQueries({ queryKey: queryKeys.health() });
    }
  }, [query.data, queryClient]);

  return query;
}
