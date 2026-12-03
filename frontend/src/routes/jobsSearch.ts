// The Jobs screen's status filter, in the URL: `/jobs?status=failed&status=dead`.
import { z } from "zod";

import { JobStatusSchema } from "@/api/schemas";
import { searchList } from "@/lib/searchParams";

export const jobsSearchSchema = z.object({
  status: searchList(JobStatusSchema),
});

export type JobsSearch = z.output<typeof jobsSearchSchema>;

export const JOBS_SEARCH_DEFAULTS = { status: [] } satisfies Partial<JobsSearch>;

export function parseJobsSearch(raw: unknown): JobsSearch {
  return jobsSearchSchema.parse(raw ?? {});
}
