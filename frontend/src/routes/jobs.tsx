import { createRoute, stripSearchParams, type SearchSchemaInput } from "@tanstack/react-router";

import { JobsPage } from "@/screens/jobs/JobsPage";

import { JOBS_SEARCH_DEFAULTS, parseJobsSearch, type JobsSearch } from "./jobsSearch";
import { rootRoute } from "./root";

export const jobsRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/jobs",
  validateSearch: (raw: Partial<JobsSearch> & SearchSchemaInput) => parseJobsSearch(raw),
  search: { middlewares: [stripSearchParams(JOBS_SEARCH_DEFAULTS)] },
  component: JobsPage,
});
