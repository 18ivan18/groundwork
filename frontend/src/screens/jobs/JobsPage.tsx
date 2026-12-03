import { getRouteApi } from "@tanstack/react-router";

import { PageHeader } from "@/components/PageHeader";
import { CARD } from "@/components/states";

const route = getRouteApi("/jobs");

/** Placeholder: the jobs screen (07-jobs.html) is built on top of this in M3b. */
export function JobsPage() {
  const search = route.useSearch();
  return (
    <>
      <PageHeader title="Jobs" description="Ingestion jobs: progress, retries and failures." />
      <div className={`${CARD} p-5 text-muted-foreground`}>
        The jobs table is being built.{" "}
        <span className="font-mono text-xs">{JSON.stringify(search)}</span>
      </div>
    </>
  );
}
