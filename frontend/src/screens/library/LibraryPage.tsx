import { getRouteApi, Outlet } from "@tanstack/react-router";

import { PageHeader } from "@/components/PageHeader";
import { CARD } from "@/components/states";

// Read the route's typed search params through getRouteApi, not by importing the route, so the
// route file can import this component without a cycle.
const route = getRouteApi("/library");

/** Placeholder: the library screen (03-library.html) is built on top of this in M3b. */
export function LibraryPage() {
  const search = route.useSearch();
  return (
    <>
      <PageHeader title="Library" description="Documents you can see." />
      <div className={`${CARD} p-5 text-muted-foreground`}>
        The library table is being built.{" "}
        <span className="font-mono text-xs">{JSON.stringify(search)}</span>
      </div>
      {/* The document drawer, at /library/$documentId. */}
      <Outlet />
    </>
  );
}
