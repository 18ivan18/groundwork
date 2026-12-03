import { createRoute, redirect } from "@tanstack/react-router";

import { AdminOnly } from "@/app/AdminOnly";
import { ScreenPlaceholder } from "@/components/ScreenPlaceholder";

import { rootRoute } from "./root";

/** Admin pages: admins only. Anyone else gets the same "not found" as an unknown URL. */
export const adminRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/admin",
  component: AdminOnly,
});

export const adminIndexRoute = createRoute({
  getParentRoute: () => adminRoute,
  path: "/",
  beforeLoad: () => {
    throw redirect({ to: "/admin/metrics", replace: true });
  },
});

export const adminMetricsRoute = createRoute({
  getParentRoute: () => adminRoute,
  path: "metrics",
  component: () => (
    <ScreenPlaceholder
      title="Metrics"
      milestone="M10"
      description="Latency, cost, cache and refusals from traces."
    />
  ),
});

export const adminTraceRoute = createRoute({
  getParentRoute: () => adminRoute,
  path: "trace",
  component: () => (
    <ScreenPlaceholder
      title="Why this answer"
      milestone="M10"
      description="A span waterfall with tokens and cost."
    />
  ),
});
