// The route tree, built in code (no Vite plugin, no generated files). Each screen's route lives
// in src/routes/<screen>.tsx and its components in src/screens/<screen>/; this file only
// assembles them. To add a screen: create its route with getParentRoute, then add it below.
import type { QueryClient } from "@tanstack/react-query";
import { createRouter, type RouterHistory } from "@tanstack/react-router";

import { parseSearch, stringifySearch } from "@/lib/searchParams";

import {
  adminIndexRoute,
  adminMetricsRoute,
  adminRoute,
  adminTraceRoute,
} from "./routes/admin";
import { chatRoute } from "./routes/chat";
import { indexRoute } from "./routes/index";
import { jobsRoute } from "./routes/jobs";
import {
  labChunksRoute,
  labCompareRoute,
  labEvalsRoute,
  labIndexesRoute,
  labIndexRoute,
  labLabellingRoute,
  labPromptsRoute,
  labRoute,
} from "./routes/lab";
import { libraryDocumentRoute, libraryRoute } from "./routes/library";
import { rootRoute } from "./routes/root";
import { settingsRoute } from "./routes/settings";
import { ticketsRoute } from "./routes/tickets";

export const routeTree = rootRoute.addChildren([
  indexRoute,
  chatRoute,
  libraryRoute.addChildren([libraryDocumentRoute]),
  jobsRoute,
  ticketsRoute,
  labRoute.addChildren([
    labIndexRoute,
    labIndexesRoute,
    labCompareRoute,
    labChunksRoute,
    labEvalsRoute,
    labLabellingRoute,
    labPromptsRoute,
  ]),
  adminRoute.addChildren([adminIndexRoute, adminMetricsRoute, adminTraceRoute]),
  settingsRoute,
]);

interface AppRouterOptions {
  queryClient: QueryClient;
  /** Tests pass createMemoryHistory; the app uses the browser's. */
  history?: RouterHistory;
}

export function createAppRouter({ queryClient, history }: AppRouterOptions) {
  return createRouter({
    routeTree,
    context: { queryClient },
    history,
    parseSearch,
    stringifySearch,
    defaultPreload: "intent",
    scrollRestoration: true,
  });
}

declare module "@tanstack/react-router" {
  interface Register {
    router: ReturnType<typeof createAppRouter>;
  }
}
