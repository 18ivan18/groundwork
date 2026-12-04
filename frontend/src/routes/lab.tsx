import { createRoute, redirect, type SearchSchemaInput } from "@tanstack/react-router";

import { AdminOnly } from "@/app/AdminOnly";
import { ScreenPlaceholder } from "@/components/ScreenPlaceholder";
import { ChunksPage } from "@/screens/lab/ChunksPage";
import { ComparePage } from "@/screens/lab/ComparePage";
import { IndexesPage } from "@/screens/lab/IndexesPage";

import {
  parseChunksSearch,
  parseCompareSearch,
  type ChunksSearch,
  type CompareSearch,
} from "./labSearch";
import { rootRoute } from "./root";

/** Lab pages: admins only. Anyone else gets the same "not found" as an unknown URL. */
export const labRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/lab",
  component: AdminOnly,
});

export const labIndexRoute = createRoute({
  getParentRoute: () => labRoute,
  path: "/",
  beforeLoad: () => {
    throw redirect({ to: "/lab/indexes", replace: true });
  },
});

function labPage<TPath extends string>(path: TPath, title: string, milestone: string, description: string) {
  return createRoute({
    getParentRoute: () => labRoute,
    path,
    component: () => (
      <ScreenPlaceholder title={title} milestone={milestone} description={description} />
    ),
  });
}

export const labIndexesRoute = createRoute({
  getParentRoute: () => labRoute,
  path: "indexes",
  component: IndexesPage,
});

export const labCompareRoute = createRoute({
  getParentRoute: () => labRoute,
  path: "compare",
  validateSearch: (raw: CompareSearch & SearchSchemaInput) => parseCompareSearch(raw),
  component: ComparePage,
});

export const labChunksRoute = createRoute({
  getParentRoute: () => labRoute,
  path: "chunks",
  validateSearch: (raw: ChunksSearch & SearchSchemaInput) => parseChunksSearch(raw),
  component: ChunksPage,
});
export const labEvalsRoute = labPage(
  "evals",
  "Evaluations",
  "M7",
  "Runs by index, prompt and model; failures with labels.",
);
export const labLabellingRoute = labPage(
  "labelling",
  "Labelling",
  "M7",
  "Keyboard-first claim labelling for judge calibration.",
);
export const labPromptsRoute = labPage(
  "prompts",
  "Prompts",
  "M7",
  "Versions, diff and eval scores per version.",
);
