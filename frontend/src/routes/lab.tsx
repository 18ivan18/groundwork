import { createRoute, redirect, type SearchSchemaInput } from "@tanstack/react-router";

import { AdminOnly } from "@/app/AdminOnly";
import { ChunksPage } from "@/screens/lab/ChunksPage";
import { ComparePage } from "@/screens/lab/ComparePage";
import { EvalsPage } from "@/screens/lab/EvalsPage";
import { IndexesPage } from "@/screens/lab/IndexesPage";
import { LabellingPage } from "@/screens/lab/LabellingPage";
import { PromptsPage } from "@/screens/lab/PromptsPage";

import {
  parseChunksSearch,
  parseCompareSearch,
  parseEvalsSearch,
  parseLabellingSearch,
  parsePromptsSearch,
  type ChunksSearch,
  type CompareSearch,
  type EvalsSearch,
  type LabellingSearch,
  type PromptsSearch,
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

export const labEvalsRoute = createRoute({
  getParentRoute: () => labRoute,
  path: "evals",
  validateSearch: (raw: EvalsSearch & SearchSchemaInput) => parseEvalsSearch(raw),
  component: EvalsPage,
});

export const labLabellingRoute = createRoute({
  getParentRoute: () => labRoute,
  path: "labelling",
  validateSearch: (raw: LabellingSearch & SearchSchemaInput) => parseLabellingSearch(raw),
  component: LabellingPage,
});

export const labPromptsRoute = createRoute({
  getParentRoute: () => labRoute,
  path: "prompts",
  validateSearch: (raw: PromptsSearch & SearchSchemaInput) => parsePromptsSearch(raw),
  component: PromptsPage,
});
