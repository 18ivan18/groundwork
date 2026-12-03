import { createRoute, redirect } from "@tanstack/react-router";

import { AdminOnly } from "@/app/AdminOnly";
import { ScreenPlaceholder } from "@/components/ScreenPlaceholder";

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

export const labIndexesRoute = labPage(
  "indexes",
  "Indexes",
  "M6",
  "Strategies side by side, build cost, the active alias and a new index form.",
);
export const labCompareRoute = labPage(
  "compare",
  "Compare",
  "M6",
  "One question, two indexes, rank moves and evidence hits.",
);
export const labChunksRoute = labPage(
  "chunks",
  "Chunk viewer",
  "M6",
  "Window versus semantic chunks, with LLM context.",
);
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
