import { createRoute } from "@tanstack/react-router";

import { ScreenPlaceholder } from "@/components/ScreenPlaceholder";

import { rootRoute } from "./root";

export const ticketsRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/tickets",
  component: () => (
    <ScreenPlaceholder
      title="Tickets"
      milestone="M9"
      description="Drafts awaiting approval, created and rejected tickets."
    />
  ),
});
