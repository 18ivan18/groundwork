import { createRoute } from "@tanstack/react-router";

import { TicketsPage } from "@/screens/tickets/TicketsPage";

import { rootRoute } from "./root";

export const ticketsRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/tickets",
  component: TicketsPage,
});
