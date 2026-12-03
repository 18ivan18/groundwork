import type { QueryClient } from "@tanstack/react-query";
import { createRootRouteWithContext, Outlet } from "@tanstack/react-router";

import { UserBoundary } from "@/app/user";
import { AppShell } from "@/components/shell/AppShell";
import { NotFound } from "@/components/states";

export interface RouterContext {
  queryClient: QueryClient;
}

function RootLayout() {
  return (
    // Everything below remounts when the user changes, so no screen keeps the last user's data.
    <UserBoundary>
      <AppShell>
        <Outlet />
      </AppShell>
    </UserBoundary>
  );
}

export const rootRoute = createRootRouteWithContext<RouterContext>()({
  component: RootLayout,
  // Any URL that matches no route.
  notFoundComponent: () => <NotFound />,
});
