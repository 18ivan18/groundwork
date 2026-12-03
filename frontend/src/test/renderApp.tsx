import { QueryClient } from "@tanstack/react-query";
import { createMemoryHistory, RouterProvider } from "@tanstack/react-router";
import { render } from "@testing-library/react";

import { AppProviders } from "@/app/AppProviders";
import { setCurrentUser } from "@/lib/currentUser";
import { createAppRouter } from "@/router";

export function testQueryClient(): QueryClient {
  return new QueryClient({ defaultOptions: { queries: { retry: false, gcTime: Infinity } } });
}

/**
 * Render the whole app (providers, shell, router) at `path` as `user`. Stub the API first with
 * mockApi from ./api.
 */
export async function renderApp(path = "/chat", { user = "alice" }: { user?: string } = {}) {
  setCurrentUser(user);
  const queryClient = testQueryClient();
  const router = createAppRouter({
    queryClient,
    history: createMemoryHistory({ initialEntries: [path] }),
  });
  const view = render(
    <AppProviders queryClient={queryClient}>
      <RouterProvider router={router} />
    </AppProviders>,
  );
  await router.load();
  return { ...view, router, queryClient };
}
