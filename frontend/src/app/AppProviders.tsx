import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { ReactNode } from "react";

import { ApiError } from "@/api/client";
import { CurrentUserProvider } from "@/app/user";
import { ToastProvider } from "@/components/toast/ToastProvider";

function isClientError(error: unknown): boolean {
  return error instanceof ApiError && error.status >= 400 && error.status < 500;
}

export function createQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      queries: {
        refetchOnWindowFocus: false,
        // A 4xx is the server's answer (a 404 is "not found", rule 8), not a glitch: asking
        // again only keeps the user waiting. Network errors and 5xx are still retried.
        retry: (failures, error) => !isClientError(error) && failures < 3,
      },
    },
  });
}

/** Everything the app and its tests need above the router. */
export function AppProviders({
  queryClient,
  children,
}: {
  queryClient: QueryClient;
  children: ReactNode;
}) {
  return (
    <QueryClientProvider client={queryClient}>
      <CurrentUserProvider>
        <ToastProvider>{children}</ToastProvider>
      </CurrentUserProvider>
    </QueryClientProvider>
  );
}
