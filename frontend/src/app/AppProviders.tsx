import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { ReactNode } from "react";

import { CurrentUserProvider } from "@/app/user";
import { ToastProvider } from "@/components/toast/ToastProvider";

export function createQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: { queries: { refetchOnWindowFocus: false } },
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
