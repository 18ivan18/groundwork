import { useQuery, useQueryClient } from "@tanstack/react-query";
import { createContext, useCallback, useContext, useMemo, useState, type ReactNode } from "react";

import { getMe } from "@/api/client";
import { queryKeys } from "@/api/queryKeys";
import { currentUser, setCurrentUser } from "@/lib/currentUser";

/** The group whose members see Lab and Admin. */
export const ADMIN_GROUP = "admin";

interface CurrentUserValue {
  /** The id sent as `X-User`. */
  userId: string;
  /**
   * Act as another user. Every later request sends the new `X-User`, the query cache is cleared
   * and everything under `UserBoundary` remounts, so nothing fetched for one user is shown to
   * the next.
   */
  switchUser: (userId: string) => void;
}

const CurrentUserContext = createContext<CurrentUserValue | null>(null);

export function CurrentUserProvider({ children }: { children: ReactNode }) {
  const queryClient = useQueryClient();
  const [userId, setUserId] = useState(currentUser);

  const switchUser = useCallback(
    (next: string) => {
      if (next === currentUser()) return;
      setCurrentUser(next);
      // Requests still in flight were sent as the previous user: drop them with the cache.
      void queryClient.cancelQueries();
      queryClient.clear();
      setUserId(next);
    },
    [queryClient],
  );

  const value = useMemo(() => ({ userId, switchUser }), [userId, switchUser]);
  return <CurrentUserContext.Provider value={value}>{children}</CurrentUserContext.Provider>;
}

export function useCurrentUser(): CurrentUserValue {
  const value = useContext(CurrentUserContext);
  if (!value) throw new Error("useCurrentUser needs a CurrentUserProvider above it");
  return value;
}

/**
 * Remounts its children when the user changes, so every query observer, form and local state
 * starts again for the new user. The app shell sits inside one.
 */
export function UserBoundary({ children }: { children: ReactNode }) {
  const { userId } = useCurrentUser();
  return <UserScope key={userId}>{children}</UserScope>;
}

function UserScope({ children }: { children: ReactNode }) {
  return children;
}

/** The current user and their groups, from GET /api/me. */
export function useMe() {
  return useQuery({ queryKey: queryKeys.me(), queryFn: getMe, staleTime: Infinity });
}

/**
 * Whether the current user is an admin: `undefined` until /api/me has answered, so a screen
 * can show a loading state rather than flash "not found".
 */
export function useIsAdmin(): boolean | undefined {
  const me = useMe();
  if (me.data) return me.data.groups.includes(ADMIN_GROUP);
  return me.isError ? false : undefined;
}
