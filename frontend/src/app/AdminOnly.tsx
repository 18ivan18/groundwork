import { Outlet } from "@tanstack/react-router";

import { useIsAdmin } from "@/app/user";
import { LoadingLines, NotFound } from "@/components/states";

/**
 * The layout of the Lab and Admin routes. Non-admins see the same "not found" as an unknown URL,
 * so the pages' existence isn't confirmed; the server answers their APIs with 404 too.
 */
export function AdminOnly() {
  const isAdmin = useIsAdmin();
  if (isAdmin === undefined) return <LoadingLines label="Loading" />;
  return isAdmin ? <Outlet /> : <NotFound />;
}
