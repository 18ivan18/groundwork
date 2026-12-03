import { useQuery } from "@tanstack/react-query";

import { getHealth } from "@/api/client";
import { queryKeys } from "@/api/queryKeys";

/** The chunk index searches use, from GET /api/health. */
export function ActiveIndex() {
  const health = useQuery({ queryKey: queryKeys.health(), queryFn: getHealth });
  if (!health.data) return null;
  return (
    <span
      className="rounded-md border px-2 py-1 font-mono text-xs text-muted-foreground"
      title="The chunk index searches use"
    >
      index · {health.data.active_index ?? "none"}
    </span>
  );
}
