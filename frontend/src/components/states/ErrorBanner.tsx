import { TriangleAlert } from "lucide-react";
import { useEffect, useState } from "react";

import { ApiError } from "@/api/client";

interface ErrorBannerProps {
  /** The query or mutation error. */
  error: unknown;
  onRetry: () => void;
  /**
   * Retry by itself every this many seconds while the error lasts, counting down on screen. Only
   * for reads: never retry a write without the user.
   */
  autoRetrySeconds?: number;
}

/**
 * A request that failed (18-states.html, "API unreachable"). An unreachable server says so and
 * that nothing was lost; any other error shows the server's safe message.
 */
export function ErrorBanner({ error, onRetry, autoRetrySeconds }: ErrorBannerProps) {
  const offline = !(error instanceof ApiError) || error.isNetworkError;
  const [left, setLeft] = useState(autoRetrySeconds);

  useEffect(() => {
    if (left === undefined) return;
    if (left <= 0) {
      onRetry();
      setLeft(autoRetrySeconds);
      return;
    }
    const timer = setTimeout(() => setLeft(left - 1), 1000);
    return () => clearTimeout(timer);
  }, [left, onRetry, autoRetrySeconds]);

  return (
    <div
      role="alert"
      className="flex items-start gap-2.5 rounded-lg border border-error-border bg-error-bg px-3.5 py-3 text-[13px] text-error-fg"
    >
      <TriangleAlert className="mt-0.5 size-4 flex-none" aria-hidden="true" />
      <div>
        {offline ? (
          <>
            <b>Can't reach the server.</b> Your work is safe
            {left !== undefined && left > 0 ? `; retrying in ${left} s.` : "."}{" "}
          </>
        ) : (
          <>
            <b>Something went wrong.</b> {error.message}{" "}
          </>
        )}
        <button
          type="button"
          onClick={onRetry}
          className="inline-flex min-h-9 items-center font-medium text-primary underline hover:text-primary/80"
        >
          {offline ? "Retry now" : "Try again"}
        </button>
      </div>
    </div>
  );
}
