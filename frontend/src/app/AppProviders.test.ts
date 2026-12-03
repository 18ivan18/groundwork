import { describe, expect, it } from "vitest";

import { ApiError } from "@/api/client";
import { createQueryClient } from "@/app/AppProviders";

describe("createQueryClient", () => {
  const retry = createQueryClient().getDefaultOptions().queries?.retry as (
    failures: number,
    error: unknown,
  ) => boolean;

  it("never retries a 4xx, so a not-found document shows at once", () => {
    expect(retry(0, new ApiError(404, "Not found"))).toBe(false);
    expect(retry(0, new ApiError(401, "Unknown user"))).toBe(false);
  });

  it("retries network errors and 5xx up to three times", () => {
    expect(retry(0, new ApiError(0, "Offline"))).toBe(true);
    expect(retry(2, new ApiError(503, "Unavailable"))).toBe(true);
    expect(retry(3, new ApiError(503, "Unavailable"))).toBe(false);
  });
});
