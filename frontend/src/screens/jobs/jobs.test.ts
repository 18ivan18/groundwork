import { describe, expect, it } from "vitest";

import { makeJob } from "@/test/fixtures";

import { cancelState, PERMANENT_FAILURE, retryState, startedLabel, statusLabel } from "./jobs";

describe("job rules", () => {
  it("offers retry only where it can help", () => {
    expect(retryState(makeJob({ status: "dead" }))).toEqual({ show: true, disabledReason: null });
    expect(retryState(makeJob({ status: "failed" }))).toEqual({
      show: true,
      disabledReason: PERMANENT_FAILURE,
    });
    for (const status of ["queued", "parsing", "embedding", "indexed", "cancelled"] as const) {
      expect(retryState(makeJob({ status })).show).toBe(false);
    }
  });

  it("offers cancel for queued and running jobs", () => {
    for (const status of ["queued", "parsing", "embedding"] as const) {
      expect(cancelState(makeJob({ status }))).toEqual({ show: true, pending: false });
    }
    expect(cancelState(makeJob({ status: "embedding", cancel_requested: true }))).toEqual({
      show: true,
      pending: true,
    });
    for (const status of ["indexed", "failed", "dead", "cancelled"] as const) {
      expect(cancelState(makeJob({ status })).show).toBe(false);
    }
  });

  it("calls a queued job with a failed attempt Retrying", () => {
    const job = makeJob({ status: "queued", attempts: 1, error: "Indexing failed. Please try again." });
    expect(statusLabel(job).label).toBe("Retrying");
    expect(statusLabel(makeJob({ status: "queued" })).label).toBe("Queued");
  });

  it("shows the time for today and the date otherwise", () => {
    const now = new Date(2026, 10, 10, 18, 0);
    expect(startedLabel(new Date(2026, 10, 10, 14, 21).toISOString(), now)).toBe("14:21");
    expect(startedLabel(new Date(2026, 10, 9, 14, 21).toISOString(), now)).toBe("Nov 9");
  });
});
