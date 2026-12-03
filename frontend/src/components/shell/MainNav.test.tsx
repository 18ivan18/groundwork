import { screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { mockApi, requestsTo, type FakeRequest } from "@/test/api";
import { makeJob } from "@/test/fixtures";
import { renderApp } from "@/test/renderApp";

const JOBS = [
  makeJob({ job_id: "a", status: "queued" }),
  makeJob({ job_id: "b", status: "embedding", attempts: 1 }),
  makeJob({ job_id: "c", status: "dead", attempts: 3 }),
];

function api() {
  return mockApi({
    "GET /api/documents": [],
    "GET /api/jobs": ({ url }: FakeRequest) => {
      const statuses = url.searchParams.getAll("status");
      return JOBS.filter((job) => statuses.length === 0 || statuses.includes(job.status));
    },
  });
}

describe("Jobs nav item", () => {
  it("counts the active jobs on every page", async () => {
    const fetchMock = api();
    await renderApp("/chat");

    const nav = within(await screen.findByRole("navigation", { name: "Main" }));
    expect(await nav.findByRole("link", { name: "Jobs, 2 active" })).toBeTruthy();
    const asked = requestsTo(fetchMock, "/api/jobs")[0].url.searchParams.getAll("status");
    expect(asked.sort()).toEqual(["embedding", "parsing", "queued"]);
  });

  it("shows no count when nothing is active", async () => {
    mockApi({ "GET /api/documents": [], "GET /api/jobs": [] });
    await renderApp("/chat");

    const nav = within(await screen.findByRole("navigation", { name: "Main" }));
    await screen.findByRole("button", { name: "Switch user: Alice" });
    expect(nav.getByRole("link", { name: "Jobs" })).toBeTruthy();
  });
});
