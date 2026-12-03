import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import type { Job } from "@/api/types";
import { json, mockApi, type FakeRequest } from "@/test/api";
import { makeJob } from "@/test/fixtures";
import { renderApp } from "@/test/renderApp";

import { PERMANENT_FAILURE } from "./jobs";

// Fictional Northwind file names (the one corpus allowed invented content).
const JOBS: Job[] = [
  makeJob({ job_id: "q-1", filename: "rota.md", status: "queued" }),
  makeJob({
    job_id: "r-1",
    filename: "runbook.md",
    status: "queued",
    attempts: 1,
    error: "Indexing failed. Please try again.",
  }),
  makeJob({ job_id: "p-1", filename: "oncall.md", status: "parsing", attempts: 1, progress: 10 }),
  makeJob({
    job_id: "e-1",
    filename: "handbook.md",
    status: "embedding",
    attempts: 1,
    progress: 62,
    cancel_requested: true,
  }),
  makeJob({
    job_id: "i-1",
    filename: "policy.md",
    status: "indexed",
    attempts: 1,
    progress: 100,
    doc_id: "doc-7",
    chunks: 22,
  }),
  makeJob({
    job_id: "f-1",
    filename: "scan.pdf",
    status: "failed",
    attempts: 1,
    error: "This file has too little text to index.",
  }),
  makeJob({
    job_id: "d-1",
    filename: "plan.md",
    status: "dead",
    attempts: 3,
    error: "Indexing failed. Please try again.",
  }),
  makeJob({ job_id: "c-1", filename: "old.md", status: "cancelled" }),
];

/** Only the page's list (limit=100), not the nav's active-jobs query. */
function pageListCalls(fetchMock: ReturnType<typeof mockApi>) {
  return fetchMock.mock.calls.filter(([input]) => {
    const url = new URL(String(input), "http://localhost");
    return url.pathname === "/api/jobs" && url.searchParams.get("limit") === "100";
  }).length;
}

function jobsApi(jobs: Job[] | (() => Job[]), extra: Record<string, unknown> = {}) {
  const list = typeof jobs === "function" ? jobs : () => jobs;
  return mockApi({
    "GET /api/jobs": ({ url }: FakeRequest) => {
      const statuses = url.searchParams.getAll("status");
      return list().filter((job) => statuses.length === 0 || statuses.includes(job.status));
    },
    ...extra,
  });
}

async function row(filename: string) {
  return (await screen.findByText(filename)).closest("tr") as HTMLElement;
}

afterEach(() => {
  vi.useRealTimers();
});

describe("Jobs screen", () => {
  it("offers retry and cancel by status", async () => {
    jobsApi(JOBS);
    await renderApp("/jobs");

    // Queued, retrying and running: Cancel; no Retry ("Retry now" is not in the API).
    for (const name of ["rota.md", "runbook.md", "oncall.md"]) {
      const cells = within(await row(name));
      expect(cells.getByRole("button", { name: `Cancel ${name}` })).toBeTruthy();
      expect(cells.queryByRole("button", { name: /Retry/ })).toBeNull();
    }
    // Asked to stop, still running.
    const stopping = within(await row("handbook.md")).getByRole("button", {
      name: "Cancelling handbook.md",
    }) as HTMLButtonElement;
    expect(stopping.disabled).toBe(true);
    expect(stopping.textContent).toBe("Cancelling…");
    // Dead: Retry. Failed is permanent: Retry disabled with the reason.
    const dead = within(await row("plan.md")).getByRole("button", { name: "Retry plan.md" });
    expect((dead as HTMLButtonElement).disabled).toBe(false);
    const failed = within(await row("scan.pdf")).getByRole("button", { name: "Retry scan.pdf" });
    expect((failed as HTMLButtonElement).disabled).toBe(true);
    expect(failed.getAttribute("title")).toBe(PERMANENT_FAILURE);
    // Finished: nothing to do.
    for (const name of ["policy.md", "old.md"]) {
      expect(within(await row(name)).queryByRole("button")).toBeNull();
    }
  });

  it("shows labels, reasons, progress and the document link", async () => {
    jobsApi(JOBS);
    await renderApp("/jobs");

    const retrying = within(await row("runbook.md"));
    expect(retrying.getByText("Retrying")).toBeTruthy();
    expect(retrying.getByText("Indexing failed. Please try again.")).toBeTruthy();
    expect(retrying.getByText("1 / 3")).toBeTruthy();
    expect(within(await row("scan.pdf")).getByText("This file has too little text to index."))
      .toBeTruthy();
    const progress = within(await row("handbook.md")).getByRole("progressbar");
    expect(progress.getAttribute("aria-valuenow")).toBe("62");
    const indexed = within(await row("policy.md"));
    expect(indexed.getByText("22 chunks")).toBeTruthy();
    expect(indexed.getByRole("link", { name: "policy.md" }).getAttribute("href")).toBe(
      "/library/doc-7",
    );
    expect(within(await row("rota.md")).queryByRole("link")).toBeNull();
  });

  it("retries a dead job, toasts and refetches the jobs", async () => {
    const dead = JOBS.find((job) => job.job_id === "d-1") as Job;
    const fetchMock = jobsApi([dead], {
      "POST /api/jobs/d-1/retry": { ...dead, status: "queued", attempts: 0, error: null },
    });
    await renderApp("/jobs");
    fireEvent.click(await screen.findByRole("button", { name: "Retry plan.md" }));

    expect(await screen.findByText("Job queued again")).toBeTruthy();
    await waitFor(() => expect(pageListCalls(fetchMock)).toBeGreaterThan(1));
  });

  it("toasts the server's reason when a cancel is refused", async () => {
    const queued = JOBS[0];
    jobsApi([queued], {
      "POST /api/jobs/q-1/cancel": json(
        { detail: "A indexed job cannot be cancelled." },
        { status: 409 },
      ),
    });
    await renderApp("/jobs");
    fireEvent.click(await screen.findByRole("button", { name: "Cancel rota.md" }));

    expect(await screen.findByText("Could not cancel rota.md")).toBeTruthy();
    expect(screen.getByText("A indexed job cannot be cancelled.")).toBeTruthy();
  });

  it("shows Started by to an admin only", async () => {
    jobsApi([makeJob({ owner_id: "hana" })]);
    const alice = await renderApp("/jobs", { user: "alice" });
    await row("notes.md");
    expect(screen.queryByRole("columnheader", { name: "Started by" })).toBeNull();
    alice.unmount();

    await renderApp("/jobs", { user: "admin" });
    expect(await screen.findByRole("columnheader", { name: "Started by" })).toBeTruthy();
    expect(within(await row("notes.md")).getByText("hana")).toBeTruthy();
  });

  it("keeps the status tab in the URL", async () => {
    jobsApi(JOBS);
    const { router } = await renderApp("/jobs");
    const tabs = within(await screen.findByRole("navigation", { name: "Job status" }));

    expect(await tabs.findByRole("link", { name: "Active · 4" })).toBeTruthy();
    expect(tabs.getByRole("link", { name: "Failed · 1" })).toBeTruthy();
    fireEvent.click(tabs.getByRole("link", { name: "Dead · 1" }));

    await waitFor(() => expect(router.state.location.href).toBe("/jobs?status=dead"));
    await waitFor(() => expect(screen.queryByText("rota.md")).toBeNull());
    expect(screen.getByText("plan.md")).toBeTruthy();
    expect(tabs.getByRole("link", { name: "Dead · 1" }).getAttribute("aria-current")).toBe("page");
  });

  it("reads the tab from the URL", async () => {
    jobsApi(JOBS);
    await renderApp("/jobs?status=queued&status=parsing&status=embedding");

    await row("rota.md");
    expect(screen.queryByText("plan.md")).toBeNull();
    const active = await screen.findByRole("link", { name: "Active · 4" });
    expect(active.getAttribute("aria-current")).toBe("page");
  });

  it("says when there are no jobs", async () => {
    jobsApi([]);
    await renderApp("/jobs");

    expect(await screen.findByRole("heading", { name: "No jobs yet" })).toBeTruthy();
    expect(screen.queryByText("Live")).toBeNull();
  });

  it("polls every 2 seconds while a job is active, then stops", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    let jobs: Job[] = [makeJob({ status: "embedding", attempts: 1, progress: 40 })];
    const fetchMock = jobsApi(() => jobs);
    await renderApp("/jobs");
    await screen.findByText("Live");

    const first = pageListCalls(fetchMock);
    await act(() => vi.advanceTimersByTimeAsync(2100));
    await waitFor(() => expect(pageListCalls(fetchMock)).toBe(first + 1));

    jobs = [makeJob({ status: "indexed", attempts: 1, progress: 100, chunks: 3 })];
    await act(() => vi.advanceTimersByTimeAsync(2100));
    await waitFor(() => expect(screen.queryByText("Live")).toBeNull());
    const settled = pageListCalls(fetchMock);

    await act(() => vi.advanceTimersByTimeAsync(10_000));
    expect(pageListCalls(fetchMock)).toBe(settled);
  });
});
