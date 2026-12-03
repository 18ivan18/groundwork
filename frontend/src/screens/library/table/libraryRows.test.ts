import { describe, expect, it } from "vitest";

import { parseLibrarySearch } from "@/routes/librarySearch";
import { makeDocument, makeJob, USERS } from "@/test/fixtures";

import { deletableSelection, jobRows, jobStatusLabel } from "./libraryRows";

const hana = USERS[1];
const admin = USERS[3];

describe("deletableSelection", () => {
  const own = makeDocument({ doc_id: "a", owner_id: "hana" });
  const filips = makeDocument({ doc_id: "b", owner_id: "filip" });
  const alices = makeDocument({ doc_id: "c", owner_id: "alice" });
  const corpus = makeDocument({ doc_id: "d", owner_id: null });

  it("names the owners of the documents the user can't delete", () => {
    expect(deletableSelection([own, filips], hana)).toEqual({
      deletable: [own],
      message: "You can delete 1 of them; the other belongs to filip.",
    });
    expect(deletableSelection([own, filips, alices], hana).message).toBe(
      "You can delete 1 of them; the others belong to alice and filip.",
    );
  });

  it("says corpus documents can't be deleted, even for an admin (D30)", () => {
    expect(deletableSelection([own, corpus], admin)).toEqual({
      deletable: [own],
      message: "You can delete 1 of them; the other comes from a corpus.",
    });
    expect(deletableSelection([own, filips, corpus], hana).message).toBe(
      "You can delete 1 of them; the others belong to filip or come from a corpus.",
    );
  });

  it("covers all and none", () => {
    expect(deletableSelection([own], hana).message).toBe("You can delete it.");
    expect(deletableSelection([own, filips], admin).message).toBe("You can delete all of them.");
    expect(deletableSelection([filips], hana).message).toBe(
      "You can't delete it; it belongs to filip.",
    );
    expect(deletableSelection([corpus, filips], hana)).toEqual({
      deletable: [],
      message: "You can't delete any of them; they belong to filip or come from a corpus.",
    });
  });
});

describe("jobRows", () => {
  const running = makeJob({
    job_id: "run",
    status: "embedding",
    progress: 62,
    filename: "notes.md",
  });
  const failed = makeJob({ job_id: "fail", status: "dead", filename: "scan.pdf" });
  const done = makeJob({ job_id: "done", status: "indexed", doc_id: "doc-9" });
  const replacing = makeJob({ job_id: "rep", status: "parsing", doc_id: "doc-1" });
  const bobs = makeJob({ job_id: "bob", status: "queued", owner_id: "bob", filename: "b.md" });
  const all = [running, failed, done, replacing, bobs];
  const rows = (query: string, userId = "alice") =>
    jobRows(all, parseLibrarySearch(Object.fromEntries(new URLSearchParams(query))), userId).map(
      (job) => job.job_id,
    );

  it("shows active and failed uploads without a document", () => {
    expect(rows("")).toEqual(["run", "fail", "bob"]);
  });

  it("follows the status filter", () => {
    expect(rows("status=in_progress")).toEqual(["run", "bob"]);
    expect(rows("status=failed")).toEqual(["fail"]);
    expect(rows("status=indexed")).toEqual([]);
  });

  it("matches the search text against the file name and owner=me against the owner", () => {
    expect(rows("q=SCAN")).toEqual(["fail"]);
    expect(rows("owner=me")).toEqual(["run", "fail"]);
  });

  it("hides jobs under filters jobs can't answer", () => {
    expect(rows("collection=northwind")).toEqual([]);
    expect(rows("access=hr")).toEqual([]);
  });

  it("labels their progress", () => {
    expect(jobStatusLabel(running)).toBe("Embedding 62%");
    expect(jobStatusLabel(failed)).toBe("Failed");
    expect(jobStatusLabel(bobs)).toBe("Queued");
  });
});
