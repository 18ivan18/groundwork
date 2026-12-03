import { describe, expect, it } from "vitest";

import { makeDocument, USERS } from "@/test/fixtures";

import { accessWarning, formValuesOf, patchOf, splitGroups, toggleGroup, validate } from "./documentForm";

const [alice, hana, , admin] = USERS;

describe("documentForm", () => {
  const saved = formValuesOf(makeDocument({ access_groups: ["hr", "finance"], doc_date: "2026-03-01" }));

  it("splits the editor's groups from the ones kept as they are", () => {
    expect(splitGroups(saved.accessGroups, hana.groups)).toEqual({
      offered: ["everyone", "hr"],
      kept: ["finance"],
    });
  });

  it("patches only what changed, trimmed", () => {
    expect(patchOf(saved, saved)).toEqual({});
    expect(patchOf(saved, { ...saved, title: ` ${saved.title} ` })).toEqual({});
    expect(
      patchOf(saved, {
        ...saved,
        docType: "handbook",
        accessGroups: toggleGroup(saved.accessGroups, "everyone", true),
      }),
    ).toEqual({ doc_type: "handbook", access_groups: ["everyone", "finance", "hr"] });
  });

  it("can't remove a date, only change it", () => {
    expect(validate(saved, { ...saved, docDate: "" }).docDate).toBeDefined();
    expect(patchOf(saved, { ...saved, docDate: "" })).toEqual({});
  });

  it("warns when the editor would lose the document, never an admin", () => {
    expect(accessWarning(["finance"], hana)).toBe("loses-access");
    expect(accessWarning(["finance", "hr"], hana)).toBeNull();
    expect(accessWarning(["hr"], admin)).toBeNull();
    expect(accessWarning([], alice)).toBe("none");
  });
});
