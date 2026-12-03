import { describe, expect, it } from "vitest";

import { addFiles, checkFile, fileSuffix } from "./fileChecks";

const CONFIG = { upload_types: [".html", ".md", ".pdf", ".txt"], max_upload_mb: 1 };

function file(name: string, size: number): File {
  return new File([new Uint8Array(size)], name, { lastModified: 1 });
}

describe("checkFile", () => {
  it("accepts a supported file within the limit", () => {
    expect(checkFile(file("notes.MD", 10), CONFIG)).toEqual({ ok: true });
  });

  it("rejects an unsupported type, an empty file and one over the limit, with reasons", () => {
    expect(checkFile(file("diagram.png", 10), CONFIG)).toEqual({ ok: false, reason: "Unsupported type" });
    expect(checkFile(file("README", 10), CONFIG)).toEqual({ ok: false, reason: "Unsupported type" });
    expect(checkFile(file("empty.txt", 0), CONFIG)).toEqual({ ok: false, reason: "Empty file" });
    expect(checkFile(file("big.pdf", 1024 * 1024 + 1), CONFIG)).toEqual({
      ok: false,
      reason: "Larger than 1 MB",
    });
  });

  it("before the limits load, refuses only an empty file", () => {
    expect(checkFile(file("diagram.png", 10), undefined)).toEqual({ ok: true });
    expect(checkFile(file("empty.txt", 0), undefined).ok).toBe(false);
  });
});

describe("fileSuffix", () => {
  it("lowercases the last suffix and ignores dotfiles", () => {
    expect(fileSuffix("a.tar.TXT")).toBe(".txt");
    expect(fileSuffix(".env")).toBe("");
  });
});

describe("addFiles", () => {
  it("lists a file picked twice once", () => {
    const a = file("a.md", 3);
    expect(addFiles([a], [a, file("b.md", 3)]).map((f) => f.name)).toEqual(["a.md", "b.md"]);
  });
});
