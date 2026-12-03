import type { ClientConfig } from "@/api/types";

/** Whether a file may be sent, judged in the browser from GET /api/config. The server checks again. */
export type FileCheck = { ok: true } | { ok: false; reason: string };

/** The file's suffix, such as `.md`, lowercased; "" when it has none. */
export function fileSuffix(name: string): string {
  const dot = name.lastIndexOf(".");
  return dot > 0 ? name.slice(dot).toLowerCase() : "";
}

/**
 * Check a file's type, size and emptiness against the server's limits. Before the limits have
 * loaded only an empty file is refused: the upload endpoint applies the same limits itself.
 */
export function checkFile(file: File, config: ClientConfig | undefined): FileCheck {
  if (config && !config.upload_types.includes(fileSuffix(file.name))) {
    return { ok: false, reason: "Unsupported type" };
  }
  if (file.size === 0) return { ok: false, reason: "Empty file" };
  if (config && file.size > config.max_upload_mb * 1024 * 1024) {
    return { ok: false, reason: `Larger than ${config.max_upload_mb} MB` };
  }
  return { ok: true };
}

/** One key per picked file, so picking the same file twice lists it once. */
export function fileKey(file: File): string {
  return `${file.name}|${file.size}|${file.lastModified}`;
}

/** Add newly picked files to the list, leaving out any already there. */
export function addFiles(current: File[], picked: File[]): File[] {
  const known = new Set(current.map(fileKey));
  const added: File[] = [];
  for (const file of picked) {
    const key = fileKey(file);
    if (known.has(key)) continue;
    known.add(key);
    added.push(file);
  }
  return [...current, ...added];
}
