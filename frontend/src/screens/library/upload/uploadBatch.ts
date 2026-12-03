import { ApiError, uploadDocument } from "@/api/client";
import type { UploadTags } from "@/api/types";

/** What became of one file of a batch. */
export type UploadOutcome =
  | { file: File; kind: "queued"; jobId: string }
  /** The same bytes, collection and groups this user already has: nothing new is indexed. */
  | { file: File; kind: "existing"; docId: string }
  | { file: File; kind: "failed"; message: string };

/**
 * Send each file with the same tags, one at a time: indexing runs in the background anyway, and
 * files can be tens of MB each. A failed file does not stop the rest. `onSending` is called with
 * the index of each file as it starts.
 */
export async function uploadFiles(
  files: File[],
  tags: UploadTags,
  onSending: (index: number) => void = () => {},
): Promise<UploadOutcome[]> {
  const outcomes: UploadOutcome[] = [];
  for (const [index, file] of files.entries()) {
    onSending(index);
    try {
      const response = await uploadDocument(file, tags);
      outcomes.push(
        response.doc_id === null
          ? { file, kind: "queued", jobId: response.job_id }
          : { file, kind: "existing", docId: response.doc_id },
      );
    } catch (error) {
      // ApiError's message is the server's own detail when it sent one, such as "No text was
      // found in this file.", and always safe to show.
      const message = error instanceof ApiError ? error.message : "Upload failed.";
      outcomes.push({ file, kind: "failed", message });
    }
  }
  return outcomes;
}
