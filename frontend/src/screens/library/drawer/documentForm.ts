// The drawer's edit form as plain data: what it starts from, what changed, what is wrong with it.
import type { DocumentPatch, LibraryDocument, User } from "@/api/types";
import { ADMIN_GROUP } from "@/app/user";

/** The fields the drawer edits. The date is "" when the document has none. */
export interface DocumentFormValues {
  title: string;
  docType: string;
  docDate: string;
  /** Every group on the document, the editor's own and the others'. Sorted. */
  accessGroups: string[];
}

export type DocumentFormErrors = Partial<Record<"title" | "docType" | "docDate", string>>;

// The backend's limits (DocumentPatch in api/schemas.py).
const TITLE_MAX = 200;
const DOC_TYPE_MAX = 50;

export function formValuesOf(document: LibraryDocument): DocumentFormValues {
  return {
    title: document.title,
    docType: document.doc_type,
    docDate: document.doc_date ?? "",
    accessGroups: [...document.access_groups].sort(),
  };
}

/**
 * The groups the editor may tick: their own (GET /api/me). The document's other groups are kept
 * as they are and shown read-only.
 */
export function splitGroups(accessGroups: string[], editorGroups: readonly string[]) {
  const own = new Set(editorGroups);
  return {
    offered: [...editorGroups].sort(),
    kept: accessGroups.filter((group) => !own.has(group)).sort(),
  };
}

/** Tick or untick one of the editor's groups, keeping the rest. */
export function toggleGroup(accessGroups: string[], group: string, checked: boolean): string[] {
  const next = new Set(accessGroups);
  if (checked) next.add(group);
  else next.delete(group);
  return [...next].sort();
}

function sameGroups(a: string[], b: string[]): boolean {
  return a.length === b.length && a.every((group, index) => group === b[index]);
}

/** Only the fields that changed; empty when nothing did. Text is sent trimmed. */
export function patchOf(saved: DocumentFormValues, values: DocumentFormValues): DocumentPatch {
  const patch: DocumentPatch = {};
  const title = values.title.trim();
  const docType = values.docType.trim();
  if (title !== saved.title) patch.title = title;
  if (docType !== saved.docType) patch.doc_type = docType;
  // The API can change a date but not remove one: validate() reports an emptied date.
  if (values.docDate && values.docDate !== saved.docDate) patch.doc_date = values.docDate;
  if (!sameGroups(values.accessGroups, saved.accessGroups)) {
    patch.access_groups = values.accessGroups;
  }
  return patch;
}

export function validate(saved: DocumentFormValues, values: DocumentFormValues): DocumentFormErrors {
  const errors: DocumentFormErrors = {};
  const title = values.title.trim();
  const docType = values.docType.trim();
  if (!title) errors.title = "Enter a title.";
  else if (title.length > TITLE_MAX) errors.title = `Use at most ${TITLE_MAX} characters.`;
  if (!docType) errors.docType = "Enter a type.";
  else if (docType.length > DOC_TYPE_MAX) errors.docType = `Use at most ${DOC_TYPE_MAX} characters.`;
  if (!values.docDate && saved.docDate) errors.docDate = "A date can be changed but not removed.";
  return errors;
}

/**
 * What the chosen groups mean for the editor: `none` when they chose no group (the API then
 * shares it with the editor alone), `loses-access` when none of the remaining groups is theirs,
 * so they could no longer see it. Admins see every document.
 */
export function accessWarning(
  accessGroups: string[],
  editor: Pick<User, "groups">,
): "none" | "loses-access" | null {
  if (accessGroups.length === 0) return "none";
  if (editor.groups.includes(ADMIN_GROUP)) return null;
  return accessGroups.some((group) => editor.groups.includes(group)) ? null : "loses-access";
}
