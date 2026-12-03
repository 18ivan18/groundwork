import type { LibraryDocument, User } from "@/api/types";
import { ADMIN_GROUP } from "@/app/user";

/**
 * Whether this user may delete (or edit) a document, from its library row alone. Mirrors the
 * backend: its owner or an admin, and never a corpus document (D30: those have no owner and
 * change only through the corpora, admins included). The document detail's `can_delete` is the
 * authority; this is for lists, where only the rows are known.
 */
export function canDelete(
  document: Pick<LibraryDocument, "owner_id">,
  user: Pick<User, "user_id" | "groups"> | null | undefined,
): boolean {
  if (!user || document.owner_id === null) return false;
  return document.owner_id === user.user_id || user.groups.includes(ADMIN_GROUP);
}
