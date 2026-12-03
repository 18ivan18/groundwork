/**
 * The demo user the app acts as. The API reads it from the `X-User` header on every request.
 * Components switch users through `useCurrentUser().switchUser` (src/app/user.tsx), which also
 * clears the query cache; this module only stores the choice.
 */

const KEY = "groundwork.user";
export const DEFAULT_USER = "alice";

// Used only when storage is blocked, so a switch still applies until the page reloads.
let chosen: string | null = null;

export function currentUser(): string {
  try {
    return localStorage.getItem(KEY) || DEFAULT_USER;
  } catch {
    // Storage can be blocked, for example in some private windows.
    return chosen ?? DEFAULT_USER;
  }
}

export function setCurrentUser(userId: string): void {
  chosen = userId;
  try {
    localStorage.setItem(KEY, userId);
  } catch {
    // Without storage the choice lasts until the page reloads.
  }
}
