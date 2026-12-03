import { useCallback, useLayoutEffect, useRef, type RefObject } from "react";

/**
 * Radix dialogs return focus only to their own Trigger. Ours often open from elsewhere (a table
 * row, a route change), so this remembers what had focus when `open` became true and focuses it
 * again on close. Pass the result as the content's `onCloseAutoFocus`.
 *
 * `fallback` is focused instead when the opener is gone, such as a deleted row.
 */
export function useReturnFocus(open: boolean, fallback?: RefObject<HTMLElement | null>) {
  const opener = useRef<HTMLElement | null>(null);

  // A layout effect runs before Radix moves focus into the dialog, in a passive effect.
  useLayoutEffect(() => {
    if (open && document.activeElement instanceof HTMLElement) {
      opener.current = document.activeElement === document.body ? null : document.activeElement;
    }
  }, [open]);

  return useCallback(
    (event: Event) => {
      event.preventDefault();
      const target = opener.current?.isConnected ? opener.current : fallback?.current;
      target?.focus();
      opener.current = null;
    },
    [fallback],
  );
}
