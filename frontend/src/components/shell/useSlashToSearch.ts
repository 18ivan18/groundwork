import { useEffect } from "react";

/**
 * Put this attribute on a screen's search input; `/` anywhere outside a text field focuses it:
 * `<input {...SEARCH_INPUT_PROPS} />`.
 */
export const SEARCH_INPUT_PROPS = { "data-search-input": "" } as const;

function isTyping(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  return (
    target.isContentEditable ||
    target instanceof HTMLInputElement ||
    target instanceof HTMLTextAreaElement ||
    target instanceof HTMLSelectElement
  );
}

/** `/` focuses the page's search input, if it has one. */
export function useSlashToSearch() {
  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      if (event.key !== "/" || event.ctrlKey || event.metaKey || event.altKey) return;
      if (event.defaultPrevented || isTyping(event.target)) return;
      const input = document.querySelector<HTMLElement>("[data-search-input]");
      if (!input) return;
      event.preventDefault();
      input.focus();
    }
    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, []);
}
