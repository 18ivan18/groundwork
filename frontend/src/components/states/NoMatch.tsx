import { BUTTON, CARD } from "./styles";

interface NoMatchProps {
  message?: string;
  onClearFilters: () => void;
}

/** Filters that match nothing (18-states.html, "Library · filters match nothing"). */
export function NoMatch({ message = "No documents match these filters.", onClearFilters }: NoMatchProps) {
  return (
    <div className={`${CARD} flex flex-col gap-3 p-5`}>
      <p className="m-0">{message}</p>
      <button type="button" className={`${BUTTON} self-start`} onClick={onClearFilters}>
        Clear filters
      </button>
    </div>
  );
}
