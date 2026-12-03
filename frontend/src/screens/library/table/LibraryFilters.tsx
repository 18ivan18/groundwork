import { Search } from "lucide-react";
import { useEffect, useState } from "react";

import type { LibraryFacets } from "@/api/types";
import { SEARCH_INPUT_PROPS } from "@/components/shell/useSlashToSearch";
import { hasLibraryFilters, type LibrarySearch, type LibraryStatus } from "@/routes/librarySearch";

import { FIELD } from "./styles";

/** A change to the filters; the page goes back to 1. */
export type FilterPatch = Partial<
  Pick<LibrarySearch, "collection" | "type" | "access" | "status" | "owner" | "q">
>;

interface LibraryFiltersProps {
  search: LibrarySearch;
  facets: LibraryFacets | undefined;
  onChange: (patch: FilterPatch, options?: { replace?: boolean }) => void;
  onClear: () => void;
}

const STATUS_LABELS: Record<LibraryStatus, string> = {
  indexed: "Indexed",
  in_progress: "In progress",
  failed: "Failed",
};

const SEVERAL = "__several";
const SEARCH_DELAY_MS = 300;

interface ListSelectProps {
  label: string;
  /** The option for no filter, such as "All collections". */
  any: string;
  values: string[];
  options: readonly string[];
  optionLabel?: (value: string) => string;
  onChange: (values: string[]) => void;
}

/**
 * One filter as a select. The URL may hold several values (a shared link can), which shows as
 * "Several" until the user picks one.
 */
function ListSelect({
  label,
  any,
  values,
  options,
  optionLabel = (v) => v,
  onChange,
}: ListSelectProps) {
  // Values in the URL that the facets don't offer (no visible document has them) still show.
  const all = [...new Set([...options, ...values])];
  const value = values.length === 0 ? "" : values.length === 1 ? values[0] : SEVERAL;
  return (
    <select
      aria-label={label}
      className={FIELD}
      value={value}
      onChange={(event) => {
        const next = event.target.value;
        if (next !== SEVERAL) onChange(next ? [next] : []);
      }}
    >
      <option value="">{any}</option>
      {values.length > 1 && (
        <option value={SEVERAL} disabled>
          Several ({values.length})
        </option>
      )}
      {all.map((option) => (
        <option key={option} value={option}>
          {optionLabel(option)}
        </option>
      ))}
    </select>
  );
}

/** The filter bar (03-library.html): title search, collection, type, access, status and owner. */
export function LibraryFilters({ search, facets, onChange, onClear }: LibraryFiltersProps) {
  // The search box writes to the URL after a pause in typing, not on every key.
  const [text, setText] = useState(search.q);
  useEffect(() => setText(search.q), [search.q]);
  useEffect(() => {
    if (text === search.q) return;
    const timer = setTimeout(() => onChange({ q: text }, { replace: true }), SEARCH_DELAY_MS);
    return () => clearTimeout(timer);
  }, [text, search.q, onChange]);

  return (
    <div className="flex flex-wrap items-center gap-3" role="search" aria-label="Filter documents">
      <div className="relative flex min-w-[220px] flex-[1_1_260px] items-center">
        <Search
          className="pointer-events-none absolute left-2.5 size-4 text-muted-foreground"
          aria-hidden="true"
        />
        <label className="sr-only" htmlFor="library-search">
          Search titles
        </label>
        <input
          {...SEARCH_INPUT_PROPS}
          id="library-search"
          type="search"
          className={`${FIELD} w-full pl-[34px]`}
          placeholder="Search titles"
          value={text}
          onChange={(event) => setText(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && text !== search.q)
              onChange({ q: text }, { replace: true });
          }}
        />
      </div>
      <ListSelect
        label="Collection"
        any="All collections"
        values={search.collection}
        options={facets?.collections ?? []}
        onChange={(collection) => onChange({ collection })}
      />
      <ListSelect
        label="Type"
        any="Any type"
        values={search.type}
        options={facets?.doc_types ?? []}
        onChange={(type) => onChange({ type })}
      />
      <ListSelect
        label="Access group"
        any="Any access"
        values={search.access}
        options={facets?.access_groups ?? []}
        onChange={(access) => onChange({ access })}
      />
      <ListSelect
        label="Status"
        any="Any status"
        values={search.status}
        options={Object.keys(STATUS_LABELS)}
        optionLabel={(status) => STATUS_LABELS[status as LibraryStatus] ?? status}
        onChange={(status) => onChange({ status: status as LibraryStatus[] })}
      />
      <select
        aria-label="Owner"
        className={FIELD}
        value={search.owner ?? ""}
        onChange={(event) => onChange({ owner: event.target.value === "me" ? "me" : undefined })}
      >
        <option value="">Anyone</option>
        <option value="me">Me</option>
      </select>
      {hasLibraryFilters(search) && (
        <button
          type="button"
          onClick={onClear}
          className="inline-flex min-h-9 items-center rounded-lg px-2.5 text-sm font-medium text-primary hover:bg-muted focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary"
        >
          Clear filters
        </button>
      )}
    </div>
  );
}
