import { Link } from "@tanstack/react-router";
import { ArrowDown, ArrowUp } from "lucide-react";
import { useEffect, useRef, type MouseEvent } from "react";

import type { DocumentSort, Job, LibraryDocument } from "@/api/types";
import { CARD } from "@/components/states";

import { isFailedJob, jobStatusLabel } from "./libraryRows";
import {
  BADGE_ERROR,
  BADGE_INFO,
  BADGE_OK,
  CHECK,
  CHECK_LABEL,
  CHIP,
  GROUP_CHIP,
  PRIVATE_CHIP,
  TAG,
  TD,
  TH,
} from "./styles";

type SortField = "title" | "doc_date" | "ingested_at";

interface LibraryTableProps {
  documents: LibraryDocument[];
  /** Uploads still being indexed, or that failed, shown above the documents. */
  jobs: Job[];
  sort: DocumentSort;
  onSort: (sort: DocumentSort) => void;
  selected: ReadonlySet<string>;
  onSelect: (documents: LibraryDocument[], selected: boolean) => void;
  onOpen: (docId: string) => void;
}

/** A filing's date reads as its fiscal year, "FY2025"; any other date as it is. */
function dateText(document: LibraryDocument): string {
  if (!document.doc_date) return "—";
  return document.metadata.ticker ? `FY${document.doc_date.slice(0, 4)}` : document.doc_date;
}

/** The day it was indexed, from the ISO timestamp, in the user's time zone. */
function ingestedText(ingestedAt: string): string {
  const date = new Date(ingestedAt);
  if (Number.isNaN(date.getTime())) return "—";
  const pad = (value: number) => String(value).padStart(2, "0");
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`;
}

function SortHeader({
  field,
  label,
  sort,
  onSort,
  className = "",
}: {
  field: SortField;
  label: string;
  sort: DocumentSort;
  onSort: (sort: DocumentSort) => void;
  className?: string;
}) {
  const current = sort === field ? "ascending" : sort === `-${field}` ? "descending" : "none";
  // Titles start A to Z; dates start with the newest.
  const first: DocumentSort = field === "title" ? field : `-${field}`;
  const next: DocumentSort =
    current === "none" ? first : current === "ascending" ? `-${field}` : field;
  const Icon = current === "descending" ? ArrowDown : ArrowUp;
  return (
    <th aria-sort={current} className={`${TH} ${className}`}>
      <button
        type="button"
        onClick={() => onSort(next)}
        className="-mx-1.5 inline-flex min-h-9 items-center gap-1 rounded px-1.5 uppercase tracking-[.05em] hover:text-foreground focus-visible:outline-2 focus-visible:outline-primary"
      >
        {label}
        {current !== "none" && <Icon className="size-3.5" aria-hidden="true" />}
        <span className="sr-only">
          {current === "none"
            ? ", sort"
            : current === "ascending"
              ? ", sorted ascending"
              : ", sorted descending"}
        </span>
      </button>
    </th>
  );
}

function AccessChips({ document }: { document: LibraryDocument }) {
  if (document.access_groups.length === 0) {
    // Shared with no group: only its owner reads it.
    return document.owner_id ? (
      <span className={PRIVATE_CHIP}>private:{document.owner_id}</span>
    ) : (
      <span className="text-muted-foreground">—</span>
    );
  }
  return (
    <span className="flex flex-wrap gap-1">
      {document.access_groups.map((group) => (
        <span key={group} className={GROUP_CHIP}>
          {group}
        </span>
      ))}
    </span>
  );
}

/** A click on the row's padding opens the document, but not one on its checkbox or link. */
function fromControl(event: MouseEvent): boolean {
  return (event.target as HTMLElement).closest("a, button, input, label") !== null;
}

export function LibraryTable({
  documents,
  jobs,
  sort,
  onSort,
  selected,
  onSelect,
  onOpen,
}: LibraryTableProps) {
  const onPage = documents.filter((document) => selected.has(document.doc_id)).length;
  const all = documents.length > 0 && onPage === documents.length;
  const some = onPage > 0 && !all;
  const selectAll = useRef<HTMLInputElement>(null);
  useEffect(() => {
    if (selectAll.current) selectAll.current.indeterminate = some;
  }, [some]);

  return (
    <div className={`${CARD} overflow-x-auto`}>
      <table className="w-full border-collapse text-sm [&_tbody_tr:last-child_td]:border-b-0">
        <thead>
          <tr>
            <th className={`${TH} w-12 py-0`}>
              <label className={CHECK_LABEL}>
                <input
                  ref={selectAll}
                  type="checkbox"
                  className={CHECK}
                  aria-label="Select all on this page"
                  checked={all}
                  disabled={documents.length === 0}
                  onChange={(event) => onSelect(documents, event.target.checked)}
                />
              </label>
            </th>
            <SortHeader field="title" label="Title" sort={sort} onSort={onSort} />
            <th className={TH}>Collection</th>
            <th className={TH}>Type</th>
            <SortHeader field="doc_date" label="Date" sort={sort} onSort={onSort} />
            <th className={TH}>Format</th>
            <th className={TH}>Owner</th>
            <th className={TH}>Access</th>
            <th className={`${TH} text-right`}>Chunks</th>
            <SortHeader field="ingested_at" label="Ingested" sort={sort} onSort={onSort} />
            <th className={TH}>Status</th>
          </tr>
        </thead>
        <tbody>
          {jobs.map((job) => (
            <tr key={job.job_id} className="hover:[&>td]:bg-muted">
              {/* An upload with no document yet: nothing to open or delete. */}
              <td className={TD} />
              <td className={`${TD} font-medium`}>{job.filename}</td>
              <td className={`${TD} text-muted-foreground`}>—</td>
              <td className={`${TD} text-muted-foreground`}>—</td>
              <td className={`${TD} text-muted-foreground`}>—</td>
              <td className={TD}>
                <span className={TAG}>{job.filename?.split(".").pop()?.toUpperCase() ?? "—"}</span>
              </td>
              <td className={TD}>{job.owner_id ?? "—"}</td>
              <td className={`${TD} text-muted-foreground`}>—</td>
              <td className={`${TD} text-right font-mono tabular-nums`}>—</td>
              <td className={`${TD} font-mono text-xs`}>{ingestedText(job.created_at)}</td>
              <td className={TD}>
                <Link
                  to="/jobs"
                  search={isFailedJob(job) ? { status: ["failed", "dead"] } : {}}
                  className="inline-flex min-h-9 items-center no-underline hover:underline focus-visible:outline-2 focus-visible:outline-primary"
                >
                  <span className={isFailedJob(job) ? BADGE_ERROR : BADGE_INFO}>
                    {jobStatusLabel(job)}
                  </span>
                  <span className="sr-only">, open in Jobs</span>
                </Link>
              </td>
            </tr>
          ))}
          {documents.map((document) => {
            const isSelected = selected.has(document.doc_id);
            return (
              <tr
                key={document.doc_id}
                onClick={(event) => {
                  if (!fromControl(event)) onOpen(document.doc_id);
                }}
                className={`cursor-pointer ${isSelected ? "[&>td]:bg-[#F3F5FB]" : "hover:[&>td]:bg-muted"}`}
              >
                <td className={`${TD} py-0`}>
                  <label className={CHECK_LABEL}>
                    <input
                      type="checkbox"
                      className={CHECK}
                      aria-label={`Select ${document.title}`}
                      checked={isSelected}
                      onChange={(event) => onSelect([document], event.target.checked)}
                    />
                  </label>
                </td>
                <td className={TD}>
                  <Link
                    from="/library"
                    to="/library/$documentId"
                    params={{ documentId: document.doc_id }}
                    search={(previous) => previous}
                    className="inline-flex min-h-9 items-center font-medium text-foreground no-underline hover:underline focus-visible:outline-2 focus-visible:outline-primary"
                  >
                    {document.title}
                  </Link>
                </td>
                <td className={TD}>
                  <span className={CHIP}>{document.collection_id}</span>
                </td>
                <td className={TD}>{document.doc_type}</td>
                <td className={`${TD} whitespace-nowrap font-mono text-xs`}>
                  {dateText(document)}
                </td>
                <td className={TD}>
                  <span className={TAG}>{document.format.toUpperCase()}</span>
                </td>
                <td className={TD}>
                  {document.owner_id ?? <span className="text-muted-foreground">corpus</span>}
                </td>
                <td className={TD}>
                  <AccessChips document={document} />
                </td>
                <td className={`${TD} text-right font-mono tabular-nums`}>{document.chunks}</td>
                <td className={`${TD} whitespace-nowrap font-mono text-xs`}>
                  {ingestedText(document.ingested_at)}
                </td>
                <td className={TD}>
                  <span className={BADGE_OK}>Indexed</span>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
