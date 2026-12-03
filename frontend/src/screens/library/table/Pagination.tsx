import { BUTTON } from "@/components/states";

interface PaginationProps {
  page: number;
  pageSize: number;
  /** Documents matching, before paging (`X-Total-Count`). */
  total: number;
  onPage: (page: number) => void;
}

/** "1–25 of 412" with Previous and Next. */
export function Pagination({ page, pageSize, total, onPage }: PaginationProps) {
  const first = total === 0 ? 0 : (page - 1) * pageSize + 1;
  const last = Math.min(page * pageSize, total);
  return (
    <nav aria-label="Pages" className="flex flex-wrap items-center justify-between gap-3">
      <span className="text-[13px] text-muted-foreground">
        {first}–{last} of {total}
      </span>
      <div className="flex gap-2">
        <button
          type="button"
          className={`${BUTTON} disabled:pointer-events-none disabled:opacity-50`}
          disabled={page <= 1}
          onClick={() => onPage(page - 1)}
        >
          Previous
        </button>
        <button
          type="button"
          className={`${BUTTON} disabled:pointer-events-none disabled:opacity-50`}
          disabled={last >= total}
          onClick={() => onPage(page + 1)}
        >
          Next
        </button>
      </div>
    </nav>
  );
}
