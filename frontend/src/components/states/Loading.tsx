import { CARD } from "./styles";

// Varied widths read as text rather than as a grid of bars.
const WIDTHS = ["70%", "55%", "80%", "45%", "65%", "60%"];

function Bar({ width }: { width: string }) {
  return (
    <div
      className="h-3 animate-pulse rounded-md bg-[linear-gradient(90deg,#ECEAE3,#F4F2EC,#ECEAE3)]"
      style={{ width }}
    />
  );
}

interface TableSkeletonProps {
  rows?: number;
  columns?: number;
  /** What is loading, for screen readers, such as "Loading documents". */
  label?: string;
}

/** A table that is loading (18-states.html, "Library · loading"). */
export function TableSkeleton({ rows = 4, columns = 5, label = "Loading" }: TableSkeletonProps) {
  return (
    <div role="status" aria-label={label} className={`${CARD} py-2`}>
      <table className="w-full border-collapse">
        <tbody>
          {Array.from({ length: rows }, (_, row) => (
            <tr key={row} className="border-b last:border-b-0">
              {Array.from({ length: columns }, (_, column) => (
                <td key={column} className="px-3 py-2.5">
                  <Bar width={column === 1 ? WIDTHS[row % WIDTHS.length] : "60px"} />
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** A few lines of text that are loading, for cards and drawers. */
export function LoadingLines({ lines = 3, label = "Loading" }: { lines?: number; label?: string }) {
  return (
    <div role="status" aria-label={label} className="flex flex-col gap-3">
      {Array.from({ length: lines }, (_, line) => (
        <Bar key={line} width={WIDTHS[line % WIDTHS.length]} />
      ))}
    </div>
  );
}
