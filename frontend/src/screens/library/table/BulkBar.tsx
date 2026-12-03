import { Trash2 } from "lucide-react";
import type { Ref } from "react";

import { BUTTON } from "@/components/states";
import { plural } from "@/lib/format";

interface BulkBarProps {
  count: number;
  /** How many of them the user may delete. */
  deletable: number;
  message: string;
  onClear: () => void;
  onDelete: () => void;
  /** The Delete button, where focus returns when the dialog closes. */
  ref?: Ref<HTMLButtonElement>;
}

/** "2 selected · You can delete 1 of them; …" with Clear and Delete (03-library.html). */
export function BulkBar({ count, deletable, message, onClear, onDelete, ref }: BulkBarProps) {
  return (
    <div
      role="region"
      aria-label="Selected documents"
      className="flex flex-wrap items-center gap-3 rounded-xl border border-chip bg-chip px-3 py-2"
    >
      <b className="text-primary" aria-live="polite">
        {count} selected
      </b>
      <span className="text-[13px] text-muted-foreground">{message}</span>
      <div className="flex-1" />
      <button type="button" className={BUTTON} onClick={onClear}>
        Clear
      </button>
      {deletable > 0 && (
        <button
          ref={ref}
          type="button"
          onClick={onDelete}
          className="inline-flex min-h-9 items-center justify-center gap-2 rounded-lg border border-destructive bg-destructive px-3.5 font-medium text-white hover:bg-destructive/90 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary"
        >
          <Trash2 className="size-3.5" aria-hidden="true" />
          Delete {plural(deletable, "document")}
        </button>
      )}
    </div>
  );
}
