/** A citation chip whose document has been deleted: dashed and greyed. */
export function DeletedCitation({ number }: { number: number }) {
  return (
    <span
      title="Source deleted"
      className="inline-flex h-[22px] min-w-[22px] items-center justify-center rounded-[5px] border border-dashed border-input bg-muted px-[5px] align-[2px] font-mono text-xs font-semibold text-muted-foreground"
    >
      {number}
    </span>
  );
}

interface SourceDeletedCardProps {
  number: number;
  /** The passage as it was kept with the answer. */
  excerpt: string;
  /** When the document was deleted, already formatted, if known. */
  deletedOn?: string;
}

/** The source card of an old answer whose document has since been deleted (18-states.html). */
export function SourceDeletedCard({ number, excerpt, deletedOn }: SourceDeletedCardProps) {
  return (
    <div className="flex flex-col gap-2 rounded-[10px] border bg-card p-3.5 opacity-80">
      <div className="flex items-center gap-3">
        <DeletedCitation number={number} />
        <b className="min-w-0 flex-1">Source deleted</b>
      </div>
      <p className="m-0 rounded-lg bg-muted p-3 text-[13.5px] leading-relaxed text-secondary-foreground">
        {excerpt}
      </p>
      <span className="text-xs text-muted-foreground">
        Kept from when the answer was written.
        {deletedOn ? ` The document was deleted on ${deletedOn}.` : " The document has been deleted."}
      </span>
    </div>
  );
}
