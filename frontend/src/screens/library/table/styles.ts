// The library table's pieces from docs/design/groundwork.css (.chip, .tag, .badge, table.t).

export const CHIP =
  "inline-flex items-center whitespace-nowrap rounded-full bg-secondary px-2 py-0.5 text-xs font-medium text-secondary-foreground";
export const GROUP_CHIP =
  "inline-flex items-center whitespace-nowrap rounded-full bg-chip px-2 py-0.5 font-mono text-[11px] font-medium text-primary";
export const PRIVATE_CHIP =
  "inline-flex items-center whitespace-nowrap rounded-full border border-dashed border-input bg-muted px-2 py-0.5 font-mono text-[11px] font-medium text-secondary-foreground";
export const TAG =
  "inline-block min-w-9 rounded bg-secondary px-1.5 py-0.5 text-center font-mono text-[11px] font-semibold text-secondary-foreground";

const BADGE =
  "inline-flex min-h-6 items-center gap-1.5 whitespace-nowrap rounded-md px-2 py-0.5 text-xs font-semibold";
export const BADGE_OK = `${BADGE} bg-success-bg text-success-fg`;
export const BADGE_INFO = `${BADGE} bg-chip text-primary`;
export const BADGE_ERROR = `${BADGE} border border-error-border bg-error-bg text-error-fg`;

export const TH =
  "whitespace-nowrap border-b bg-card px-3 py-2.5 text-left text-[11px] font-semibold uppercase tracking-[.05em] text-muted-foreground";
export const TD = "border-b px-3 py-1.5 align-middle";

/** The filter bar's selects and search box: 36px high (.select, .input). */
export const FIELD =
  "min-h-9 rounded-lg border border-input bg-card px-2.5 text-sm text-foreground focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-primary";

/** A 36px hit area around a 16px checkbox. */
export const CHECK_LABEL = "flex size-9 cursor-pointer items-center justify-center";
export const CHECK = "size-4 cursor-pointer accent-primary";
