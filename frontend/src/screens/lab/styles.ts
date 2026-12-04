// The lab screens' pieces from docs/design/groundwork.css (.field, .badge, table.t, .chunk, .rank).

export const FIELD = "flex min-w-0 flex-col gap-1.5";
export const FIELD_LABEL = "text-[13px] font-medium";
export const INPUT =
  "min-h-9 w-full rounded-lg border border-input bg-card px-2.5 text-sm text-foreground focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-primary";

const BADGE =
  "inline-flex items-center gap-[5px] rounded-md px-2 py-0.5 text-xs font-semibold whitespace-nowrap";
export const BADGE_OK = `${BADGE} bg-success-bg text-success-fg`;
export const BADGE_INFO = `${BADGE} bg-chip text-primary`;
export const BADGE_NEUTRAL = `${BADGE} bg-secondary text-secondary-foreground`;
export const BADGE_ERROR = `${BADGE} border border-error-border bg-error-bg text-error-fg`;

export const TH =
  "border-b bg-card px-3 py-2.5 text-left text-[11px] font-semibold tracking-[0.05em] whitespace-nowrap text-muted-foreground uppercase";
export const TD = "border-b px-3 py-2.5 align-middle group-last:border-b-0";

export const CHIP =
  "inline-flex items-center whitespace-nowrap rounded-full bg-secondary px-2 py-0.5 text-xs font-medium text-secondary-foreground";

/** A message the server sent back for a form. */
export const FORM_ERROR =
  "rounded-lg border border-error-border bg-error-bg px-3 py-2 text-sm text-error-fg";
