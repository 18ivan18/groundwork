import type { ReactNode } from "react";

import { CARD } from "./styles";

interface EmptyStateProps {
  /** An icon, aria-hidden. */
  icon?: ReactNode;
  title: string;
  description?: ReactNode;
  /** Usually the one thing to do next, such as an "Upload documents" button. */
  action?: ReactNode;
}

/** Nothing here yet, such as an empty library (18-states.html, "Library · empty"). */
export function EmptyState({ icon, title, description, action }: EmptyStateProps) {
  return (
    <div className={`${CARD} flex flex-col items-center gap-3 px-5 py-10 text-center`}>
      {icon && (
        <span aria-hidden="true" className="text-muted-foreground [&_svg]:size-7">
          {icon}
        </span>
      )}
      <h2 className="text-base font-semibold">{title}</h2>
      {description && <p className="m-0 max-w-[340px] text-muted-foreground">{description}</p>}
      {action}
    </div>
  );
}
