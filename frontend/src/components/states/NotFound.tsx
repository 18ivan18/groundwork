import { Link } from "@tanstack/react-router";

import { BUTTON, CARD } from "./styles";

const PRESETS = {
  page: {
    title: "Page not found",
    description: "The link may be wrong, or the page may have moved.",
    back: { to: "/chat", label: "Back to Chat" },
  },
  document: {
    title: "Document not found",
    description: "It may have been deleted, or the link may be wrong.",
    back: { to: "/library", label: "Back to Library" },
  },
  job: {
    title: "Job not found",
    description: "It may have been removed, or the link may be wrong.",
    back: { to: "/jobs", label: "Back to Jobs" },
  },
} as const;

interface NotFoundProps {
  /** What was asked for. */
  what?: keyof typeof PRESETS;
}

/**
 * Shown the same whether the thing doesn't exist or this user may not see it (rule 8: no
 * existence leaks). Lab and Admin pages render this for non-admins, identical to an unknown URL.
 */
export function NotFound({ what = "page" }: NotFoundProps) {
  const { title, description, back } = PRESETS[what];
  return (
    <div className={`${CARD} flex flex-col gap-3 p-5`}>
      <h1 className="text-base font-semibold">{title}</h1>
      <p className="m-0 text-muted-foreground">{description}</p>
      <Link to={back.to} className={`${BUTTON} self-start`}>
        {back.label}
      </Link>
    </div>
  );
}
