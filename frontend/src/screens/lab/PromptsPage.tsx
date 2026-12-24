import { useQuery } from "@tanstack/react-query";
import { getRouteApi, Link } from "@tanstack/react-router";
import { FileText } from "lucide-react";
import { useId, useState, type ReactNode } from "react";

import { listPrompts } from "@/api/client";
import { queryKeys } from "@/api/queryKeys";
import type { PromptFamily } from "@/api/types";
import { PageHeader } from "@/components/PageHeader";
import { CARD, EmptyState, ErrorBanner, LoadingLines } from "@/components/states";

import { diffLines } from "./evals";
import { BADGE_OK, FIELD_LABEL, INPUT } from "./styles";

const route = getRouteApi("/lab/prompts");

const LINE = {
  same: { className: "", sign: " ", label: null },
  added: { className: "bg-success-bg", sign: "+", label: "Added: " },
  removed: { className: "bg-error-bg", sign: "−", label: "Removed: " },
} as const;

function PromptView({ family }: { family: PromptFamily }) {
  const ids = useId();
  const newest = family.versions[0].version;
  const [shown, setShown] = useState(newest);
  const [against, setAgainst] = useState<number | null>(null);
  const find = (version: number | null) => family.versions.find((v) => v.version === version);
  const current = find(shown) ?? family.versions[0];
  const base = find(against);
  const lines = base
    ? diffLines(base.text, current.text)
    : current.text.split("\n").map((text) => ({ kind: "same" as const, text }));
  return (
    <>
      <div className="flex flex-wrap items-end gap-3">
        <div className="flex flex-col gap-1.5">
          <label htmlFor={`${ids}-shown`} className={FIELD_LABEL}>
            Version
          </label>
          <select
            id={`${ids}-shown`}
            className={INPUT}
            value={shown}
            onChange={(event) => setShown(Number(event.target.value))}
          >
            {family.versions.map((v) => (
              <option key={v.version} value={v.version}>
                v{v.version}
                {v.version === newest ? " (in use)" : ""}
              </option>
            ))}
          </select>
        </div>
        <div className="flex flex-col gap-1.5">
          <label htmlFor={`${ids}-against`} className={FIELD_LABEL}>
            Compare with
          </label>
          <select
            id={`${ids}-against`}
            className={INPUT}
            value={against ?? ""}
            onChange={(event) => setAgainst(event.target.value ? Number(event.target.value) : null)}
          >
            <option value="">nothing</option>
            {family.versions
              .filter((v) => v.version !== shown)
              .map((v) => (
                <option key={v.version} value={v.version}>
                  v{v.version}
                </option>
              ))}
          </select>
        </div>
        {shown === newest && <span className={BADGE_OK}>In use</span>}
      </div>
      <p className="text-sm text-muted-foreground">{current.description}</p>
      <section className={`${CARD} overflow-x-auto p-3.5`} aria-label={`${family.name} v${shown}`}>
        {lines.map((line, position) => {
          const style = LINE[line.kind];
          return (
            <div
              key={position}
              className={`grid grid-cols-[18px_1fr] font-mono text-[13px] leading-relaxed ${style.className}`}
            >
              <span aria-hidden="true">{style.sign}</span>
              <span className="whitespace-pre-wrap">
                {style.label && <span className="sr-only">{style.label}</span>}
                {line.text || " "}
              </span>
            </div>
          );
        })}
      </section>
    </>
  );
}

/** Every prompt version and what changed (docs/design/14-lab-prompts.html). Read-only. */
export function PromptsPage() {
  const search = route.useSearch();
  const prompts = useQuery({
    queryKey: queryKeys.lab.prompts(),
    queryFn: listPrompts,
    staleTime: Infinity,
  });

  let body: ReactNode;
  if (prompts.isPending) {
    body = <LoadingLines label="Loading prompts" />;
  } else if (prompts.isError) {
    body = <ErrorBanner error={prompts.error} onRetry={() => void prompts.refetch()} />;
  } else if (prompts.data.length === 0) {
    body = <EmptyState icon={<FileText />} title="No prompts" description="backend/prompts/ is empty." />;
  } else {
    const family = prompts.data.find((p) => p.name === search.name) ?? prompts.data[0];
    body = (
      <>
        <nav aria-label="Prompts" className="flex flex-wrap gap-1 border-b">
          {prompts.data.map((p) => (
            <Link
              key={p.name}
              to="/lab/prompts"
              search={{ name: p.name }}
              aria-current={p.name === family.name ? "page" : undefined}
              className={`border-b-2 px-3 py-2 text-sm font-medium ${
                p.name === family.name
                  ? "border-primary text-primary"
                  : "border-transparent text-muted-foreground"
              }`}
            >
              {p.name}
            </Link>
          ))}
        </nav>
        <PromptView key={family.name} family={family} />
      </>
    );
  }
  return (
    <>
      <PageHeader
        title="Prompts"
        description="Read-only: a prompt changes through a pull request, as a new version. Scores per version are in docs/PROMPTS.md."
      />
      {body}
    </>
  );
}
