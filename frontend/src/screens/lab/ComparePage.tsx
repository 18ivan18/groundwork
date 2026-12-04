import { useQuery } from "@tanstack/react-query";
import { getRouteApi, Link } from "@tanstack/react-router";
import { Columns2 } from "lucide-react";
import { useId, useState, type FormEvent, type ReactNode } from "react";

import { compareIndexes, getUsers } from "@/api/client";
import { queryKeys } from "@/api/queryKeys";
import type { CompareMode, ComparePassage, CompareRequest, CompareSide, LabIndex } from "@/api/types";
import { useCurrentUser } from "@/app/user";
import { PageHeader } from "@/components/PageHeader";
import { CARD, EmptyState, ErrorBanner, LoadingLines, PRIMARY_BUTTON } from "@/components/states";
import { COMPARE_MODES, type CompareSearch } from "@/routes/labSearch";

import { evidenceLine, rankMoves, type RankMove } from "./compare";
import { isSearchable } from "./indexes";
import { FIELD, FIELD_LABEL, INPUT } from "./styles";
import { useLabIndexes } from "./useLabIndexes";

const route = getRouteApi("/lab/compare");

const MODE_LABELS: Record<CompareMode, string> = {
  reranked: "Re-ranked",
  hybrid: "Hybrid",
  dense: "Dense",
  sparse: "BM25",
};

/** The indexes a comparison starts from: the active one against another that can be searched. */
function defaultPair(indexes: LabIndex[]): { a?: number; b?: number } {
  const searchable = indexes.filter(isSearchable);
  const a = searchable.find((index) => index.is_active) ?? searchable[0];
  const b = searchable.find((index) => index.id !== a?.id) ?? a;
  return { a: a?.id, b: b?.id };
}

function retrievalLine(passage: ComparePassage): string {
  const rank = (value: number | null) => (value === null ? "—" : String(value));
  const parts = [
    `dense ${rank(passage.dense_rank)}`,
    `bm25 ${rank(passage.sparse_rank)}`,
    `rrf ${passage.rrf_score.toFixed(4)}`,
  ];
  if (passage.rerank_rank !== null) parts.push(`rr ${passage.rerank_rank}`);
  return parts.join(" · ");
}

function Move({ move }: { move: RankMove }) {
  const base = "font-mono text-xs whitespace-nowrap";
  switch (move.kind) {
    case "new":
      return <span className={`${base} text-muted-foreground`}>new</span>;
    case "same":
      return (
        <span className={`${base} text-muted-foreground`} aria-label={`Same rank as in A`}>
          =
        </span>
      );
    case "up":
      return (
        <span className={`${base} text-success-fg`} aria-label={`Up ${move.by} from rank ${move.from}`}>
          ↑{move.by}
        </span>
      );
    case "down":
      return (
        <span className={`${base} text-muted-foreground`} aria-label={`Down ${move.by} from rank ${move.from}`}>
          ↓{move.by}
        </span>
      );
  }
}

function PassageRow({
  passage,
  move,
  chunkLink,
}: {
  passage: ComparePassage;
  move: RankMove | null;
  chunkLink: { a: number; b: number };
}) {
  return (
    <li
      className={`grid grid-cols-[34px_1fr_auto] items-start gap-2.5 border-b px-3 py-2.5 last:border-b-0 ${
        passage.evidence ? "bg-success-bg" : ""
      }`}
    >
      <span className="font-mono text-[13px] font-semibold text-secondary-foreground">{passage.rank}</span>
      <div className="min-w-0">
        <div className="flex flex-wrap items-center gap-2">
          <span className="font-medium">{passage.title}</span>
          {passage.evidence && (
            <span className="rounded-md bg-success-fg px-1.5 py-px text-[11px] font-semibold text-white">
              Evidence
            </span>
          )}
        </div>
        {passage.section && <div className="text-xs text-muted-foreground">{passage.section}</div>}
        <div className="font-mono text-xs text-muted-foreground">{retrievalLine(passage)}</div>
        <details className="mt-1 text-[13px]">
          <summary className="cursor-pointer text-xs text-primary">Passage</summary>
          <p className="mt-1 whitespace-pre-wrap">{passage.excerpt}</p>
          <p className="mt-1 font-mono text-[11px] text-muted-foreground">
            {passage.collection} · characters {passage.char_start}–{passage.char_end} ·{" "}
            <Link
              to="/lab/chunks"
              search={{ doc: passage.document_id, ...chunkLink }}
              className="text-primary underline-offset-2 hover:underline"
            >
              View chunks side by side
            </Link>
          </p>
        </details>
      </div>
      <span>{move && <Move move={move} />}</span>
    </li>
  );
}

function SideColumn({
  label,
  side,
  moves,
  patternGiven,
  chunkLink,
}: {
  label: "A" | "B";
  side: CompareSide;
  moves: RankMove[] | null;
  patternGiven: boolean;
  chunkLink: { a: number; b: number };
}) {
  const heading = `${label} · ${side.name}`;
  const headingId = useId();
  const meta = [
    evidenceLine(side.evidence_rank, patternGiven),
    side.best_similarity === null ? null : `similarity ${side.best_similarity.toFixed(2)}`,
    `${side.latency_ms} ms`,
  ]
    .filter(Boolean)
    .join(" · ");
  return (
    <section aria-labelledby={headingId} className={`${CARD} min-w-0`}>
      <div className="flex flex-wrap items-center justify-between gap-2 border-b px-3.5 py-3">
        <h2 id={headingId} className="font-semibold">
          {heading}
        </h2>
        <span className="font-mono text-xs text-muted-foreground">{meta}</span>
      </div>
      {side.passages.length === 0 ? (
        <p className="px-3.5 py-3 text-sm text-muted-foreground">Nothing found for this user.</p>
      ) : (
        <ol>
          {side.passages.map((passage, position) => (
            <PassageRow
              key={`${passage.document_id}:${passage.char_start}`}
              passage={passage}
              move={moves ? moves[position] : null}
              chunkLink={chunkLink}
            />
          ))}
        </ol>
      )}
    </section>
  );
}

type Draft = Partial<Record<"q" | "as" | "mode" | "a" | "b" | "evidence", string>>;

function CompareForm({
  search,
  indexes,
  defaults,
  onSubmit,
}: {
  search: CompareSearch;
  indexes: LabIndex[];
  defaults: { a?: number; b?: number; as: string };
  onSubmit: (search: CompareSearch) => void;
}) {
  const ids = useId();
  const users = useQuery({ queryKey: queryKeys.users(), queryFn: getUsers, staleTime: Infinity });
  // Only what the admin changed; the rest comes from the URL, then the defaults.
  const [draft, setDraft] = useState<Draft>({});
  const value = {
    q: draft.q ?? search.q ?? "",
    as: draft.as ?? search.as ?? defaults.as,
    mode: draft.mode ?? search.mode ?? "reranked",
    a: draft.a ?? String(search.a ?? defaults.a ?? ""),
    b: draft.b ?? String(search.b ?? defaults.b ?? ""),
    evidence: draft.evidence ?? search.evidence ?? "",
  };
  const searchable = indexes.filter(isSearchable);
  const set = (key: keyof Draft) => (event: { target: { value: string } }) =>
    setDraft((current) => ({ ...current, [key]: event.target.value }));

  function submit(event: FormEvent) {
    event.preventDefault();
    onSubmit({
      q: value.q.trim(),
      as: value.as,
      mode: value.mode as CompareMode,
      a: Number(value.a),
      b: Number(value.b),
      evidence: value.evidence.trim() || undefined,
    });
  }

  const indexSelect = (key: "a" | "b", label: string) => (
    <div className={`${FIELD} flex-1 basis-[220px]`}>
      <label htmlFor={`${ids}-${key}`} className={FIELD_LABEL}>
        {label}
      </label>
      <select id={`${ids}-${key}`} required className={INPUT} value={value[key]} onChange={set(key)}>
        {searchable.map((index) => (
          <option key={index.id} value={index.id}>
            {index.name}
            {index.is_active ? " (active)" : ""}
          </option>
        ))}
      </select>
    </div>
  );

  return (
    <form aria-label="Compare indexes" onSubmit={submit} className={`${CARD} flex flex-col gap-3 p-[18px]`}>
      <div className="flex flex-wrap gap-3">
        <div className={`${FIELD} flex-1 basis-[320px]`}>
          <label htmlFor={`${ids}-q`} className={FIELD_LABEL}>
            Question
          </label>
          <input id={`${ids}-q`} required className={INPUT} value={value.q} onChange={set("q")} />
        </div>
        <div className={`${FIELD} flex-[0_0_170px]`}>
          <label htmlFor={`${ids}-as`} className={FIELD_LABEL}>
            Run as
          </label>
          <select id={`${ids}-as`} className={INPUT} value={value.as} onChange={set("as")}>
            {(users.data ?? [{ user_id: value.as, display_name: value.as }]).map((user) => (
              <option key={user.user_id} value={user.user_id}>
                {user.display_name}
              </option>
            ))}
          </select>
        </div>
        <div className={`${FIELD} flex-[0_0_150px]`}>
          <label htmlFor={`${ids}-mode`} className={FIELD_LABEL}>
            Mode
          </label>
          <select id={`${ids}-mode`} className={INPUT} value={value.mode} onChange={set("mode")}>
            {COMPARE_MODES.map((mode) => (
              <option key={mode} value={mode}>
                {MODE_LABELS[mode]}
              </option>
            ))}
          </select>
        </div>
      </div>
      <div className="flex flex-wrap items-end gap-3">
        {indexSelect("a", "Index A")}
        {indexSelect("b", "Index B")}
        <div className={`${FIELD} flex-1 basis-[240px]`}>
          <label htmlFor={`${ids}-evidence`} className={FIELD_LABEL}>
            Evidence pattern (optional)
          </label>
          <input
            id={`${ids}-evidence`}
            className={`${INPUT} font-mono`}
            value={value.evidence}
            onChange={set("evidence")}
          />
        </div>
        <button type="submit" className={PRIMARY_BUTTON} disabled={searchable.length === 0}>
          Compare
        </button>
      </div>
    </form>
  );
}

/** One question against two indexes (docs/design/10-lab-compare.html). */
export function ComparePage() {
  const search = route.useSearch();
  const navigate = route.useNavigate();
  const { userId } = useCurrentUser();
  const indexes = useLabIndexes();
  const defaults = { ...defaultPair(indexes.data ?? []), as: userId };

  const a = search.a ?? defaults.a;
  const b = search.b ?? defaults.b;
  const request: CompareRequest | null =
    search.q && a !== undefined && b !== undefined
      ? {
          question: search.q,
          as_user: search.as ?? defaults.as,
          mode: search.mode ?? "reranked",
          index_a: a,
          index_b: b,
          ...(search.evidence ? { evidence: search.evidence } : {}),
        }
      : null;
  const comparison = useQuery({
    queryKey: queryKeys.lab.compare(request as CompareRequest),
    queryFn: () => compareIndexes(request as CompareRequest),
    enabled: request !== null,
    staleTime: Infinity,
  });

  let results: ReactNode = null;
  if (request === null) {
    results = (
      <EmptyState
        icon={<Columns2 />}
        title="Ask a question to compare"
        description="Both indexes are searched with the chosen user's access."
      />
    );
  } else if (comparison.isPending) {
    results = <LoadingLines label="Comparing" />;
  } else if (comparison.isError) {
    results = <ErrorBanner error={comparison.error} onRetry={() => void comparison.refetch()} />;
  } else {
    const { a: sideA, b: sideB } = comparison.data;
    const chunkLink = { a: sideA.index_id, b: sideB.index_id };
    const patternGiven = Boolean(request.evidence);
    results = (
      <div className="grid gap-4 lg:grid-cols-2">
        <SideColumn label="A" side={sideA} moves={null} patternGiven={patternGiven} chunkLink={chunkLink} />
        <SideColumn
          label="B"
          side={sideB}
          moves={rankMoves(sideA.passages, sideB.passages)}
          patternGiven={patternGiven}
          chunkLink={chunkLink}
        />
      </div>
    );
  }

  return (
    <>
      <PageHeader
        title="Compare indexes"
        description="Run one question against two indexes and see how the ranking changes."
      />
      {indexes.isError ? (
        <ErrorBanner error={indexes.error} onRetry={() => void indexes.refetch()} />
      ) : (
        <CompareForm
          // A new URL (a link, back) starts the form again from it.
          key={JSON.stringify(search)}
          search={search}
          indexes={indexes.data ?? []}
          defaults={defaults}
          onSubmit={(next) => void navigate({ search: next })}
        />
      )}
      {results}
      {request && comparison.isSuccess && (
        <p className="text-xs text-muted-foreground">
          Arrows show each passage&apos;s move from A to B, matched by document and character overlap.
          Green rows match the evidence pattern.
        </p>
      )}
    </>
  );
}
