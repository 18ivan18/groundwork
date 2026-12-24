import { Check, CircleAlert, TriangleAlert } from "lucide-react";
import { useMemo, useState } from "react";

import { ApprovalCard } from "@/components/ApprovalCard";
import { CitationChip } from "@/components/CitationChip";
import { Button } from "@/components/ui/button";
import { parseAnswer } from "@/lib/citations";
import { passageLabel, plural } from "@/lib/format";

import { AgentSteps } from "./AgentSteps";
import { isInProgress, type Turn } from "./turns";

interface TurnViewProps {
  turn: Turn;
  onSelectSource: (turnKey: string, sourceId: number) => void;
  onRetry: (turn: Turn) => void;
  onApprove: (turn: Turn, draft: Record<string, string>) => Promise<void>;
  onReject: (turn: Turn, reason: string) => Promise<void>;
}

/** One question and what came back for it. */
export function TurnView({ turn, onSelectSource, onRetry, onApprove, onReject }: TurnViewProps) {
  return (
    <>
      {turn.question && (
        <p className="max-w-[75%] self-end rounded-[14px_14px_4px_14px] bg-primary px-3.5 py-2.5 text-[15px] whitespace-pre-wrap text-primary-foreground">
          {turn.question}
        </p>
      )}
      {turn.rewrite && turn.rewrite !== turn.question && (
        <p className="-mt-3 self-end text-xs text-muted-foreground">
          Searched as: “{turn.rewrite}”
        </p>
      )}
      {turn.routeReason && (
        <p className="text-xs text-muted-foreground">Routed to the agent: {turn.routeReason}</p>
      )}
      {turn.steps && turn.steps.length > 0 && (
        <AgentSteps
          steps={turn.steps}
          running={isInProgress(turn)}
          paused={turn.status === "paused"}
        />
      )}
      {turn.approvals.map((approval, index) => (
        <ApprovalCard
          key={index}
          approval={approval}
          onApprove={(draft) => onApprove(turn, draft)}
          onReject={(reason) => onReject(turn, reason)}
        />
      ))}
      <TurnBody turn={turn} onSelectSource={onSelectSource} onRetry={onRetry} />
    </>
  );
}

function TurnBody({
  turn,
  onSelectSource,
  onRetry,
}: Pick<TurnViewProps, "turn" | "onSelectSource" | "onRetry">) {
  switch (turn.status) {
    case "searching":
      return (
        <article aria-label="Answer, searching" aria-busy="true" className={ANSWER}>
          <p role="status" className="text-[15px] text-muted-foreground">
            {turn.steps ? "Working on it…" : "Searching your documents…"}
          </p>
        </article>
      );
    case "writing":
      return <Preview text={turn.preview} />;
    // The approval's card says all there is to say.
    case "paused":
    case "rejected":
      return null;
    case "answered":
      return <Answer turn={turn} onSelectSource={onSelectSource} />;
    case "refused":
      return <Refusal turn={turn} />;
    case "failed":
      return (
        <div
          role="alert"
          className="flex items-start gap-2.5 rounded-lg border border-error-border bg-error-bg px-3.5 py-3 text-[13px] text-error-fg"
        >
          <TriangleAlert aria-hidden="true" className="mt-0.5 size-4 flex-none" />
          <div>
            <b>The answer was interrupted.</b>{" "}
            {turn.approvals.length > 0 ? (
              // Asking again would draft it again, and the server finishes the run by itself.
              "What you approved was created. Open the conversation again to see the answer."
            ) : (
              <>
                {turn.error} <RetryLink onClick={() => onRetry(turn)} />
              </>
            )}
          </div>
        </div>
      );
    case "stopped":
      return (
        <p className="text-[13px] text-muted-foreground">
          You stopped this answer. <RetryLink onClick={() => onRetry(turn)} />
        </p>
      );
    case "unanswered":
      return <p className="text-[13px] text-muted-foreground">No answer was saved for this question.</p>;
  }
}

const ANSWER = "flex flex-col gap-3 rounded-xl border bg-card px-5 py-[18px]";

function RetryLink({ onClick }: { onClick: () => void }) {
  return (
    <button
      type="button"
      onClick={onClick}
      className="inline-flex min-h-9 items-center font-medium text-primary underline hover:text-primary/80"
    >
      Try again
    </button>
  );
}

/** The model's text as it streams, before its citations are checked. */
function Preview({ text }: { text: string }) {
  // Citation numbers are shown faded: they are not links until the answer is checked.
  const pieces = text.split(/\[(\d+)\]/);
  return (
    <article aria-label="Answer, streaming" aria-busy="true" className={ANSWER}>
      <p data-testid="answer-preview" className="text-[15px] leading-[1.7] whitespace-pre-wrap">
        {pieces.map((piece, index) =>
          index % 2 === 0 ? (
            piece
          ) : (
            <span
              key={index}
              className="mx-0.5 inline-flex h-[22px] min-w-[22px] items-center justify-center rounded-[5px] bg-chip px-[5px] align-[2px] font-mono text-xs font-semibold text-primary opacity-55"
            >
              {piece}
            </span>
          ),
        )}
        <span
          aria-hidden="true"
          className="ml-0.5 inline-block h-4 w-2 animate-pulse bg-primary align-[-2px]"
        />
      </p>
      <p className="self-start rounded-full bg-chip px-2.5 py-1 text-xs text-primary">
        Writing… citations are checked when the answer is complete
      </p>
    </article>
  );
}

function Answer({ turn, onSelectSource }: Pick<TurnViewProps, "turn" | "onSelectSource">) {
  const { answer, sources, run } = turn;
  const [copied, setCopied] = useState<"idle" | "copied" | "failed">("idle");
  const paragraphs = useMemo(
    () => parseAnswer(answer, new Set(sources.map((source) => source.id))),
    [answer, sources],
  );

  async function copy() {
    try {
      await navigator.clipboard.writeText(answer);
      setCopied("copied");
    } catch {
      setCopied("failed");
    }
  }

  return (
    <article aria-label="Answer" className={ANSWER}>
      {paragraphs.map((parts, paragraphIndex) => (
        <p key={paragraphIndex} className="text-[15px] leading-[1.7]">
          {parts.map((part, partIndex) =>
            part.kind === "text" ? (
              part.text
            ) : (
              <CitationChip
                key={partIndex}
                id={part.id}
                onSelect={(id) => onSelectSource(turn.key, id)}
              />
            ),
          )}
        </p>
      ))}
      <div className="flex flex-wrap items-center gap-2 text-xs">
        {sources.length > 0 && (
          <span className="inline-flex items-center gap-1.5 rounded-full bg-success-bg px-2.5 py-1 font-medium text-success-fg">
            <Check aria-hidden="true" className="size-3.5" />
            {plural(sources.length, "citation")} checked
          </span>
        )}
        {run?.cached && (
          <span className="rounded-full bg-secondary px-2.5 py-1 text-secondary-foreground">
            From the answer cache
          </span>
        )}
        {run && (
          <span className="font-mono text-muted-foreground">
            {[
              run.prompt_version,
              turn.steps && plural(turn.steps.length, "step") + " with tools",
              run.model,
              `${((run.timings_ms.retrieval + run.timings_ms.generation) / 1000).toFixed(1)} s`,
            ]
              .filter(Boolean)
              .join(" · ")}
          </span>
        )}
      </div>
      <div className="flex flex-wrap gap-2">
        <Button variant="outline" size="sm" onClick={() => void copy()}>
          {{ idle: "Copy", copied: "Copied", failed: "Copy failed" }[copied]}
        </Button>
      </div>
      {turn.retrieved.length > 0 && <RetrievedList turn={turn} />}
    </article>
  );
}

function RetrievedList({ turn }: { turn: Turn }) {
  const cited = new Map(turn.sources.map((source) => [source.chunk_id, source.id]));
  return (
    <details className="text-[13px]">
      <summary className="min-h-6 cursor-pointer font-medium">
        Retrieval details · {plural(turn.retrieved.length, "passage")}
      </summary>
      <ol className="mt-2 flex flex-col gap-1 text-muted-foreground">
        {turn.retrieved.map((passage) => (
          <li key={passage.chunk_id} className="flex justify-between gap-2">
            <span>{passageLabel(passage)}</span>
            <span className="font-mono">
              {cited.has(passage.chunk_id) ? `[${cited.get(passage.chunk_id)}]` : "not cited"}
            </span>
          </li>
        ))}
      </ol>
    </details>
  );
}

const NOT_COVERED = "The documents you can see don't cover this.";

/** What each refusal code from the API means, in words (18-states.html). */
const REFUSALS: Record<string, { title: string; detail: string } | undefined> = {
  gate: {
    title: NOT_COVERED,
    detail: "Nothing you can see came close enough to the question to answer it.",
  },
  model: {
    title: NOT_COVERED,
    detail: "The closest passages were read, and none of them answers the question.",
  },
  no_citations: {
    title: "This answer couldn't be checked.",
    detail:
      "The model's reply didn't cite the passages it was given, so it isn't shown. Asking again may work.",
  },
  step_limit: {
    title: "The agent stopped before it had an answer.",
    detail: "It reached its limit of steps. A narrower question may work.",
  },
  token_budget: {
    title: "The agent stopped before it had an answer.",
    detail: "It read as much as one question allows. A narrower question may work.",
  },
  timeout: {
    title: "The agent stopped before it had an answer.",
    detail: "It ran out of time. Asking again, or a narrower question, may work.",
  },
};
const UNKNOWN_REFUSAL = {
  title: NOT_COVERED,
  detail: "No answer could be written from the documents you can see.",
};

/** The gate refused, the model found the passages don't answer it, or its reply cited nothing.
 * The code itself is never shown: one this screen doesn't know gets a general sentence. */
function Refusal({ turn }: { turn: Turn }) {
  const code = turn.refusal;
  const known = code !== null && Object.hasOwn(REFUSALS, code) ? REFUSALS[code] : undefined;
  const { title, detail } = known ?? UNKNOWN_REFUSAL;
  return (
    <article aria-label="No answer" className={`${ANSWER} border-warning-bg`}>
      <div className="flex flex-wrap items-center gap-2">
        <span className="inline-flex items-center gap-1.5 rounded-full bg-warning-bg px-2.5 py-1 text-xs font-medium text-warning-fg">
          <CircleAlert aria-hidden="true" className="size-3.5" />
          No answer
        </span>
        <b className="text-[15px]">{title}</b>
      </div>
      <p className="text-sm">{detail}</p>
      {turn.retrieved.length > 0 && (
        <div className="flex flex-col gap-1.5">
          <p className="text-[13px] text-muted-foreground">
            Closest passages, so you can check. Try naming the document or the topic.
          </p>
          <ul aria-label="Closest passages" className="flex flex-col gap-1.5">
            {turn.retrieved.map((passage) => (
              <li key={passage.chunk_id} className="rounded-lg bg-muted px-3 py-2 text-[13px]">
                {passageLabel(passage)}
              </li>
            ))}
          </ul>
        </div>
      )}
    </article>
  );
}
