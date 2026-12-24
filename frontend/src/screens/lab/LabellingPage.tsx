import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { getRouteApi, Link } from "@tanstack/react-router";
import { Tag } from "lucide-react";
import { useEffect, useId, useRef, useState, type ReactNode } from "react";

import { getLabelQueue, saveLabel } from "@/api/client";
import { queryKeys } from "@/api/queryKeys";
import type { LabelClaim, LabelFailure, LabelRequest } from "@/api/types";
import { PageHeader } from "@/components/PageHeader";
import {
  BUTTON,
  CARD,
  EmptyState,
  ErrorBanner,
  LoadingLines,
  PRIMARY_BUTTON,
} from "@/components/states";

import { CLAIM_LABELS, FAILURE_LABELS, labelText, refusalText, scoreText, typeText } from "./evals";
import { FIELD_LABEL, FORM_ERROR, INPUT } from "./styles";

const route = getRouteApi("/lab/labelling");

interface Item {
  key: string;
  request: Pick<LabelRequest, "kind" | "run" | "question_id" | "claim">;
  label: string | null;
  note: string;
}

const claimItem = (claim: LabelClaim): Item => ({
  key: `${claim.run}/${claim.question_id}/${claim.claim}`,
  request: { kind: "claim", run: claim.run, question_id: claim.question_id, claim: claim.claim },
  label: claim.label,
  note: claim.note,
});

const failureItem = (failure: LabelFailure): Item => ({
  key: `${failure.run}/${failure.question_id}`,
  request: { kind: "failure", run: failure.run, question_id: failure.question_id },
  label: failure.label,
  note: failure.note,
});

/** True while the person is typing, when a digit is text and not a choice. */
function isTyping(target: EventTarget | null): boolean {
  return target instanceof HTMLElement && target.closest("input, textarea, select") !== null;
}

/**
 * The labels as radio buttons, a note, and save. The number keys choose, Enter saves and moves
 * on. Mount it with the item's key, so each item starts from its own label.
 */
function LabelForm({
  item,
  options,
  legend,
  onSkip,
  onSaved,
}: {
  item: Item;
  options: Record<string, string>;
  legend: string;
  onSkip: () => void;
  onSaved: () => void;
}) {
  const queryClient = useQueryClient();
  const [label, setLabel] = useState(item.label);
  const [note, setNote] = useState(item.note);
  const noteId = useId();
  const groupName = useId();
  const choices = useRef<HTMLFieldSetElement>(null);
  const save = useMutation({
    mutationFn: (chosen: string) => saveLabel({ ...item.request, label: chosen, note }),
    onSuccess: async () => {
      await queryClient.invalidateQueries({ queryKey: queryKeys.lab.labels() });
      void queryClient.invalidateQueries({ queryKey: queryKeys.lab.evals() });
      onSaved();
    },
  });

  useEffect(() => {
    const values = Object.keys(options);
    function choose(event: KeyboardEvent) {
      const radio = event.target instanceof HTMLInputElement && event.target.type === "radio";
      if (event.altKey || event.ctrlKey || event.metaKey) return;
      if (isTyping(event.target) && !radio) return;
      const value = values[Number(event.key) - 1];
      if (!value) return;
      setLabel(value);
      // Enter saves only from inside the form.
      choices.current?.querySelector<HTMLInputElement>(`input[value="${value}"]`)?.focus();
    }
    window.addEventListener("keydown", choose);
    return () => window.removeEventListener("keydown", choose);
  }, [options]);

  return (
    <form
      className="flex flex-col gap-3"
      onSubmit={(event) => {
        event.preventDefault();
        if (label && !save.isPending) save.mutate(label);
      }}
    >
      <fieldset ref={choices} className="flex flex-wrap gap-2">
        <legend className={`${FIELD_LABEL} mb-1.5`}>{legend}</legend>
        {Object.entries(options).map(([value, text], position) => (
          <label
            key={value}
            className={`${BUTTON} cursor-pointer has-focus-visible:outline-2 has-focus-visible:outline-offset-2 has-focus-visible:outline-primary ${
              label === value ? "border-primary bg-chip text-primary" : ""
            }`}
          >
            <input
              type="radio"
              className="sr-only"
              name={groupName}
              value={value}
              checked={label === value}
              onChange={() => setLabel(value)}
            />
            <kbd className="font-mono text-xs text-muted-foreground" aria-hidden="true">
              {position + 1}
            </kbd>
            {text}
          </label>
        ))}
      </fieldset>
      <div>
        <label htmlFor={noteId} className={FIELD_LABEL}>
          Note (optional)
        </label>
        <input
          id={noteId}
          className={`${INPUT} mt-1.5`}
          maxLength={2000}
          value={note}
          onChange={(event) => setNote(event.target.value)}
        />
      </div>
      {save.isError && (
        <p role="alert" className={FORM_ERROR}>
          {save.error.message}
        </p>
      )}
      <div className="flex justify-between gap-2">
        <button type="button" className={BUTTON} onClick={onSkip}>
          Skip
        </button>
        <button type="submit" className={PRIMARY_BUTTON} disabled={!label || save.isPending}>
          Save and next
        </button>
      </div>
    </form>
  );
}

function ClaimCard({ claim, form }: { claim: LabelClaim; form: ReactNode }) {
  return (
    <div className="grid items-start gap-4 lg:grid-cols-2">
      <section className={`${CARD} flex flex-col gap-3 p-[18px]`} aria-label="Claim">
        <p className="text-xs text-muted-foreground">
          {claim.run} · {claim.question_id}: {claim.question}
        </p>
        <p className="text-[17px] leading-relaxed">“{claim.claim}”</p>
        {form}
        {claim.judge ? (
          <p className="text-sm text-muted-foreground">
            The judge said <b>{labelText(claim.judge.label).toLowerCase()}</b>: {claim.judge.reason}
          </p>
        ) : (
          <p className="text-xs text-muted-foreground">
            The judge&apos;s verdict is shown once you have labelled the claim, so it can&apos;t
            sway you.
          </p>
        )}
      </section>
      <section className={`${CARD} flex flex-col gap-4 p-[18px]`} aria-label="Cited passages">
        {claim.passages.map((passage) => (
          <div key={passage.id}>
            <p className="text-xs font-medium text-muted-foreground">
              [{passage.id}] {passage.title}
              {passage.section && ` · ${passage.section}`}
            </p>
            <p className="mt-1.5 max-h-[420px] overflow-y-auto text-sm leading-relaxed whitespace-pre-wrap">
              {passage.text}
            </p>
          </div>
        ))}
      </section>
    </div>
  );
}

function FailureCard({ failure, form }: { failure: LabelFailure; form: ReactNode }) {
  return (
    <section className={`${CARD} flex flex-col gap-3 p-[18px]`} aria-label="Failure">
      <p className="text-xs text-muted-foreground">
        {failure.run} · {failure.question_id} · {failure.collection} · {typeText(failure.type)}
      </p>
      <h2 className="text-[17px] font-semibold">{failure.question}</h2>
      <p className="text-sm leading-relaxed whitespace-pre-wrap">
        {failure.refusal ? refusalText(failure.refusal) : failure.answer}
      </p>
      <p className="text-xs text-muted-foreground">
        {failure.missing_facts.length > 0 && (
          <>
            Not stated: <code>{failure.missing_facts.join(", ")}</code> ·{" "}
          </>
        )}
        context recall {scoreText(failure.context_recall)} · suggested:{" "}
        {labelText(failure.suggested).toLowerCase()}
      </p>
      {form}
    </section>
  );
}

function Queue<T>({
  entries,
  toItem,
  options,
  legend,
  noun,
  empty,
  render,
}: {
  entries: T[];
  toItem: (entry: T) => Item;
  options: Record<string, string>;
  legend: string;
  noun: string;
  empty: string;
  render: (entry: T, form: ReactNode) => ReactNode;
}) {
  const items = entries.map(toItem);
  // Null until something is saved or skipped: then the first item without a label.
  const [position, setPosition] = useState<number | null>(null);
  if (items.length === 0) {
    return <EmptyState icon={<Tag />} title={`No ${noun}s to label`} description={empty} />;
  }
  const current = position ?? Math.max(0, items.findIndex((item) => item.label === null));
  const next = () => setPosition((current + 1) % items.length);
  const done = items.filter((item) => item.label !== null).length;
  const item = items[current];
  return (
    <>
      <div className="flex flex-wrap items-center justify-between gap-2 text-sm text-muted-foreground">
        <span role="status">
          {done} of {items.length} {noun}s labelled
        </span>
        <span className="flex items-center gap-2">
          <button
            type="button"
            className={BUTTON}
            onClick={() => setPosition((current - 1 + items.length) % items.length)}
          >
            Previous
          </button>
          {current + 1} / {items.length}
        </span>
      </div>
      {render(
        entries[current],
        <LabelForm
          key={item.key}
          item={item}
          options={options}
          legend={legend}
          onSkip={next}
          onSaved={next}
        />,
      )}
    </>
  );
}

const TAB = "border-b-2 px-3 py-2 text-sm font-medium";

/** Hand labels, for the judge's calibration and for failures (docs/design/13-lab-labelling.html). */
export function LabellingPage() {
  const { tab = "claims" } = route.useSearch();
  const queue = useQuery({ queryKey: queryKeys.lab.labels(), queryFn: getLabelQueue });
  const unlabelled = queue.data?.failures.filter((failure) => failure.label === null).length ?? 0;

  let body: ReactNode;
  if (queue.isPending) {
    body = <LoadingLines label="Loading what there is to label" />;
  } else if (queue.isError) {
    body = <ErrorBanner error={queue.error} onRetry={() => void queue.refetch()} />;
  } else if (tab === "claims") {
    body = (
      <Queue
        key="claims"
        entries={queue.data.claims}
        toItem={claimItem}
        options={CLAIM_LABELS}
        legend="Do the cited passages support the claim?"
        noun="claim"
        empty="Judge an answer run first: eval/run_judge.py judge."
        render={(claim, form) => <ClaimCard claim={claim} form={form} />}
      />
    );
  } else {
    body = (
      <Queue
        key="failures"
        entries={queue.data.failures}
        toItem={failureItem}
        options={FAILURE_LABELS}
        legend="What went wrong first?"
        noun="failure"
        empty="No scored run has a failed answer."
        render={(failure, form) => <FailureCard failure={failure} form={form} />}
      />
    );
  }
  const tabClass = (own: string) =>
    `${TAB} ${tab === own ? "border-primary text-primary" : "border-transparent text-muted-foreground"}`;
  return (
    <>
      <PageHeader
        title="Labelling"
        description="Hand labels calibrate the faithfulness judge and sort failures. Number keys choose, Enter saves."
      />
      <nav aria-label="What to label" className="flex gap-1 border-b">
        <Link
          to="/lab/labelling"
          search={{ tab: "claims" }}
          className={tabClass("claims")}
          aria-current={tab === "claims" ? "page" : undefined}
        >
          Claims
        </Link>
        <Link
          to="/lab/labelling"
          search={{ tab: "failures" }}
          className={tabClass("failures")}
          aria-current={tab === "failures" ? "page" : undefined}
        >
          Failures{unlabelled > 0 && ` · ${unlabelled} unlabelled`}
        </Link>
      </nav>
      {body}
    </>
  );
}
