import { Link } from "@tanstack/react-router";
import { Check, Layers, Plus, X } from "lucide-react";
import { useRef, useState, type ReactNode } from "react";

import type { LabIndex } from "@/api/types";
import { PageHeader } from "@/components/PageHeader";
import { ConfirmDialog } from "@/components/overlays";
import { BUTTON, CARD, EmptyState, ErrorBanner, PRIMARY_BUTTON, TableSkeleton } from "@/components/states";

import {
  chunkerLabel,
  contextLabel,
  costLabel,
  countLabel,
  durationLabel,
  embedderLabel,
} from "./indexes";
import { NewIndexForm } from "./NewIndexForm";
import { BADGE_ERROR, BADGE_INFO, BADGE_NEUTRAL, BADGE_OK, FORM_ERROR, TD, TH } from "./styles";
import { useIndexActions, useLabIndexes } from "./useLabIndexes";

const SMALL_BUTTON = `${BUTTON} min-h-[30px] px-2.5 text-[13px] disabled:cursor-not-allowed disabled:opacity-60`;
const DANGER_BUTTON = `${SMALL_BUTTON} border-error-border text-error-fg hover:bg-error-bg`;

type PendingAction = { kind: "activate" | "retire" | "rebuild" | "delete"; index: LabIndex };

function StatusCell({ index }: { index: LabIndex }) {
  if (index.is_active) {
    return (
      <span className={BADGE_OK}>
        <Check className="size-3.5" aria-hidden="true" />
        Active
      </span>
    );
  }
  switch (index.status) {
    case "building":
      return (
        <span className={BADGE_INFO}>
          <span className="size-1.5 animate-pulse rounded-full bg-primary" aria-hidden="true" />
          Building
        </span>
      );
    case "failed":
      return (
        <div className="flex flex-col items-start gap-1">
          <span className={BADGE_ERROR}>
            <X className="size-3.5" aria-hidden="true" />
            Failed
          </span>
          {index.error && <span className="max-w-[280px] text-xs text-error-fg">{index.error}</span>}
        </div>
      );
    case "ready":
      return (
        <div className="flex flex-col items-start gap-1">
          <span className={BADGE_NEUTRAL}>Ready</span>
          {index.missing_documents > 0 && (
            <span className="max-w-[280px] text-xs text-muted-foreground">
              Lacks {index.missing_documents}{" "}
              {index.missing_documents === 1 ? "document" : "documents"} added since it was built
            </span>
          )}
        </div>
      );
    case "retired":
      return <span className={BADGE_NEUTRAL}>Retired</span>;
  }
}

function Actions({
  index,
  active,
  onAction,
}: {
  index: LabIndex;
  active: LabIndex | undefined;
  onAction: (action: PendingAction) => void;
}) {
  const ready = index.status === "ready" && !index.is_active;
  // The server refuses to activate an index that lacks documents: it is rebuilt instead.
  const behind = ready && index.missing_documents > 0;
  const comparable = index.is_active || index.status === "ready";
  const compareSearch =
    active && active.id !== index.id ? { a: active.id, b: index.id } : { a: index.id };
  return (
    <div className="flex justify-end gap-2">
      {comparable && (
        <Link
          to="/lab/compare"
          search={compareSearch}
          className={SMALL_BUTTON}
          aria-label={`Compare ${index.name}`}
        >
          Compare
        </Link>
      )}
      {ready && (
        <>
          {!behind && (
            <button
              type="button"
              className={SMALL_BUTTON}
              aria-label={`Make ${index.name} active`}
              onClick={() => onAction({ kind: "activate", index })}
            >
              Make active
            </button>
          )}
          <button
            type="button"
            className={SMALL_BUTTON}
            aria-label={`Retire ${index.name}`}
            onClick={() => onAction({ kind: "retire", index })}
          >
            Retire
          </button>
        </>
      )}
      {index.status === "building" && (
        <Link to="/jobs" className={SMALL_BUTTON}>
          View job
        </Link>
      )}
      {(behind || (index.status === "failed" && !index.is_active)) && (
        <button
          type="button"
          className={SMALL_BUTTON}
          aria-label={`Rebuild ${index.name}`}
          onClick={() => onAction({ kind: "rebuild", index })}
        >
          Rebuild
        </button>
      )}
      {(index.status === "retired" || index.status === "failed") && !index.is_active && (
        <button
          type="button"
          className={DANGER_BUTTON}
          aria-label={`Delete ${index.name}`}
          onClick={() => onAction({ kind: "delete", index })}
        >
          Delete
        </button>
      )}
    </div>
  );
}

function IndexesTable({
  indexes,
  onAction,
}: {
  indexes: LabIndex[];
  onAction: (action: PendingAction) => void;
}) {
  const active = indexes.find((index) => index.is_active);
  const num = `${TD} text-right font-mono tabular-nums whitespace-nowrap`;
  return (
    <div className={`${CARD} overflow-x-auto`}>
      <table className="w-full border-collapse text-[13.5px]">
        <thead>
          <tr>
            <th className={TH}>Name</th>
            <th className={TH}>Chunker</th>
            <th className={TH}>Context</th>
            <th className={TH}>Embedder</th>
            <th className={`${TH} text-right`}>Chunks</th>
            <th className={`${TH} text-right`}>Build</th>
            <th className={`${TH} text-right`}>LLM cost</th>
            <th className={`${TH} text-right`} title="Generation: bumped each time it is made active">
              Gen.
            </th>
            <th className={TH}>Status</th>
            <th className={TH}>
              <span className="sr-only">Actions</span>
            </th>
          </tr>
        </thead>
        <tbody>
          {indexes.map((index) => (
            <tr key={index.id} className="group">
              <td className={`${TD} font-semibold ${index.status === "retired" ? "font-normal text-muted-foreground" : ""}`}>
                {index.name}
              </td>
              <td className={`${TD} font-mono text-xs`}>{chunkerLabel(index)}</td>
              <td className={TD}>{contextLabel(index.contextualizer)}</td>
              <td className={`${TD} font-mono text-xs`}>{embedderLabel(index)}</td>
              <td className={num}>{countLabel(index)}</td>
              <td className={num}>{durationLabel(index.build.seconds)}</td>
              <td className={num}>{costLabel(index.build.llm_cost_usd)}</td>
              <td className={num}>{index.generation}</td>
              <td className={TD}>
                <StatusCell index={index} />
              </td>
              <td className={TD}>
                <Actions index={index} active={active} onAction={onAction} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** The action being confirmed. It stays set while the dialog closes, so the text doesn't vanish. */
interface DialogState {
  action: PendingAction;
  /** The index active when the dialog opened, named in the activation dialog. */
  activeName: string | null;
  open: boolean;
}

function ActionDialog({ state, onClose }: { state: DialogState; onClose: () => void }) {
  const actions = useIndexActions();
  const current = state.action;
  const mutation = {
    activate: actions.activate,
    retire: actions.retire,
    rebuild: actions.rebuild,
    delete: actions.remove,
  }[current.kind];
  const name = current.index.name;

  let title: string;
  let description: ReactNode;
  let confirmLabel: string;
  if (current.kind === "activate") {
    title = `Make ${name} active?`;
    description = (
      <>
        Searches switch from <b className="font-mono">{state.activeName ?? "no index"}</b> to{" "}
        <b className="font-mono">{name}</b>. Its generation goes up, every worker reloads BM25 and
        cached answers stop matching.
      </>
    );
    confirmLabel = "Make active";
  } else if (current.kind === "retire") {
    title = `Retire ${name}?`;
    description = "It can no longer be made active or compared. Its chunks stay until it is deleted.";
    confirmLabel = "Retire";
  } else if (current.kind === "rebuild") {
    title = `Rebuild ${name}?`;
    description =
      current.index.contextualizer === "llm" || current.index.contextualizer === "header+llm"
        ? "A new build job re-chunks every document with the same spec. Contexts already written are read from the cache; the rest are new model calls."
        : "A new build job re-chunks every document with the same spec.";
    confirmLabel = "Rebuild";
  } else {
    title = `Delete ${name}?`;
    description = `Its ${current.index.chunks.toLocaleString("en-US")} chunks and their vectors are removed. This can't be undone.`;
    confirmLabel = "Delete";
  }

  return (
    <ConfirmDialog
      open={state.open}
      onOpenChange={(open) => {
        if (!open) {
          mutation.reset();
          onClose();
        }
      }}
      title={title}
      description={description}
      confirmLabel={confirmLabel}
      variant={current.kind === "delete" ? "danger" : "primary"}
      onConfirm={() => mutation.mutateAsync(current.index)}
    >
      {mutation.isError && (
        <p role="alert" className={FORM_ERROR}>
          {mutation.error.message}
        </p>
      )}
    </ConfirmDialog>
  );
}

/** Every index, the active one, and a form to build another (docs/design/09-lab-indexes.html). */
export function IndexesPage() {
  const indexes = useLabIndexes();
  const [dialog, setDialog] = useState<DialogState | null>(null);
  const form = useRef<HTMLFormElement>(null);

  function confirm(action: PendingAction) {
    const active = indexes.data?.find((index) => index.is_active);
    setDialog({ action, activeName: active?.name ?? null, open: true });
  }

  function showForm() {
    form.current?.scrollIntoView?.({ behavior: "smooth", block: "start" });
    form.current?.querySelector("select")?.focus({ preventScroll: true });
  }

  let body: ReactNode;
  if (indexes.isPending) {
    body = <TableSkeleton columns={9} label="Loading indexes" />;
  } else if (indexes.isError) {
    body = <ErrorBanner error={indexes.error} onRetry={() => void indexes.refetch()} />;
  } else if (indexes.data.length === 0) {
    body = (
      <EmptyState
        icon={<Layers />}
        title="No indexes yet"
        description="Build one below; the corpus is indexed with it in the background."
      />
    );
  } else {
    body = <IndexesTable indexes={indexes.data} onAction={confirm} />;
  }

  return (
    <>
      <PageHeader
        title="Indexes"
        description="Each index is one way of chunking, contextualising and embedding the corpus. Searches use the active one."
        actions={
          <button type="button" className={PRIMARY_BUTTON} onClick={showForm}>
            <Plus className="size-4" aria-hidden="true" />
            New index
          </button>
        }
      />
      {body}
      <NewIndexForm ref={form} />
      {dialog && (
        <ActionDialog
          state={dialog}
          onClose={() => setDialog((current) => current && { ...current, open: false })}
        />
      )}
    </>
  );
}
