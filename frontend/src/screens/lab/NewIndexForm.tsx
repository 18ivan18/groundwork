import { useQuery } from "@tanstack/react-query";
import { TriangleAlert } from "lucide-react";
import { useId, useState, type FormEvent, type ReactNode, type Ref } from "react";

import { getHealth } from "@/api/client";
import { queryKeys } from "@/api/queryKeys";
import type { ChunkerName, ContextualizerName, NewIndexRequest } from "@/api/types";
import { CARD, PRIMARY_BUTTON } from "@/components/states";

import { CONTEXT_LABELS } from "./indexes";
import { FIELD, FIELD_LABEL, FORM_ERROR, INPUT } from "./styles";
import { useIndexActions } from "./useLabIndexes";

/** The semantic chunker's breakpoints: how far apart two sentences must be to cut between them. */
const BREAKPOINTS = {
  "percentile-90": { label: "percentile 90", breakpoint: "percentile", threshold: 90 },
  "percentile-95": { label: "percentile 95", breakpoint: "percentile", threshold: 95 },
  "std-1.0": { label: "std 1.0", breakpoint: "std", threshold: 1.0 },
  "std-1.5": { label: "std 1.5", breakpoint: "std", threshold: 1.5 },
} as const;
type BreakpointKey = keyof typeof BREAKPOINTS;

const CONTEXTS: ContextualizerName[] = ["header", "header+llm", "llm", "none"];

export interface NewIndexValues {
  chunker: ChunkerName;
  chunkTokens: string;
  chunkOverlap: string;
  breakpoint: BreakpointKey;
  buffer: "0" | "1";
  minTokens: string;
  maxTokens: string;
  context: ContextualizerName;
  name: string;
}

const DEFAULTS: NewIndexValues = {
  chunker: "window",
  chunkTokens: "400",
  chunkOverlap: "60",
  breakpoint: "percentile-95",
  buffer: "1",
  minTokens: "64",
  maxTokens: "320",
  context: "header",
  name: "",
};

/** The request the form sends: only the chosen chunker's params, and a name only if typed. */
export function newIndexRequest(values: NewIndexValues): NewIndexRequest {
  const { breakpoint, threshold } = BREAKPOINTS[values.breakpoint];
  const body: NewIndexRequest = {
    chunker: values.chunker,
    chunker_params:
      values.chunker === "window"
        ? { chunk_tokens: Number(values.chunkTokens), chunk_overlap: Number(values.chunkOverlap) }
        : {
            breakpoint,
            threshold,
            buffer: Number(values.buffer),
            min_tokens: Number(values.minTokens),
            max_tokens: Number(values.maxTokens),
          },
    contextualizer: values.context,
    contextualizer_params: {},
  };
  const name = values.name.trim();
  return name ? { ...body, name } : body;
}

function Field({
  label,
  children,
  className = "flex-1 basis-[140px]",
}: {
  label: string;
  children: (id: string) => ReactNode;
  className?: string;
}) {
  const id = useId();
  return (
    <div className={`${FIELD} ${className}`}>
      <label htmlFor={id} className={FIELD_LABEL}>
        {label}
      </label>
      {children(id)}
    </div>
  );
}

/** Build a new index (09-lab-indexes.html, "New index"). The embedder is the configured one. */
export function NewIndexForm({ ref }: { ref?: Ref<HTMLFormElement> }) {
  const [values, setValues] = useState<NewIndexValues>(DEFAULTS);
  const { create } = useIndexActions();
  const health = useQuery({ queryKey: queryKeys.health(), queryFn: getHealth });
  const usesLlm = values.context === "llm" || values.context === "header+llm";

  function set<K extends keyof NewIndexValues>(key: K, value: NewIndexValues[K]) {
    setValues((current) => ({ ...current, [key]: value }));
  }

  function submit(event: FormEvent) {
    event.preventDefault();
    create.mutate(newIndexRequest(values), { onSuccess: () => setValues(DEFAULTS) });
  }

  const number = (key: "chunkTokens" | "chunkOverlap" | "minTokens" | "maxTokens", min: number) =>
    function NumberInput(id: string) {
      return (
        <input
          id={id}
          type="number"
          required
          min={min}
          step={1}
          inputMode="numeric"
          className={INPUT}
          value={values[key]}
          onChange={(event) => set(key, event.target.value)}
        />
      );
    };

  return (
    <form
      ref={ref}
      aria-label="New index"
      onSubmit={submit}
      className={`${CARD} flex scroll-mt-4 flex-col gap-3.5 p-[18px]`}
    >
      <h2 className="text-base font-semibold">New index</h2>
      <div className="flex flex-wrap items-start gap-3">
        <Field label="Chunker">
          {(id) => (
            <select
              id={id}
              className={INPUT}
              value={values.chunker}
              onChange={(event) => set("chunker", event.target.value as ChunkerName)}
            >
              <option value="window">window</option>
              <option value="semantic">semantic</option>
            </select>
          )}
        </Field>
        {values.chunker === "window" ? (
          <>
            <Field label="Chunk tokens" className="flex-[0_1_130px]">
              {number("chunkTokens", 1)}
            </Field>
            <Field label="Overlap" className="flex-[0_1_110px]">
              {number("chunkOverlap", 0)}
            </Field>
          </>
        ) : (
          <>
            <Field label="Breakpoint">
              {(id) => (
                <select
                  id={id}
                  className={INPUT}
                  value={values.breakpoint}
                  onChange={(event) => set("breakpoint", event.target.value as BreakpointKey)}
                >
                  {(Object.keys(BREAKPOINTS) as BreakpointKey[]).map((key) => (
                    <option key={key} value={key}>
                      {BREAKPOINTS[key].label}
                    </option>
                  ))}
                </select>
              )}
            </Field>
            <Field label="Buffer" className="flex-[0_1_90px]">
              {(id) => (
                <select
                  id={id}
                  className={INPUT}
                  value={values.buffer}
                  onChange={(event) => set("buffer", event.target.value as "0" | "1")}
                >
                  <option value="1">1</option>
                  <option value="0">0</option>
                </select>
              )}
            </Field>
            <Field label="Min tokens" className="flex-[0_1_110px]">
              {number("minTokens", 1)}
            </Field>
            <Field label="Max tokens" className="flex-[0_1_110px]">
              {number("maxTokens", 1)}
            </Field>
          </>
        )}
        <Field label="Context">
          {(id) => (
            <select
              id={id}
              className={INPUT}
              value={values.context}
              onChange={(event) => set("context", event.target.value as ContextualizerName)}
            >
              {CONTEXTS.map((context) => (
                <option key={context} value={context}>
                  {CONTEXT_LABELS[context]}
                </option>
              ))}
            </select>
          )}
        </Field>
        <div className={`${FIELD} flex-1 basis-[180px]`}>
          <span className={FIELD_LABEL}>Embedder</span>
          <span className="flex min-h-9 items-center font-mono text-[13px] text-muted-foreground">
            {health.data?.embedder ?? "…"}
          </span>
        </div>
      </div>
      {usesLlm && (
        <div className="flex items-start gap-2.5 rounded-[10px] bg-warning-bg px-3.5 py-3 text-sm text-warning-fg">
          <TriangleAlert className="mt-0.5 size-4 shrink-0" aria-hidden="true" />
          <p>
            LLM context makes one model call per chunk, at the configured model&apos;s price and rate
            limit. Contexts already in the cache are free. Header, context and chunk must fit the
            embedder&apos;s input, so the context is capped.
          </p>
        </div>
      )}
      {create.isError && (
        <p role="alert" className={FORM_ERROR}>
          {create.error.message}
        </p>
      )}
      <div className="flex flex-wrap items-end gap-3">
        <Field label="Name" className="flex-1 basis-[240px]">
          {(id) => (
            <input
              id={id}
              className={`${INPUT} font-mono`}
              placeholder="Named from its settings when left empty"
              value={values.name}
              onChange={(event) => set("name", event.target.value)}
            />
          )}
        </Field>
        <button type="submit" className={PRIMARY_BUTTON} disabled={create.isPending}>
          Build index
        </button>
      </div>
    </form>
  );
}
