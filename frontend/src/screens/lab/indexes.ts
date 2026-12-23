// How an index's spec and build read in the table and the forms.
import type { ContextualizerName, LabIndex } from "@/api/types";

/** Builds still running are polled this often. */
export const POLL_MS = 2000;

function param(index: LabIndex, key: string): unknown {
  return index.chunker_params[key];
}

/** "window 400/60", "semantic p95, buffer 1" or "semantic std 1.5, buffer 0". */
export function chunkerLabel(index: LabIndex): string {
  if (index.chunker === "window") {
    return `window ${String(param(index, "chunk_tokens"))}/${String(param(index, "chunk_overlap"))}`;
  }
  if (index.chunker === "semantic") {
    const breakpoint = param(index, "breakpoint");
    const threshold = String(param(index, "threshold"));
    const cut = breakpoint === "percentile" ? `p${threshold}` : `${String(breakpoint)} ${threshold}`;
    return `semantic ${cut}, buffer ${String(param(index, "buffer"))}`;
  }
  return index.chunker;
}

export const CONTEXT_LABELS: Record<ContextualizerName, string> = {
  none: "none",
  header: "header",
  llm: "LLM",
  "header+llm": "header + LLM",
};

export function contextLabel(name: string): string {
  return CONTEXT_LABELS[name as ContextualizerName] ?? name;
}

/** "bge-small-en-v1.5 · 384": the model without its organisation. */
export function embedderLabel(index: LabIndex): string {
  return `${index.embedder_model.split("/").pop() ?? index.embedder_model} · ${index.dimension}`;
}

/** "45 s", "6 m 10 s", "41 m", "1 h 5 m". */
export function durationLabel(seconds: number | null): string {
  if (seconds === null) return "—";
  const total = Math.round(seconds);
  if (total < 60) return `${total} s`;
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const rest = total % 60;
  if (hours > 0) return minutes ? `${hours} h ${minutes} m` : `${hours} h`;
  return rest ? `${minutes} m ${rest} s` : `${minutes} m`;
}

export function costLabel(usd: number | null): string {
  return usd === null ? "—" : `$${usd.toFixed(2)}`;
}

export function countLabel(index: LabIndex): string {
  return index.status === "building" ? "—" : index.chunks.toLocaleString("en-US");
}

/** Indexes that hold chunks a search can use. */
export function isSearchable(index: LabIndex): boolean {
  return index.is_active || index.status === "ready";
}

/** Indexes whose chunks can be viewed: built and not yet deleted. */
export function hasChunks(index: LabIndex): boolean {
  return index.is_active || index.status === "ready" || index.status === "retired";
}
