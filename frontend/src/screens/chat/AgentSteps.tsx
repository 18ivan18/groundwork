import type { TicketDraft } from "@/api/types";
import { plural } from "@/lib/format";

import type { LiveCall, LiveStep } from "./turns";

/** What the agent did (02-chat-agent.html): each step's tool calls and their results, open while
 * it works and folded once it has finished. Ticket drafts are never folded away. */
export function AgentSteps({
  steps,
  running,
  paused = false,
}: {
  steps: LiveStep[];
  running: boolean;
  /** A call without a result waits for the user, not for the tool. */
  paused?: boolean;
}) {
  const drafts = steps.flatMap(({ calls }) => calls.flatMap((call) => call.result?.draft ?? []));
  return (
    <div className="flex flex-col gap-3">
      <ol aria-label="Agent steps" className="flex flex-col gap-2 border-l-2 pl-4">
        {steps.map(({ step, worker, calls }) => (
          <li key={step} className="text-[13px]">
            {/* Remounted when the run ends, which folds it; the reader can still open it. */}
            <details key={String(running)} open={running}>
              <summary className="min-h-6 cursor-pointer font-medium">
                Step {step} · {worker && `${worker} · `}
                {stepTitle(calls)}
              </summary>
              <ul className="mt-1.5 flex flex-col gap-1.5">
                {calls.map((call) => (
                  <li key={call.id} className="rounded-lg bg-muted px-3 py-2">
                    <code className="block font-mono text-xs break-words whitespace-pre-wrap">
                      {callText(call)}
                    </code>
                    <span
                      className={call.result?.ok === false ? "text-error-fg" : "text-muted-foreground"}
                    >
                      {call.result?.summary ?? (paused ? "Waiting for your approval" : "Running…")}
                    </span>
                  </li>
                ))}
              </ul>
            </details>
          </li>
        ))}
      </ol>
      {drafts.map((draft, index) => (
        <Draft key={index} draft={draft} />
      ))}
    </div>
  );
}

function stepTitle(calls: LiveCall[]): string {
  const names = [...new Set(calls.map((call) => call.name))].map((name) => {
    const count = calls.filter((call) => call.name === name).length;
    return count > 1 ? `${name} × ${count}` : name;
  });
  const parts = [names.join(", ")];
  if (calls.length > 1) parts.push(`${plural(calls.length, "call")} at once`);
  const times = calls.flatMap((call) => call.result?.duration_ms ?? []);
  // They ran together, so the step took as long as its slowest call.
  if (times.length === calls.length) parts.push(`${Math.max(...times)} ms`);
  return parts.join(" · ");
}

function callText(call: LiveCall): string {
  const values = Object.entries(call.arguments).map(
    ([name, value]) => `${name}=${JSON.stringify(value)}`,
  );
  return `${call.name}(${values.join(", ")})`;
}

function Draft({ draft }: { draft: TicketDraft }) {
  return (
    <section
      aria-label="Ticket draft"
      className="flex flex-col gap-2 rounded-xl border border-warning-fg bg-card px-5 py-4"
    >
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <b className="text-sm">Ticket draft</b>
        <span className="text-xs text-muted-foreground">Only a draft: no ticket was created.</span>
      </div>
      <b className="text-[15px]">{draft.title}</b>
      <p className="text-sm whitespace-pre-wrap">{draft.body}</p>
      <p className="text-xs text-muted-foreground">Priority: {draft.priority}</p>
    </section>
  );
}
