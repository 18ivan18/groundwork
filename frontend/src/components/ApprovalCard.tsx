import { Pencil } from "lucide-react";
import { useId, useState, type ReactNode } from "react";

import { ApiError } from "@/api/client";
import type { Approval, TicketDraft } from "@/api/types";
import { NativeSelect } from "@/components/NativeSelect";
import { BUTTON } from "@/components/states";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";

const PRIORITIES: Record<TicketDraft["priority"], string> = {
  low: "Low",
  normal: "Normal",
  high: "High",
};

export const priorityLabel = (priority: TicketDraft["priority"]) => PRIORITIES[priority];

export function whenLabel(iso: string, now = new Date()): string {
  const date = new Date(iso);
  return date.toDateString() === now.toDateString()
    ? date.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" })
    : date.toLocaleDateString("en-US", { month: "short", day: "numeric" });
}

interface ApprovalCardProps {
  approval: Approval;
  /** Each rejects with the server's error when the decision was refused. */
  onApprove: (draft: Record<string, string>) => Promise<void>;
  onReject: (reason: string) => Promise<void>;
  /** On the right of the title, such as a link to the conversation. */
  link?: ReactNode;
}

const BADGE = "rounded-md px-2 py-0.5 text-xs font-semibold whitespace-nowrap";
const PRIMARY =
  "inline-flex min-h-9 items-center justify-center rounded-lg border border-primary bg-primary px-3.5 font-medium text-primary-foreground hover:bg-primary/90 disabled:opacity-60 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary";

/** What the agent wants to create, for the user to edit, approve or reject (02-chat-agent.html,
 * 08-tickets.html). The same card in the chat and on the Tickets screen. All of it is the model's
 * text, so it is only ever shown as text. */
export function ApprovalCard({ approval, onApprove, onReject, link }: ApprovalCardProps) {
  const fields = useId();
  const ticket = approval.kind === "ticket";
  const [draft, setDraft] = useState<Record<string, string>>(
    () => approval.ticket ?? { content: approval.memory ?? "" },
  );
  const [mode, setMode] = useState<"view" | "edit" | "reject">("view");
  const [reason, setReason] = useState("");
  const [working, setWorking] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const pending = approval.status === "pending";
  // Once decided, what the server stored; before that, the draft with its edits.
  const shown: Record<string, string> = pending
    ? draft
    : (approval.ticket ?? { content: approval.memory ?? "" });

  async function decide(send: () => Promise<void>) {
    setWorking(true);
    setError(null);
    try {
      await send();
      setMode("view");
    } catch (failure) {
      setError(failure instanceof ApiError ? failure.message : "Something went wrong. Try again.");
    } finally {
      setWorking(false);
    }
  }

  const set = (name: string) => (event: { target: { value: string } }) =>
    setDraft((current) => ({ ...current, [name]: event.target.value }));
  const name = ticket ? "ticket" : "memory";
  const complete = Object.values(draft).every((value) => value.trim().length >= 3);

  return (
    <section
      aria-label={`${ticket ? "Ticket" : "Memory"} for approval`}
      className={`flex flex-col gap-3 rounded-xl border bg-card px-5 py-4 ${pending ? "border-warning-fg" : ""}`}
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <Status approval={approval} />
          <b>{ticket ? shown.title : "Remember for later conversations"}</b>
        </div>
        {link}
      </div>
      {mode === "edit" ? (
        <div className="flex flex-col gap-3">
          {ticket && (
            <div className="flex flex-col gap-1.5">
              <Label htmlFor={`${fields}-title`}>Title</Label>
              <Input
                id={`${fields}-title`}
                value={draft.title}
                maxLength={200}
                onChange={set("title")}
              />
            </div>
          )}
          <div className="flex flex-col gap-1.5">
            <Label htmlFor={`${fields}-text`}>{ticket ? "Description" : "What to remember"}</Label>
            <Textarea
              id={`${fields}-text`}
              value={ticket ? draft.body : draft.content}
              maxLength={ticket ? 4000 : 500}
              rows={ticket ? 5 : 2}
              onChange={set(ticket ? "body" : "content")}
            />
          </div>
          {ticket && (
            <div className="flex flex-col items-start gap-1.5">
              <Label htmlFor={`${fields}-priority`}>Priority</Label>
              <NativeSelect
                id={`${fields}-priority`}
                value={draft.priority}
                onChange={set("priority")}
              >
                {Object.entries(PRIORITIES).map(([value, label]) => (
                  <option key={value} value={value}>
                    {label}
                  </option>
                ))}
              </NativeSelect>
            </div>
          )}
        </div>
      ) : (
        <p className="text-sm leading-relaxed whitespace-pre-wrap">
          {ticket ? shown.body : shown.content}
        </p>
      )}
      {mode === "reject" && (
        <div className="flex flex-col gap-1.5">
          <Label htmlFor={`${fields}-reason`}>Reason (optional)</Label>
          <Input
            id={`${fields}-reason`}
            value={reason}
            maxLength={500}
            onChange={(event) => setReason(event.target.value)}
          />
        </div>
      )}
      {error && (
        <p role="alert" className="text-[13px] text-error-fg">
          {error}
        </p>
      )}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="text-[13px] text-muted-foreground">{byline(approval, shown)}</span>
        {pending && (
          <div className="flex flex-wrap gap-2">
            {mode === "reject" ? (
              <>
                <button type="button" className={BUTTON} onClick={() => setMode("view")}>
                  Back
                </button>
                <button
                  type="button"
                  className={`${BUTTON} border-error-border text-error-fg`}
                  disabled={working}
                  onClick={() => void decide(() => onReject(reason.trim()))}
                >
                  Reject the {name}
                </button>
              </>
            ) : (
              <>
                <button
                  type="button"
                  className={BUTTON}
                  onClick={() => setMode(mode === "edit" ? "view" : "edit")}
                >
                  <Pencil aria-hidden="true" className="size-3.5" />
                  {mode === "edit" ? "Done editing" : "Edit"}
                </button>
                <button
                  type="button"
                  className={`${BUTTON} border-error-border text-error-fg`}
                  disabled={working}
                  onClick={() => setMode("reject")}
                >
                  Reject
                </button>
                <button
                  type="button"
                  className={PRIMARY}
                  disabled={working || !complete}
                  onClick={() => void decide(() => onApprove(draft))}
                >
                  {ticket ? "Approve and create" : "Approve and remember"}
                </button>
              </>
            )}
          </div>
        )}
      </div>
    </section>
  );
}

function Status({ approval }: { approval: Approval }) {
  switch (approval.status) {
    case "pending":
      return (
        <span className={`${BADGE} bg-warning-bg text-warning-fg`}>Awaiting your approval</span>
      );
    case "approved":
      return (
        <span className={`${BADGE} bg-success-bg text-success-fg`}>
          {approval.kind === "ticket" ? `Ticket #${approval.ticket_id} created` : "Remembered"}
        </span>
      );
    case "rejected":
      return (
        <span className={`${BADGE} border border-error-border bg-error-bg text-error-fg`}>
          Rejected
        </span>
      );
  }
}

function byline(approval: Approval, shown: Record<string, string>): string {
  const parts = [
    `Drafted by the agent for ${approval.drafted_for}`,
    whenLabel(approval.created_at),
  ];
  if (approval.kind === "ticket") {
    parts.push(`priority ${priorityLabel(shown.priority as TicketDraft["priority"])}`);
  }
  if (approval.status === "approved") parts.push(`approved by ${approval.decided_by}`);
  if (approval.status === "rejected") {
    parts.push(`rejected by ${approval.decided_by}`);
    if (approval.reason) parts.push(`“${approval.reason}”`);
  }
  return parts.join(" · ");
}
