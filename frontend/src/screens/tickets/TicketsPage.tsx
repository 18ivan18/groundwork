import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Link } from "@tanstack/react-router";
import { Ticket } from "lucide-react";
import { useState } from "react";

import { approveStream, listTickets, rejectRun } from "@/api/client";
import { queryKeys } from "@/api/queryKeys";
import type { Approval } from "@/api/types";
import { ApprovalCard, priorityLabel, whenLabel } from "@/components/ApprovalCard";
import { NativeSelect } from "@/components/NativeSelect";
import { PageHeader } from "@/components/PageHeader";
import { CARD, EmptyState, ErrorBanner, NoMatch, TableSkeleton } from "@/components/states";

const STATUSES: Record<Approval["status"], { label: string; className: string }> = {
  pending: { label: "Awaiting approval", className: "bg-warning-bg text-warning-fg" },
  approved: { label: "Created", className: "bg-success-bg text-success-fg" },
  rejected: {
    label: "Rejected",
    className: "border border-error-border bg-error-bg text-error-fg",
  },
};

const TH =
  "border-b bg-card px-3 py-2.5 text-left text-[11px] font-semibold tracking-[0.05em] whitespace-nowrap text-muted-foreground uppercase";
const TD = "border-b px-3 py-2.5 align-middle group-last:border-b-0";

/** Ticket drafts waiting for a decision, and every ticket's history (08-tickets.html). */
export function TicketsPage() {
  const queryClient = useQueryClient();
  const tickets = useQuery({ queryKey: queryKeys.tickets(), queryFn: listTickets });
  const [status, setStatus] = useState("");
  const [priority, setPriority] = useState("");

  async function refresh() {
    await Promise.all([
      queryClient.invalidateQueries({ queryKey: queryKeys.tickets() }),
      queryClient.invalidateQueries({ queryKey: queryKeys.conversations.all() }),
    ]);
  }

  async function approve(ticket: Approval, draft: Record<string, string>) {
    try {
      // The first event says the ticket exists. The server finishes the run without a reader, and
      // its answer waits in the conversation.
      for await (const event of approveStream(ticket.thread_id, draft)) {
        if (event.type === "approved") break;
      }
    } finally {
      await refresh();
    }
  }

  async function reject(ticket: Approval, reason: string) {
    try {
      await rejectRun(ticket.thread_id, reason);
    } finally {
      await refresh();
    }
  }

  const all = tickets.data ?? [];
  const shown = all.filter(
    (ticket) =>
      (!status || ticket.status === status) && (!priority || ticket.ticket?.priority === priority),
  );

  return (
    <div className="flex flex-col gap-5">
      <PageHeader
        title="Tickets"
        description="Tickets drafted by the agent. Nothing is created without approval."
      />
      {tickets.isPending && <TableSkeleton />}
      {tickets.isError && (
        <ErrorBanner error={tickets.error} onRetry={() => void tickets.refetch()} />
      )}
      {tickets.data?.length === 0 && (
        <EmptyState
          icon={<Ticket />}
          title="No tickets yet"
          description="Ask for one in the chat. The agent drafts it, and you approve it here or there."
        />
      )}
      {all
        .filter((ticket) => ticket.status === "pending")
        .map((ticket) => (
          <ApprovalCard
            key={ticket.thread_id}
            approval={ticket}
            onApprove={(draft) => approve(ticket, draft)}
            onReject={(reason) => reject(ticket, reason)}
            link={<ConversationLink ticket={ticket} />}
          />
        ))}
      {all.length > 0 && (
        <>
          <div className="flex flex-wrap gap-2">
            <NativeSelect
              aria-label="Status"
              value={status}
              onChange={(event) => setStatus(event.target.value)}
            >
              <option value="">All statuses</option>
              {Object.entries(STATUSES).map(([value, { label }]) => (
                <option key={value} value={value}>
                  {label}
                </option>
              ))}
            </NativeSelect>
            <NativeSelect
              aria-label="Priority"
              value={priority}
              onChange={(event) => setPriority(event.target.value)}
            >
              <option value="">Any priority</option>
              {(["low", "normal", "high"] as const).map((value) => (
                <option key={value} value={value}>
                  {priorityLabel(value)}
                </option>
              ))}
            </NativeSelect>
          </div>
          {shown.length === 0 ? (
            <NoMatch
              message="No tickets match these filters."
              onClearFilters={() => {
                setStatus("");
                setPriority("");
              }}
            />
          ) : (
            <TicketTable tickets={shown} />
          )}
        </>
      )}
    </div>
  );
}

/** Only for the user's own: nobody else, not even an admin, can open a conversation. */
function ConversationLink({ ticket }: { ticket: Approval }) {
  if (!ticket.conversation_id) return null;
  return (
    <Link
      to="/chat"
      search={{ conversation: ticket.conversation_id }}
      className="text-[13px] font-medium text-primary underline"
    >
      Open conversation
    </Link>
  );
}

function TicketTable({ tickets }: { tickets: Approval[] }) {
  return (
    <div className={`${CARD} overflow-x-auto`}>
      <table className="w-full border-collapse text-sm">
        <thead>
          <tr>
            {["#", "Title", "Priority", "Status", "Drafted for", "Decided by", "When"].map(
              (heading) => (
                <th key={heading} scope="col" className={TH}>
                  {heading}
                </th>
              ),
            )}
          </tr>
        </thead>
        <tbody>
          {tickets.map((ticket, index) => {
            const { label, className } = STATUSES[ticket.status];
            return (
              <tr key={index} className="group">
                <td className={`${TD} font-mono`}>{ticket.ticket_id ?? "—"}</td>
                <td className={TD}>{ticket.ticket?.title}</td>
                <td className={TD}>{ticket.ticket && priorityLabel(ticket.ticket.priority)}</td>
                <td className={TD}>
                  <span
                    className={`rounded-md px-2 py-0.5 text-xs font-semibold whitespace-nowrap ${className}`}
                  >
                    {label}
                  </span>
                </td>
                <td className={TD}>{ticket.drafted_for}</td>
                <td className={TD}>
                  {ticket.decided_by ?? "—"}
                  {ticket.reason && ` · “${ticket.reason}”`}
                </td>
                <td className={`${TD} text-[13px] whitespace-nowrap text-muted-foreground`}>
                  {whenLabel(ticket.decided_at ?? ticket.created_at)}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
