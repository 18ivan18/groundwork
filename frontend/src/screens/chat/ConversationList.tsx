import { Plus } from "lucide-react";
import { useState } from "react";

import type { Conversation } from "@/api/types";
import { ErrorBanner } from "@/components/states/ErrorBanner";
import { LoadingLines } from "@/components/states/Loading";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";

import { useConversations } from "./useChat";

export const UNTITLED = "Untitled conversation";

function when(createdAt: string, now: Date): string {
  const date = new Date(createdAt);
  if (date.toDateString() === now.toDateString()) {
    return date.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" });
  }
  return date.toLocaleDateString("en-US", { month: "short", day: "numeric" });
}

interface ConversationListProps {
  selectedId: string | null;
  onSelect: (id: string | null) => void;
}

/** The left column of 01-chat.html: a new chat, a filter, and the user's conversations. */
export function ConversationList({ selectedId, onSelect }: ConversationListProps) {
  const conversations = useConversations();
  const [filter, setFilter] = useState("");
  const now = new Date();
  const needle = filter.trim().toLowerCase();
  const shown = (conversations.data ?? []).filter((conversation: Conversation) =>
    (conversation.title ?? UNTITLED).toLowerCase().includes(needle),
  );

  return (
    <nav
      aria-label="Conversations"
      className="flex w-[260px] flex-none flex-col gap-2.5 overflow-y-auto border-r bg-card p-3.5"
    >
      <Button onClick={() => onSelect(null)} className="w-full font-semibold">
        <Plus aria-hidden="true" />
        New chat
      </Button>
      <Label htmlFor="conversation-filter" className="sr-only">
        Search conversations
      </Label>
      <Input
        id="conversation-filter"
        type="search"
        value={filter}
        onChange={(event) => setFilter(event.target.value)}
        placeholder="Search conversations"
        className="h-10"
      />
      {conversations.isPending && <LoadingLines lines={4} label="Loading conversations" />}
      {conversations.isError && (
        <ErrorBanner error={conversations.error} onRetry={() => void conversations.refetch()} />
      )}
      {conversations.data?.length === 0 && (
        <p className="px-2.5 text-[13px] text-muted-foreground">
          No conversations yet. Ask a question to start one.
        </p>
      )}
      {conversations.data && conversations.data.length > 0 && shown.length === 0 && (
        <p className="px-2.5 text-[13px] text-muted-foreground">No conversations match.</p>
      )}
      <ul className="flex flex-col gap-0.5">
        {shown.map((conversation) => {
          const selected = conversation.id === selectedId;
          return (
            <li key={conversation.id}>
              <button
                type="button"
                aria-current={selected ? "true" : undefined}
                onClick={() => onSelect(conversation.id)}
                className="flex w-full flex-col rounded-lg px-2.5 py-2 text-left text-sm text-secondary-foreground hover:bg-muted aria-[current=true]:bg-chip aria-[current=true]:text-primary"
              >
                <span className="line-clamp-2">{conversation.title ?? UNTITLED}</span>
                <small className="text-xs text-muted-foreground">
                  {conversation.awaiting_approval
                    ? "Agent · awaiting approval"
                    : when(conversation.created_at, now)}
                </small>
              </button>
            </li>
          );
        })}
      </ul>
    </nav>
  );
}
