// The chat's state: which conversation is open, its saved turns, and the turns asked since it
// was opened, which are built from the answer stream as it arrives.
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useCallback, useEffect, useRef, useState } from "react";

import { ApiError, askStream, createConversation, listConversations, listMessages } from "@/api/client";
import { queryKeys } from "@/api/queryKeys";
import type { AskFilters } from "@/api/types";

import { applyEvent, failTurn, isInProgress, newTurn, stopTurn, turnsFromMessages, type Turn } from "./turns";

const TITLE_LENGTH = 80;
const UNKNOWN_ERROR = "Something went wrong. Please try again.";

/** A new conversation is named after its first question. */
export function titleFor(question: string): string {
  return question.length <= TITLE_LENGTH ? question : `${question.slice(0, TITLE_LENGTH - 1)}…`;
}

export function useConversations() {
  return useQuery({ queryKey: queryKeys.conversations.list(), queryFn: listConversations });
}

export function useChat() {
  const queryClient = useQueryClient();
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [live, setLive] = useState<Turn[]>([]);
  const stream = useRef<{ controller: AbortController; key: string } | null>(null);

  const messages = useQuery({
    queryKey: queryKeys.conversations.messages(conversationId ?? ""),
    queryFn: () => listMessages(conversationId ?? ""),
    enabled: conversationId !== null,
    // Turns asked here are shown from the stream; the saved ones are fetched again when the
    // conversation is next opened, not while it is on screen, so nothing shows twice.
    staleTime: Infinity,
    select: turnsFromMessages,
  });

  const abort = useCallback(() => {
    stream.current?.controller.abort();
    stream.current = null;
  }, []);

  // Leaving the page, or switching user (which remounts it), stops the answer being streamed.
  useEffect(() => abort, [abort]);

  const update = (key: string, change: (turn: Turn) => Turn) =>
    setLive((turns) => turns.map((turn) => (turn.key === key ? change(turn) : turn)));

  function open(id: string | null) {
    abort();
    setLive([]);
    if (id !== null) {
      void queryClient.invalidateQueries({
        queryKey: queryKeys.conversations.messages(id),
        refetchType: "none",
      });
    }
    setConversationId(id);
  }

  async function ask(question: string, filters?: AskFilters) {
    abort();
    const turn = newTurn(question, filters);
    const controller = new AbortController();
    stream.current = { controller, key: turn.key };
    setLive((turns) => [...turns, turn]);

    let id = conversationId;
    try {
      if (id === null) {
        const created = await createConversation(titleFor(question));
        if (controller.signal.aborted) return;
        id = created.id;
        queryClient.setQueryData(queryKeys.conversations.messages(id), []);
        setConversationId(id);
      }
      for await (const event of askStream(id, { question, filters }, controller.signal)) {
        update(turn.key, (current) => applyEvent(current, event));
      }
    } catch (error) {
      if (controller.signal.aborted) return;
      update(turn.key, (current) =>
        failTurn(current, error instanceof ApiError ? error.message : UNKNOWN_ERROR),
      );
    } finally {
      if (stream.current?.controller === controller) stream.current = null;
      // A new conversation, its title, or its place in the list may have changed.
      void queryClient.invalidateQueries({ queryKey: queryKeys.conversations.list() });
    }
  }

  function stop() {
    const current = stream.current;
    if (!current) return;
    abort();
    update(current.key, stopTurn);
  }

  const turns = [...(messages.data ?? []), ...live];
  return {
    conversationId,
    open,
    messages,
    turns,
    asking: live.some(isInProgress),
    ask,
    stop,
  };
}
