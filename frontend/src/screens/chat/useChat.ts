// The chat's state: which conversation is open, its saved turns, and the turns asked since it
// was opened, which are built from the answer stream as it arrives.
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useCallback, useEffect, useRef, useState } from "react";

import {
  ApiError,
  approveStream,
  askStream,
  createConversation,
  listConversations,
  listMessages,
  rejectRun,
} from "@/api/client";
import { queryKeys } from "@/api/queryKeys";

import {
  applyEvent,
  failTurn,
  isInProgress,
  newTurn,
  rejectTurn,
  stopTurn,
  turnsFromMessages,
  type AskOptions,
  type Turn,
} from "./turns";

const UNKNOWN_ERROR = "Something went wrong. Please try again.";

export function useConversations() {
  return useQuery({ queryKey: queryKeys.conversations.list(), queryFn: listConversations });
}

/** `initial` is the conversation to open first. */
export function useChat(initial: string | null = null) {
  const queryClient = useQueryClient();
  const [conversationId, setConversationId] = useState<string | null>(initial);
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

  async function ask(question: string, options: AskOptions = {}) {
    abort();
    const turn = newTurn(question, options);
    const controller = new AbortController();
    stream.current = { controller, key: turn.key };
    setLive((turns) => [...turns, turn]);

    let id = conversationId;
    try {
      if (id === null) {
        // Untitled: the server names it after its first question once that is answered.
        const created = await createConversation();
        if (controller.signal.aborted) return;
        id = created.id;
        queryClient.setQueryData(queryKeys.conversations.messages(id), []);
        setConversationId(id);
      }
      const body = {
        question,
        filters: options.filters,
        mode: options.agent ? ("agent" as const) : undefined,
      };
      for await (const event of askStream(id, body, controller.signal)) {
        update(turn.key, (current) => applyEvent(current, event));
      }
    } catch (error) {
      if (controller.signal.aborted) return;
      update(turn.key, (current) =>
        failTurn(current, error instanceof ApiError ? error.message : UNKNOWN_ERROR),
      );
    } finally {
      if (stream.current?.controller === controller) stream.current = null;
      // A new conversation's title (set by the server with its first answer), or its place in
      // the list, may have changed.
      void queryClient.invalidateQueries({ queryKey: queryKeys.conversations.list() });
    }
  }

  /** A saved turn that goes on is shown from the stream from now on, in its place at the end. */
  function takeOver(turn: Turn) {
    setLive((turns) => (turns.some((each) => each.key === turn.key) ? turns : [...turns, turn]));
  }

  function refreshLists() {
    void queryClient.invalidateQueries({ queryKey: queryKeys.conversations.list() });
    void queryClient.invalidateQueries({ queryKey: queryKeys.tickets() });
    void queryClient.invalidateQueries({ queryKey: queryKeys.memories() });
  }

  /** Approve the draft a paused turn waits on, and show the rest of its run. Rejects when the
   * server refuses: nothing was created, and the turn still waits. */
  async function approve(turn: Turn, draft: Record<string, string>) {
    const waiting = turn.approvals.at(-1);
    if (!waiting) return;
    const controller = new AbortController();
    const events = approveStream(waiting, draft, controller.signal);
    // The first event comes once the approval is stored; before it, a refusal throws.
    const first = await events.next();
    stream.current = { controller, key: turn.key };
    takeOver(turn);
    refreshLists();
    if (!first.done) update(turn.key, (current) => applyEvent(current, first.value));
    void (async () => {
      for await (const event of events) {
        update(turn.key, (current) => applyEvent(current, event));
      }
      if (stream.current?.controller === controller) stream.current = null;
      refreshLists();
    })();
  }

  async function reject(turn: Turn, reason: string) {
    const waiting = turn.approvals.at(-1);
    if (!waiting) return;
    const rejected = await rejectRun(waiting, reason);
    takeOver(turn);
    update(turn.key, (current) => rejectTurn(current, rejected));
    refreshLists();
  }

  function stop() {
    const current = stream.current;
    if (!current) return;
    abort();
    update(current.key, stopTurn);
  }

  const saved = (messages.data ?? []).filter(({ key }) => !live.some((turn) => turn.key === key));
  const turns = [...saved, ...live];
  return {
    conversationId,
    open,
    messages,
    turns,
    asking: live.some(isInProgress),
    /** A decision is needed before anything else can be asked here. */
    paused: turns.at(-1)?.status === "paused",
    /** An approved run goes on: stopping would only stop showing it. */
    resuming: live.some((turn) => isInProgress(turn) && turn.approvals.length > 0),
    ask,
    stop,
    approve,
    reject,
  };
}
