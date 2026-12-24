import { useQuery } from "@tanstack/react-query";
import { getRouteApi } from "@tanstack/react-router";
import { useEffect, useRef, useState, type FormEvent } from "react";

import { getLibraryFacets, isNotFoundError } from "@/api/client";
import { queryKeys } from "@/api/queryKeys";
import { NativeSelect } from "@/components/NativeSelect";
import { SectionLabel } from "@/components/SectionLabel";
import { SEARCH_INPUT_PROPS } from "@/components/shell/useSlashToSearch";
import { SourceCard, sourceElementId } from "@/components/SourceCard";
import { ErrorBanner } from "@/components/states/ErrorBanner";
import { LoadingLines } from "@/components/states/Loading";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";

import { ConversationList, UNTITLED } from "./ConversationList";
import { TurnView } from "./TurnView";
import type { AskOptions, Turn } from "./turns";
import { useChat, useConversations } from "./useChat";

const route = getRouteApi("/chat");

const MIN_LENGTH = 3;
const MAX_LENGTH = 1000;
const HIGHLIGHT_MS = 2000;
const ALL_COLLECTIONS = "";

interface Selection {
  turnKey: string;
  sourceId: number;
  /** A new click on the same chip scrolls and highlights again. */
  at: number;
}

/** The chat (01-chat.html): conversations, the thread with its streamed answers, and sources. */
export function ChatPage() {
  const { conversation } = route.useSearch();
  const chat = useChat(conversation ?? null);
  const conversations = useConversations();
  const facets = useQuery({ queryKey: queryKeys.libraryFacets(), queryFn: getLibraryFacets });
  const [collection, setCollection] = useState(ALL_COLLECTIONS);
  const [agentMode, setAgentMode] = useState(false);
  const [question, setQuestion] = useState("");
  const [tooShort, setTooShort] = useState(false);
  const [selection, setSelection] = useState<Selection | null>(null);
  const [highlighted, setHighlighted] = useState<number | null>(null);
  const threadEnd = useRef<HTMLDivElement>(null);

  const { turns } = chat;
  // The sources shown are those of the answer whose chip was clicked, else of the latest answer.
  const activeTurn: Turn | undefined =
    turns.find((turn) => turn.key === selection?.turnKey) ??
    turns.findLast((turn) => turn.sources.length > 0);

  // A chip scrolls to its source card and highlights it for a moment.
  useEffect(() => {
    if (!selection) return;
    const card = document.getElementById(sourceElementId(selection.sourceId));
    const reduceMotion = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    card?.scrollIntoView?.({ behavior: reduceMotion ? "auto" : "smooth", block: "center" });
    card?.focus({ preventScroll: true });
    setHighlighted(selection.sourceId);
    const timer = setTimeout(() => setHighlighted(null), HIGHLIGHT_MS);
    return () => clearTimeout(timer);
  }, [selection]);

  // A new question, or a newly opened conversation, scrolls the thread to the bottom.
  useEffect(() => {
    threadEnd.current?.scrollIntoView?.({ block: "end" });
  }, [turns.length]);

  const title = chat.conversationId
    ? (conversations.data?.find((conversation) => conversation.id === chat.conversationId)?.title ??
      UNTITLED)
    : "New chat";

  function options(): AskOptions {
    return {
      filters: collection === ALL_COLLECTIONS ? undefined : { collections: [collection] },
      agent: agentMode,
    };
  }

  function submit(event: FormEvent) {
    event.preventDefault();
    if (chat.paused || chat.resuming) return;
    if (chat.asking) {
      chat.stop();
      return;
    }
    const text = question.trim();
    setTooShort(text.length < MIN_LENGTH);
    if (text.length < MIN_LENGTH) return;
    setQuestion("");
    void chat.ask(text, options());
  }

  function open(id: string | null) {
    setSelection(null);
    chat.open(id);
  }

  return (
    // Fills the page edge to edge, undoing the main area's padding (.chat in the mockup).
    <div className="-mx-7 -mt-6 -mb-8 flex h-[calc(100dvh-61px)] min-h-[480px]">
      <ConversationList selectedId={chat.conversationId} onSelect={open} />
      <section aria-label="Thread" className="flex min-w-0 flex-auto flex-col">
        <div className="flex min-h-0 flex-auto flex-col gap-[18px] overflow-y-auto px-7 py-6">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-2.5">
              <h1 className="text-lg font-semibold">{title}</h1>
              {chat.paused && (
                <span className="rounded-md bg-warning-bg px-2 py-0.5 text-xs font-semibold text-warning-fg">
                  Paused: waiting for your approval
                </span>
              )}
            </div>
            <div className="flex items-center gap-2">
              <Label htmlFor="collection" className="font-normal text-muted-foreground">
                Search in
              </Label>
              <NativeSelect
                id="collection"
                value={collection}
                onChange={(event) => setCollection(event.target.value)}
              >
                <option value={ALL_COLLECTIONS}>All collections</option>
                {(facets.data?.collections ?? []).map((name) => (
                  <option key={name} value={name}>
                    {name}
                  </option>
                ))}
              </NativeSelect>
            </div>
          </div>
          {chat.messages.isPending && chat.conversationId !== null && (
            <LoadingLines lines={4} label="Loading messages" />
          )}
          {chat.messages.isError &&
            (isNotFoundError(chat.messages.error) ? (
              <p role="alert" className="text-muted-foreground">
                Conversation not found. It may have been deleted, or the link may be wrong.
              </p>
            ) : (
              <ErrorBanner error={chat.messages.error} onRetry={() => void chat.messages.refetch()} />
            ))}
          {turns.length === 0 && !chat.messages.isFetching && !chat.messages.isError && (
            <div className="flex flex-col gap-1.5 pt-6">
              <h2 className="text-base font-semibold">Ask about your documents</h2>
              <p className="text-muted-foreground">
                Answers are written only from the documents you can see, with numbered citations
                you can open and check. Follow-up questions keep the conversation's context.
              </p>
            </div>
          )}
          {turns.map((turn) => (
            <TurnView
              key={turn.key}
              turn={turn}
              onSelectSource={(turnKey, sourceId) =>
                setSelection({ turnKey, sourceId, at: Date.now() })
              }
              onRetry={(failed) => void chat.ask(failed.question, failed.options)}
              onApprove={chat.approve}
              onReject={chat.reject}
            />
          ))}
          <div ref={threadEnd} />
        </div>
        <form
          aria-label="Ask a question"
          onSubmit={submit}
          className="flex flex-col gap-1.5 border-t bg-card px-7 py-3.5"
        >
          <div className="flex gap-2">
            <Label htmlFor="question" className="sr-only">
              Question
            </Label>
            <Input
              id="question"
              {...SEARCH_INPUT_PROPS}
              autoComplete="off"
              maxLength={MAX_LENGTH}
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              disabled={chat.paused}
              placeholder={
                chat.paused
                  ? "Approve or reject the draft to go on"
                  : turns.length > 0
                    ? "Ask a follow-up, or press / to focus"
                    : "Ask a question"
              }
              className="h-11 min-w-0 flex-auto text-[15px] md:text-[15px]"
            />
            <Label
              className="font-normal whitespace-nowrap"
              title="Always answer in several steps, with tools. Off, that is decided for each question."
            >
              <input
                type="checkbox"
                className="size-4 accent-primary"
                checked={agentMode}
                onChange={(event) => setAgentMode(event.target.checked)}
              />
              Agent mode
            </Label>
            <Button
              type="submit"
              disabled={chat.paused || chat.resuming}
              variant={chat.asking ? "outline" : "default"}
              className="h-11 px-6 text-[15px] font-semibold"
            >
              {chat.resuming ? "Working…" : chat.asking ? "Stop" : "Ask"}
            </Button>
          </div>
          {tooShort && (
            <p role="alert" className="text-sm text-error-fg">
              Please enter a question of at least {MIN_LENGTH} characters.
            </p>
          )}
        </form>
      </section>
      <SourcesPanel turn={activeTurn} highlighted={highlighted} />
    </div>
  );
}

function SourcesPanel({ turn, highlighted }: { turn: Turn | undefined; highlighted: number | null }) {
  const sources = turn?.sources ?? [];
  return (
    <aside
      aria-labelledby="sources-title"
      className="flex w-[360px] flex-none flex-col gap-3 overflow-y-auto border-l bg-background p-4"
    >
      <div className="flex items-baseline justify-between gap-2">
        <SectionLabel id="sources-title">Sources</SectionLabel>
        {turn && turn.retrieved.length > 0 && (
          <span className="text-xs text-muted-foreground">
            {sources.length} cited of {turn.retrieved.length} retrieved
          </span>
        )}
      </div>
      {sources.length === 0 ? (
        <p className="text-[13px] text-muted-foreground">
          The passages an answer cites appear here, with the supporting sentences marked.
        </p>
      ) : (
        <ol className="flex flex-col gap-3">
          {sources.map((source) => (
            <SourceCard
              key={`${turn?.key}-${source.id}`}
              source={source}
              highlighted={highlighted === source.id}
              showDetails={false}
            />
          ))}
        </ol>
      )}
    </aside>
  );
}
