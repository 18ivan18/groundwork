// A turn is one question and what came back for it. Saved turns are rebuilt from the messages
// API; the turn being asked is built up from the stream's events by applyEvent.
import type {
  AgentCall,
  AnswerEvent,
  AskFilters,
  Message,
  Passage,
  Source,
  StreamEvent,
} from "@/api/types";

/** A tool call; until its result arrives only what was asked is known. */
export type LiveCall = Pick<AgentCall, "id" | "name" | "arguments"> & { result: AgentCall | null };

export interface LiveStep {
  step: number;
  calls: LiveCall[];
}

export interface AskOptions {
  filters?: AskFilters;
  /** Go straight to the agent instead of letting the router choose. */
  agent?: boolean;
}

export type TurnStatus =
  /** Waiting for the passages. */
  | "searching"
  /** The model is writing; `preview` holds its unchecked text. */
  | "writing"
  | "answered"
  /** No answer: the gate or the model found the passages don't cover the question. */
  | "refused"
  | "failed"
  | "stopped"
  /** A saved question with no saved answer. */
  | "unanswered";

export interface Turn {
  key: string;
  question: string;
  /** The standalone question a follow-up was searched as. */
  rewrite: string | null;
  status: TurnStatus;
  preview: string;
  /** The checked answer. */
  answer: string;
  sources: Source[];
  /** Every passage retrieved; empty for saved turns, which don't keep them. */
  retrieved: Passage[];
  refusal: string | null;
  error: string | null;
  /** What it was asked with, to ask again. */
  options: AskOptions;
  /** The agent's steps that called tools; null when plain RAG answers. */
  steps: LiveStep[] | null;
  /** Why the agent took it; null for plain RAG and for saved turns. */
  routeReason: string | null;
  /** Facts about how a streamed answer was made; null for saved turns. */
  run: Pick<AnswerEvent, "model" | "prompt_version" | "timings_ms" | "cached"> | null;
}

let counter = 0;

export function newTurn(question: string, options: AskOptions = {}): Turn {
  counter += 1;
  return {
    key: `live-${counter}`,
    question,
    rewrite: null,
    status: "searching",
    preview: "",
    answer: "",
    sources: [],
    retrieved: [],
    refusal: null,
    error: null,
    options,
    steps: null,
    routeReason: null,
    run: null,
  };
}

export const isInProgress = (turn: Turn) => turn.status === "searching" || turn.status === "writing";

/** Fold one stream event into the turn being asked. */
export function applyEvent(turn: Turn, event: StreamEvent): Turn {
  if (!isInProgress(turn)) return turn;
  switch (event.type) {
    case "rewrite":
      return { ...turn, rewrite: event.data.rewritten };
    case "retrieval":
      return {
        ...turn,
        retrieved: event.data.passages,
        status: event.data.gate === "passed" ? "writing" : turn.status,
      };
    case "route":
      return { ...turn, routeReason: event.data.reason, steps: [] };
    case "step":
      // Text written before a tool call was not the answer.
      return { ...turn, status: "searching", preview: "" };
    case "tool_call": {
      const { step, ...call } = event.data;
      const steps = turn.steps ?? [];
      const calls = steps.find((known) => known.step === step)?.calls ?? [];
      return {
        ...turn,
        status: "searching",
        preview: "",
        steps: [
          ...steps.filter((known) => known.step !== step),
          { step, calls: [...calls, { ...call, result: null }] },
        ],
      };
    }
    case "tool_result": {
      const { step, ...result } = event.data;
      return {
        ...turn,
        steps: (turn.steps ?? []).map((known) =>
          known.step !== step
            ? known
            : {
                ...known,
                calls: known.calls.map((call) =>
                  call.id === result.id ? { ...call, result } : call,
                ),
              },
        ),
      };
    }
    case "token":
      return { ...turn, status: "writing", preview: turn.preview + event.data.text };
    case "answer": {
      const { data } = event;
      const refused = data.insufficient_evidence || data.refusal !== null;
      return {
        ...turn,
        status: refused ? "refused" : "answered",
        // The checked answer replaces the preview (D24).
        preview: "",
        answer: refused ? "" : data.answer,
        sources: refused ? [] : data.sources,
        retrieved: data.retrieved,
        refusal: data.refusal,
        rewrite: data.rewrite ?? turn.rewrite,
        steps: finishedSteps(data.steps),
        run: {
          model: data.model,
          prompt_version: data.prompt_version,
          timings_ms: data.timings_ms,
          cached: data.cached,
        },
      };
    }
    case "error":
      // The partial preview goes: it was never checked.
      return { ...turn, status: "failed", preview: "", error: event.data.message };
    case "done":
      return turn;
  }
}

function finishedSteps(steps: AnswerEvent["steps"]): LiveStep[] | null {
  return (
    steps?.map(({ step, calls }) => ({
      step,
      calls: calls.map((call) => ({ ...call, result: call })),
    })) ?? null
  );
}

export function failTurn(turn: Turn, message: string): Turn {
  return { ...turn, status: "failed", preview: "", error: message };
}

export function stopTurn(turn: Turn): Turn {
  return isInProgress(turn) ? { ...turn, status: "stopped", preview: "" } : turn;
}

/** Rebuild the turns of a saved conversation: each question with the answer that followed it. */
export function turnsFromMessages(messages: Message[]): Turn[] {
  const turns: Turn[] = [];
  for (const message of messages) {
    if (message.role === "user") {
      turns.push({
        ...newTurn(message.content),
        key: `m-${message.id}`,
        rewrite: message.rewrite,
        status: "unanswered",
      });
      continue;
    }
    let turn = turns.at(-1);
    if (!turn || turn.status !== "unanswered") {
      turn = { ...newTurn(""), key: `m-${message.id}`, status: "unanswered" };
      turns.push(turn);
    }
    const refused = message.refusal !== null;
    turns[turns.length - 1] = {
      ...turn,
      rewrite: turn.rewrite ?? message.rewrite,
      status: refused ? "refused" : "answered",
      answer: refused ? "" : message.content,
      sources: message.sources ?? [],
      refusal: message.refusal,
      steps: finishedSteps(message.steps),
    };
  }
  return turns;
}
