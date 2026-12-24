// A turn is one question and what came back for it. Saved turns are rebuilt from the messages
// API; the turn being asked is built up from the stream's events by applyEvent.
import type {
  AgentCall,
  AgentStep,
  AnswerEvent,
  Approval,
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
  worker: string | null;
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
  /** The agent waits for a decision on the last of `approvals`. */
  | "paused"
  | "answered"
  /** The user rejected what the agent asked to do, which ended the run. */
  | "rejected"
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
  /** Who makes the agent's model call in progress, when a supervisor shares the work. */
  worker: string | null;
  /** What the agent asked approval for, in order. */
  approvals: Approval[];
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
    worker: null,
    approvals: [],
    routeReason: null,
    run: null,
  };
}

export const isInProgress = (turn: Turn) => turn.status === "searching" || turn.status === "writing";

/** The last request, which was the one waiting, as it is now that it was decided. */
function withDecision(approvals: Approval[], decided: Approval): Approval[] {
  return [...approvals.slice(0, -1), decided];
}

/** Fold one stream event into the turn being asked or resumed. */
export function applyEvent(turn: Turn, event: StreamEvent): Turn {
  if (event.type === "approved" && turn.status === "paused") {
    return {
      ...turn,
      status: "searching",
      approvals: withDecision(turn.approvals, event.data),
    };
  }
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
      return { ...turn, status: "searching", preview: "", worker: event.data.worker };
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
          { step, worker: turn.worker, calls: [...calls, { ...call, result: null }] },
        ],
      };
    }
    case "tool_result": {
      const { step, ...result } = event.data;
      return { ...turn, steps: withResult(turn, step, result) };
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
    case "approval": {
      const { data } = event;
      return {
        ...turn,
        status: "paused",
        preview: "",
        rewrite: data.rewrite ?? turn.rewrite,
        approvals: [...turn.approvals, data.approval],
      };
    }
    case "approved":
      return turn;
    case "error":
      // The partial preview goes: it was never checked.
      return { ...turn, status: "failed", preview: "", error: event.data.message };
    case "done":
      return turn;
  }
}

/** The turn's steps with one call's result. A run resumed after a reload has no call waiting for
 * it: the saved steps hold only calls that had finished. */
function withResult(turn: Turn, step: number, result: AgentCall): LiveStep[] {
  const steps = turn.steps ?? [];
  const known = steps.find((each) => each.step === step) ?? {
    step,
    worker: turn.worker,
    calls: [],
  };
  const call = { ...result, result };
  const calls = known.calls.some((each) => each.id === result.id)
    ? known.calls.map((each) => (each.id === result.id ? call : each))
    : [...known.calls, call];
  return [...steps.filter((each) => each.step !== step), { ...known, calls }];
}

/** The turn once its request was rejected. */
export function rejectTurn(turn: Turn, rejected: Approval): Turn {
  return { ...turn, status: "rejected", approvals: withDecision(turn.approvals, rejected) };
}

function finishedSteps(steps: AgentStep[] | null): LiveStep[] | null {
  return (
    steps?.map(({ step, worker, calls }) => ({
      step,
      worker,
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
    const decision = message.approvals.at(-1)?.status;
    const status =
      decision === "pending"
        ? "paused"
        : decision === "rejected"
          ? "rejected"
          : refused
            ? "refused"
            : "answered";
    turns[turns.length - 1] = {
      ...turn,
      rewrite: turn.rewrite ?? message.rewrite,
      status,
      answer: refused ? "" : message.content,
      approvals: message.approvals,
      sources: message.sources ?? [],
      refusal: message.refusal,
      steps: finishedSteps(message.steps),
    };
  }
  return turns;
}
