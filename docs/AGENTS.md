# The agent's engines

`AGENT_ENGINE` in `.env` picks one. All three use the same model call (`agent/model_call.py`), tools,
numbered evidence, limits and events, so the chat and the API don't know which one ran.

| | `loop` | `graph` (default) | `supervisor` |
|---|---|---|---|
| What it is | A `while` loop of ours | A LangGraph graph with one worker | The same graph; a supervisor picks a researcher or a writer |
| Code | 174 lines (`agent/loop.py`) | 728 lines (`agent/graph/`), shared with the supervisor | (the same) |
| Can wait for approval | No: a ticket stays a draft, `remember` is not offered | Yes, across a restart | Yes |
| Extra model calls | None | None | One per hand-off |

## Hand loop or LangGraph

**What the graph makes easy.** Stopping in the middle. `interrupt()` and a Postgres checkpointer save a
run and continue it hours later in another process. In the loop we would have to write that ourselves:
what to save, when, and how to get back to the same line. Adding the supervisor was one more node.

**What it hides.**

- An interrupted node runs again **from its start** when resumed. Anything it did before the interrupt
  happens twice. So our nodes never create anything: the endpoint does, once, in a transaction.
- The state is saved for you, which means everything in it is saved. Passage text in a checkpoint would
  outlive a deleted document or a lost permission, so we save ids and hashes and read the text again.
- State has to be serialisable, while tools, evidence and totals are live objects. `graph/state.py` exists to
  convert between them. The loop has no such code.
- Control flow is in edges and `Command`s, so a stack trace shows LangGraph's frames and not the path
  through the agent.

**How each is tested.** `FakeLLM` plays a script and the tests read the events. The loop's tests run on
both engines, so a difference in behaviour is a failure. The graph's own tests add pausing, resuming in a
second API process's place, lost permissions during a pause, and the supervisor's routing.

**In short:** for a run that always finishes, the loop does the same with a quarter of the code. The graph
earns its place with the first thing that has to wait for a person.

## Single agent or supervisor

The supervisor decides who works next and gives them a task in words. The researcher has the search tools;
the writer has `create_ticket`, `remember` and `calculate`, and gets the findings with their cited passages,
not the researcher's transcript. That keeps each prompt short, and costs a model call per hand-off and
whatever the findings leave out.

**There are no numbers for this yet.** The comparison is written, and compares right answers, evidence found, steps, tool calls,
tokens and seconds for plain RAG and the three engines on the multi-hop questions:

    uv run python eval/run_agent_eval.py ask      # resumes when a rate limit stops it
    uv run python eval/run_agent_eval.py score    # writes eval/agent_results.md

Until it has run, `graph` is the default because it is the simplest engine that can pause, not because it
was shown to answer better.

## Approval

```mermaid
sequenceDiagram
    participant U as User
    participant A as API
    participant G as Graph
    participant D as Postgres
    U->>A: ask
    A->>G: run
    G->>D: interrupt before create_ticket: save the run
    A->>D: store the question and a pending approval
    A-->>U: approval event (the draft)
    Note over U,D: any time later, even after a restart
    U->>A: approve, with edits
    A->>D: one transaction: decision + ticket
    A-->>U: approved event (ticket number)
    A->>G: resume with the ticket number
    G->>D: read the passages again, with the owner's access now
    G-->>U: the rest of the run, then the answer
```

- **Reject** records the decision and the reason, deletes the saved run and creates nothing.
- **Who decides:** the user the run belongs to, or an admin for a ticket, who is told what
  was created and not shown the rest of the run. Anyone else gets the same 404 as for a run
  that doesn't exist.
- **Twice:** a decision names the approval the user was shown. A second click, or an old tab once the run has
  asked for something else, gets a 409. One approval can never make two tickets (`approval_id` is unique).
- **If the model fails afterwards,** the ticket exists, and the answer says so in a sentence written by code. The sentence is stored with the approval, so this
  holds even if the API stops. The saved run left behind is deleted by a later start of the API.
- **While a run waits,** its conversation takes no other question.

## Memories

`remember` goes through the same approval. An agent run is given up to three of the user's memories, the most
similar to the question, marked as data. They are listed and deleted under Settings.

A memory shapes an answer; it is not evidence. A question that only a memory could answer ("which currency
do I prefer?") is refused, because the answer cites no passage.

## Traces

LangGraph can send runs, with document text, to LangSmith when `LANGSMITH_TRACING` and an API key are set in the
environment. Nothing here sets them. Leave them unset unless that is what you want.
