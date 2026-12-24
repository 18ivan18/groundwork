# The agent and the router

Written by `eval/run_agent_eval.py score` from the run `agent-1`.

## Router

**route-3 is not finished: 26 of 49 questions asked.** On the 26 that route-2 was also asked, route-3 has 25 right and route-2 25.

### route-3

25/26 right, with `openai/gpt-oss-20b`. Median 356 ms, 95th percentile 539 ms; 0 took longer than the 4 s after which the app goes to plain RAG.

| Belongs to | Routed to rag | Routed to agent |
|---|---|---|
| rag | 24 | 0 |
| agent | 1 | 1 |

Wrong:

- k8s-26 to rag: Which Service type is the default, and from which port range are NodePorts allocated? (*Because it asks for a single fact.*)

### route-2

39/46 right, with `openai/gpt-oss-20b`. Median 254 ms, 95th percentile 500 ms; 0 took longer than the 4 s after which the app goes to plain RAG.

| Belongs to | Routed to rag | Routed to agent |
|---|---|---|
| rag | 28 | 0 |
| agent | 7 | 11 |

Wrong:

- k8s-26 to rag: Which Service type is the default, and from which port range are NodePorts allocated? (*The question asks for a single fact about a specific topic.*)
- k8s-27 to rag: How big can a ConfigMap and a Secret each be? (*It asks for a single fact about size limits.*)
- nw-17 to rag: Can we deploy to production on Thursday 2 April 2026? (*It asks for a single fact about a date.*)
- nw-18 to rag: Was the Q1 2026 cloud hosting overspend allowed by the budget rules? (*Single fact about budget rules*)
- nw-19 to rag: If a SEV1 incident happens at night, who can grant production write access without the form, and for how long? (*Because it asks for a specific policy detail.*)
- bk-12 to rag: What happened to the engineer's thumb, and what was the engineer's name? (*It asks for a single fact about one person.*)
- rt-09 to rag: If I travel for four days and eat out every day, how much can I claim in total for meals? (*It asks for a single fact about meal claim limits.*)

### route-1

38/46 right, with `openai/gpt-oss-20b`. Median 256 ms, 95th percentile 551 ms; 0 took longer than the 4 s after which the app goes to plain RAG.

| Belongs to | Routed to rag | Routed to agent |
|---|---|---|
| rag | 28 | 0 |
| agent | 8 | 10 |

Wrong:

- k8s-25 to rag: What is the default backoff limit of a Job, and how many revisions does a StatefulSet keep by default? (*Both are single facts.*)
- k8s-26 to rag: Which Service type is the default, and from which port range are NodePorts allocated? (*Because it asks for a specific fact.*)
- k8s-27 to rag: How big can a ConfigMap and a Secret each be? (*It asks for a specific fact about size limits.*)
- nw-17 to rag: Can we deploy to production on Thursday 2 April 2026? (*The date is a Friday, not Thursday.*)
- nw-18 to rag: Was the Q1 2026 cloud hosting overspend allowed by the budget rules? (*The question asks for a specific fact about budget rules for a particular quarter.*)
- nw-19 to rag: If a SEV1 incident happens at night, who can grant production write access without the form, and for how long? (*The question asks for a specific fact about incident procedures.*)
- bk-12 to rag: What happened to the engineer's thumb, and what was the engineer's name? (*It asks for a specific fact about a single event.*)
- bk-13 to rag: Where do Elizabeth Bennet and Mr. Darcy each live: what are their homes called? (*It is a single fact question.*)

## The agent's engines against plain RAG, multi-hop questions

Not measured yet: `uv run python eval/run_agent_eval.py ask`.
