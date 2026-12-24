# Groundwork

A retrieval-augmented assistant that answers questions over document collections, with per-user access
control, and measures its own retrieval and answer quality.

## Data

**Collection**:
A named group of documents that is indexed and searched together, such as `engineering` or `northwind`.
_Avoid_: dataset, folder

**Corpus**:
The documents of one collection that the demo indexes and the eval runs against, described by its manifest.
_Avoid_: test data, raw data

**Manifest**:
The record of a corpus: its source, licence, revision, and one entry per document with its key, access
groups and content hash.
_Avoid_: index, catalogue

**Corpora version**:
A numbered, unchanging release of all corpora together; every eval result names the one it was measured on.
_Avoid_: dataset version, data release, snapshot

**Corpus sync**:
The step that makes an index hold exactly the corpus documents the manifests describe, and leaves uploads alone.
_Avoid_: re-ingest, refresh, import

**Upload**:
A document a user added. It has no manifest key, whichever collection it is in, so no corpus sync changes it.
_Avoid_: user document, custom document

**Publication**:
A state of an index's contents that keyword search is built from, named by its generation and a random token;
a write isn't searchable by keyword until it is published.
_Avoid_: release, bump, version

**Eval set**:
The questions written to measure retrieval and answers, each pointing at corpus documents by manifest key.
_Avoid_: test data, benchmark, golden set

**Test fixture**:
A small file that a unit test reads, independent of any corpus.
_Avoid_: test data, sample corpus

**Claim**:
One checkable statement of an answer, with the passages it cites.
_Avoid_: sentence, fact

**Judge**:
The model that decides whether a claim's cited passages support it. Its scores count only once it is calibrated.
_Avoid_: grader, evaluator

**Calibration**:
Comparing the judge's verdicts with a person's labels of the same claims.
_Avoid_: tuning, validation

**Failure label**:
The one cause a person gives a wrong answer, from a fixed list. A computed suggestion is not a label.
_Avoid_: error type, tag

**Agent**:
The loop that answers a question in several steps by calling tools.
_Avoid_: assistant, bot

**Step**:
One model call of the agent and the tool calls it asked for, which run at the same time.
_Avoid_: turn, iteration

**Route**:
The choice between plain RAG and the agent for one question, with its reason.
_Avoid_: mode, classification

**Evidence**:
The numbered passages the agent's tools returned in one run; its answer may cite only these.
_Avoid_: context, results

**Ticket draft**:
A ticket the agent has written and nobody has approved. It is not a ticket.
_Avoid_: pending ticket

**Ticket**:
A draft that a person approved. Only it has a number.
_Avoid_: issue, task

**Approval**:
The agent's request to create a ticket or a memory, and the decision made on it. It is kept either way.
_Avoid_: confirmation, permission

**Paused run**:
A run whose state is saved while it waits for an approval. It ends when it is approved and finished, or rejected.
_Avoid_: suspended, pending run

**Memory**:
One thing a user asked the agent to remember and approved. It is data about that user, never evidence an answer can cite.
_Avoid_: note, preference, history

**Supervisor**:
The model call that hands each piece of a question to the researcher or the writer.
_Avoid_: orchestrator, manager
