"""Documents and a scripted contextualize LLM, for the tests of index builds."""

from pathlib import Path

from collection_builder import doc, write_collection

from groundwork.domain.models import DocumentMeta
from groundwork.ingestion.corpus import CorpusEntry, corpus_entries
from groundwork.llm.base import Completion, TextBlock, Usage
from groundwork.llm.fake import FakeLLM
from groundwork.llm.pricing import Price
from groundwork.llm.resilient import ResilientLLM, RetryPolicy, Route
from groundwork.prompts.loader import Prompt

META = DocumentMeta(
    title="ACME Corp · Form 10-K",
    collection_id="sec-10k",
    doc_type="10-K",
    doc_date=None,
    metadata={"company": "ACME Corp", "ticker": "ACME"},
    filename="acme.txt",
)
PRICE = Price(input=1.0, output=2.0, cache_read=0.1)
PROMPT = Prompt("contextualize", 1, "test", "Situate the chunk within the document.")


def about(subject: str) -> str:
    """Thirty different sentences, so no two chunks are the same text."""
    return " ".join(
        f"Step {step} explains {subject} to whoever is on call tonight." for step in range(30)
    )


def corpus(folder: Path) -> list[CorpusEntry]:
    """Two runbooks under `folder`/raw. One title has a word its text lacks: "Zebrafish"."""
    raw = folder / "raw"
    write_collection(
        raw,
        "northwind",
        [
            doc("rotation.md", title="Zebrafish rotation runbook"),
            doc("escalation.md", title="Escalation policy"),
        ],
        texts={"rotation.md": about("credential rotation"), "escalation.md": about("paging")},
    )
    return corpus_entries(raw)


def contextualize_task(fake: FakeLLM) -> ResilientLLM:
    route = Route(fake, "small-model", price=PRICE, name="small")
    return ResilientLLM("contextualize", [route], retry=RetryPolicy(max_attempts=1))


def replies(count: int) -> FakeLLM:
    """An LLM that answers `count` times, each with another context."""
    return FakeLLM(
        [
            Completion(
                (TextBlock(f"Situating context {i}."),),
                usage=Usage(input_tokens=100, output_tokens=10),
            )
            for i in range(count)
        ]
    )
