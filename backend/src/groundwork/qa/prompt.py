"""The user message sent with the answer prompt."""

import html
import re
from collections.abc import Sequence

from groundwork.domain.models import ScoredPassage, section_label

# The answer prompt's text lives in prompts/answer/v<N>.md (prompts/loader.py); this module builds
# the user message it is paired with. A change to the passage format below changes what every
# version is measured on, so it needs a new prompt version and an eval rerun too.

# The reply every answer prompt asks for when the passages do not answer the question.
INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"

_PASSAGE_TAG = re.compile(r"<(/?passage)", re.IGNORECASE)


def passage_source(passage: ScoredPassage) -> str:
    """Where a passage comes from: "Apple Inc. · Form 10-K, dated 2026-09-26, Item 7"."""
    document = passage.document
    parts = [document.title]
    if document.doc_date:
        parts.append(f"dated {document.doc_date.isoformat()}")
    if section := section_label(passage.chunk):
        parts.append(section)
    return ", ".join(parts)


def format_passage(number: int, passage: ScoredPassage, *, ids: bool = False) -> str:
    """One passage as the models read it; with `ids`, naming the chunk and document an agent's
    tools take."""
    # Titles and text can come from uploads, so neither may break out of the delimiters. Only the
    # tag is escaped in the text: full escaping would make the model quote "AT&amp;T".
    source = html.escape(passage_source(passage), quote=True)
    text = _PASSAGE_TAG.sub(r"&lt;\1", passage.chunk.text)
    named = (
        f' chunk_id="{passage.chunk.chunk_id}" document_id="{passage.document.doc_id}"'
        if ids
        else ""
    )
    return f'<passage id="{number}"{named} source="{source}">\n{text}\n</passage>'


def build_user_message(question: str, passages: Sequence[ScoredPassage]) -> str:
    blocks = [format_passage(number, p) for number, p in enumerate(passages, start=1)]
    return "\n\n".join([*blocks, f"<question>\n{question}\n</question>"])
