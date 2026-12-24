"""The faithfulness judge (D26): is every claim of an answer supported by the passages it cites?

Two calls per answer to the `judge` task's model, which must be of another family than the answer
model: one splits the answer into claims with their citations, one checks all of them against
the cited passages. A claim that cites nothing is unsupported without a call.

- **Faithfulness**: supported claims / claims. A partly supported claim is not supported.
- **Citation precision**: citations that support their claim / citations.

The judge is a model too. Its numbers mean nothing until they are compared with a person's labels
(`run_judge.py calibrate`).
"""

import html
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict

from groundwork.evals import CitedPassage, Verdict
from groundwork.llm.base import LLMError, Message, Usage
from groundwork.llm.resilient import ResilientLLM
from groundwork.prompts.loader import Prompt

# Reasoning counts as output, so this is well above the JSON itself.
JUDGE_MAX_TOKENS = 4096
UNCITED = "The claim cites no passage."

_TAG = re.compile(r"<(/?(?:question|answer|passage|claim))", re.IGNORECASE)


class SplitClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim: str
    citations: list[int]


class SplitAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claims: list[SplitClaim]


class ClaimVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim: int
    reason: str
    label: Verdict
    supporting: list[int]


class Verdicts(BaseModel):
    model_config = ConfigDict(extra="forbid")

    verdicts: list[ClaimVerdict]


@dataclass(frozen=True)
class CheckedClaim:
    claim: str
    citations: tuple[int, ...]
    label: Verdict
    reason: str
    supporting: tuple[int, ...]


@dataclass(frozen=True)
class Judgement:
    claims: tuple[CheckedClaim, ...]
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    model: str

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def _neutralise(text: str) -> str:
    """Text that cannot open or close one of the message's tags."""
    return _TAG.sub(r"&lt;\1", text)


def split_message(question: str, answer: str) -> str:
    return (
        f"<question>\n{_neutralise(question)}\n</question>\n\n"
        f"<answer>\n{_neutralise(answer)}\n</answer>"
    )


def check_message(claims: Sequence[SplitClaim], passages: Sequence[CitedPassage]) -> str:
    blocks = [
        f'<passage id="{p.id}" source="{html.escape(f"{p.title}, {p.section}", quote=True)}">\n'
        f"{_neutralise(p.text)}\n</passage>"
        for p in passages
    ]
    blocks += [
        f'<claim id="{number}" cites="{", ".join(map(str, claim.citations))}">\n'
        f"{_neutralise(claim.claim)}\n</claim>"
        for number, claim in enumerate(claims, start=1)
    ]
    return "\n\n".join(blocks)


def _total(usages: Sequence[Usage]) -> tuple[int, int, float | None]:
    costs = [u.cost_usd for u in usages if u.cost_usd is not None]
    return (
        sum((u.input_tokens or 0) + u.cache_read_tokens for u in usages),
        sum(u.output_tokens or 0 for u in usages),
        sum(costs) if costs else None,
    )


class Judge:
    def __init__(self, llm: ResilientLLM, split_prompt: Prompt, check_prompt: Prompt) -> None:
        self.llm = llm
        self.split_prompt = split_prompt
        self.check_prompt = check_prompt

    async def judge(
        self, question: str, answer: str, passages: Sequence[CitedPassage]
    ) -> Judgement:
        """Every claim of the answer with its verdict. Raises LLMError when a call fails, or when
        the verdicts don't cover the claims: a claim is never silently left out."""
        split = await self.llm.structured(
            self.split_prompt.text,
            [Message("user", split_message(question, answer))],
            SplitAnswer,
            max_tokens=JUDGE_MAX_TOKENS,
        )
        usages = [split.completion.usage]
        known = {p.id for p in passages}
        claims = [
            SplitClaim(
                claim=" ".join(c.claim.split()),
                # Only what the answer can cite: the judge may misread a number.
                citations=sorted({n for n in c.citations if n in known}),
            )
            for c in split.value.claims
            if c.claim.strip()
        ]
        cited = [c for c in claims if c.citations]
        verdicts: dict[int, ClaimVerdict] = {}
        if cited:
            used = {n for c in cited for n in c.citations}
            checked = await self.llm.structured(
                self.check_prompt.text,
                [Message("user", check_message(cited, [p for p in passages if p.id in used]))],
                Verdicts,
                max_tokens=JUDGE_MAX_TOKENS,
            )
            usages.append(checked.completion.usage)
            verdicts = {v.claim: v for v in checked.value.verdicts}
            if set(verdicts) != set(range(1, len(cited) + 1)):
                raise LLMError("The judge did not give one verdict per claim.")
        results = []
        number = 0
        for claim in claims:
            if not claim.citations:
                results.append(CheckedClaim(claim.claim, (), "unsupported", UNCITED, ()))
                continue
            number += 1
            verdict = verdicts[number]
            supporting = (
                ()
                if verdict.label == "unsupported"
                else tuple(sorted(set(verdict.supporting) & set(claim.citations)))
            )
            results.append(
                CheckedClaim(
                    claim.claim,
                    tuple(claim.citations),
                    verdict.label,
                    " ".join(verdict.reason.split()),
                    supporting,
                )
            )
        tokens_in, tokens_out, cost = _total(usages)
        return Judgement(tuple(results), tokens_in, tokens_out, cost, split.completion.model)


def faithfulness(claims: Sequence[Any]) -> float | None:
    """Supported claims / claims; None without claims. Takes CheckedClaim or JudgedClaim."""
    return sum(c.label == "supported" for c in claims) / len(claims) if claims else None


def citation_precision(claims: Sequence[Any]) -> float | None:
    """Citations that support their claim / citations; None without citations."""
    citations = sum(len(c.citations) for c in claims)
    return sum(len(c.supporting) for c in claims) / citations if citations else None
