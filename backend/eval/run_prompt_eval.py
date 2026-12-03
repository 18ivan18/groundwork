"""Score answer prompt versions on the style suite (eval/prompts/answer_style.yaml).

Run from backend/:

    uv run python eval/run_prompt_eval.py ask --versions 1,2,3    # calls the LLM, resumable
    uv run python eval/run_prompt_eval.py score                   # offline: eval/prompt_results.md

`ask` sends each case's passages and question with each prompt version to one model (the answer
task's first, or `--model`, a name from conf/models.yaml), with no fallback, so the numbers are
that model's. Replies go to eval/prompt_runs/<run>.jsonl; cases the run already holds are skipped,
so a run stopped by a rate limit resumes where it stopped. `--repeat N` asks each case N times:
the model samples, and one reply per case says little about a rule it keeps half the time.

`score` checks every reply with the case's deterministic checks and writes the report.
"""

import argparse
import asyncio
import json
import re
import sys
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import yaml
from run_answer_eval import TokenPacer, git_commit, normalize_spacing

from groundwork.config import Settings
from groundwork.container import build_router
from groundwork.domain.models import Chunk, Document, ScoredPassage
from groundwork.ingestion.corpora_bundle import corpora_version, ensure_corpora
from groundwork.llm.base import LLMError, Message
from groundwork.llm.resilient import ResilientLLM
from groundwork.prompts.loader import Prompt, load_prompt
from groundwork.qa.citations import validate
from groundwork.qa.prompt import INSUFFICIENT_EVIDENCE, build_user_message

EVAL_DIR = Path(__file__).parent
SUITE = EVAL_DIR / "prompts" / "answer_style.yaml"
RUNS_DIR = EVAL_DIR / "prompt_runs"
REPORT = EVAL_DIR / "prompt_results.md"
# The suite's cases are short: about 1,000 tokens with the prompt.
DEFAULT_TOKENS_PER_MINUTE = 7000

Record = dict[str, Any]


@dataclass(frozen=True)
class Case:
    id: str
    category: str
    question: str
    passages: tuple[str, ...]
    refuse: bool = False
    must_match: tuple[str, ...] = ()
    must_not_match: tuple[str, ...] = ()
    first_before: tuple[str, str] | None = None
    cites: tuple[int, ...] = ()
    cites_all: tuple[int, ...] = ()


def _strings(value: object) -> tuple[str, ...]:
    return tuple(str(item) for item in value) if isinstance(value, list) else ()


def load_suite(path: Path = SUITE) -> list[Case]:
    cases = []
    for item in yaml.safe_load(path.read_text(encoding="utf-8"))["cases"]:
        first_before = _strings(item.get("first_before"))
        cases.append(
            Case(
                id=str(item["id"]),
                category=str(item["category"]),
                question=str(item["question"]),
                passages=_strings(item["passages"]),
                refuse=bool(item.get("refuse", False)),
                must_match=_strings(item.get("must_match")),
                must_not_match=_strings(item.get("must_not_match")),
                first_before=(first_before[0], first_before[1]) if first_before else None,
                cites=tuple(int(n) for n in item.get("cites", [])),
                cites_all=tuple(int(n) for n in item.get("cites_all", [])),
            )
        )
    ids = [c.id for c in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("Case ids must be unique")
    return cases


# Passages


def _section(text: str, heading: str) -> str:
    """The lines under `heading`, up to the next heading of the same or a higher level."""
    lines = text.splitlines()
    for start, line in enumerate(lines):
        match = re.match(r"^(#+) (.*)$", line)
        if match and match[2].strip() == heading:
            level = len(match[1])
            end = len(lines)
            for later in range(start + 1, len(lines)):
                found = re.match(r"^(#+) ", lines[later])
                if found and len(found[1]) <= level:
                    end = later
                    break
            return "\n".join(lines[start + 1 : end]).strip()
    raise ValueError(f"No heading {heading!r}")


def load_passages(case: Case, raw_dir: Path) -> list[ScoredPassage]:
    manifests: dict[str, dict[str, Any]] = {}
    passages = []
    for number, reference in enumerate(case.passages, start=1):
        path_part, _, heading = reference.partition("#")
        collection, key = path_part.split("/", 1)
        if collection not in manifests:
            manifest = json.loads((raw_dir / collection / "manifest.json").read_text())
            manifests[collection] = {d["key"]: d for d in manifest["documents"]}
        meta = manifests[collection][key]
        text = (raw_dir / collection / meta["filename"]).read_text(encoding="utf-8")
        body = _section(text, heading) if heading else text.strip()
        doc_date = date.fromisoformat(meta["doc_date"]) if meta.get("doc_date") else None
        document = Document(
            title=meta["title"],
            collection_id=collection,
            doc_type=meta["doc_type"],
            doc_date=doc_date,
            metadata=meta.get("metadata", {}),
            filename=meta["filename"],
            doc_id=key,
            ingested_at=datetime(2026, 1, 1, tzinfo=UTC),
        )
        section = (heading,) if heading else ()
        chunk = Chunk(f"{key}:{number}", key, body, section, None, 0, len(body))
        passages.append(ScoredPassage(chunk, document, number, number, 0.0, 1.0))
    return passages


# Checks


_TRAILING_CITATIONS = re.compile(r"([.!?])\s*((?:\[\d+\])+)")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“(€$])")
_MARKDOWN = re.compile(r"(^\s*([-*•]|\d+[.)]|#+)\s)|\*\*|```|^\s*\|", re.MULTILINE)


def sentences(text: str) -> list[str]:
    # "… minutes. [2]" cites the sentence before it: move the citation inside first.
    moved = _TRAILING_CITATIONS.sub(r"\2\1", text.strip())
    return [s for s in _SENTENCE_END.split(moved) if s.strip()]


@dataclass
class Checked:
    passed: dict[str, bool] = field(default_factory=dict)

    def add(self, name: str, ok: bool) -> None:
        self.passed[name] = ok

    @property
    def ok(self) -> bool:
        return all(self.passed.values())

    @property
    def failed(self) -> list[str]:
        return [name for name, ok in self.passed.items() if not ok]


def _found(pattern: str, text: str) -> re.Match[str] | None:
    return re.search(pattern, text, re.IGNORECASE)


def check(case: Case, reply: str) -> Checked:
    result = Checked()
    stripped = reply.strip()
    refused = stripped == INSUFFICIENT_EVIDENCE
    if case.refuse:
        result.add("refuses", refused)
        return result
    result.add("answers", INSUFFICIENT_EVIDENCE not in stripped)
    if not result.ok:
        return result
    validated = validate(stripped, len(case.passages))
    # Models write "5 minutes" with a narrow no-break space and "on-call" with a non-breaking
    # hyphen; the patterns are written with plain ones.
    # Bold or code marks around a fact still state it; plain prose is checked on its own below.
    text = normalize_spacing(validated.text).replace("**", "").replace("`", "")
    for pattern in case.must_match:
        result.add(f"says /{pattern}/", _found(pattern, text) is not None)
    for pattern in case.must_not_match:
        result.add(f"never says /{pattern}/", _found(pattern, text) is None)
    if case.first_before:
        first, second = case.first_before
        a, b = _found(first, text), _found(second, text)
        result.add(
            f"/{first}/ before /{second}/", a is not None and (b is None or a.start() < b.start())
        )
    cited = set(validated.cited_ids_in_order)
    if case.cites:
        result.add(f"cites one of {list(case.cites)}", bool(cited & set(case.cites)))
    if case.cites_all:
        result.add(f"cites all of {list(case.cites_all)}", set(case.cites_all) <= cited)
    # Format rules, on every answer. The original reply: renumbering would hide dropped ids.
    parts = sentences(reply)
    result.add("every sentence cites", bool(parts) and all("[" in s or "【" in s for s in parts))
    result.add("cites only real passages", not validated.dropped_ids)
    # The prompts ask for two to five; a complete one-sentence answer is not a fault.
    result.add("at most 5 sentences", 1 <= len(parts) <= 5)
    result.add("plain prose", _MARKDOWN.search(stripped) is None)
    return result


# Asking


def read_run(path: Path) -> list[Record]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def append(path: Path, record: Record) -> None:
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


async def ask_case(
    llm: ResilientLLM, prompt: Prompt, case: Case, raw_dir: Path, max_tokens: int
) -> Record:
    passages = load_passages(case, raw_dir)
    message = build_user_message(case.question, passages)
    record: Record = {"type": "reply", "case": case.id, "version": prompt.version}
    try:
        completion = await llm.complete(
            prompt.text, [Message("user", message)], max_tokens=max_tokens
        )
    except LLMError as error:
        # A rate limit or a lost connection that outlasted the retries says nothing about the
        # prompt: stop, so the run resumes later. Anything else is recorded.
        if error.transient:
            raise

        return {**record, "error": str(error)}
    usage = completion.usage
    return {
        **record,
        "reply": completion.text,
        "model": completion.model,
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "cost_usd": usage.cost_usd,
    }


async def ask(settings: Settings, args: argparse.Namespace, cases: list[Case]) -> int:
    router = build_router(settings)
    llm = router.for_task("answer")
    if args.model:
        chosen = [route for route in llm.chain if route.name == args.model]
        if not chosen:
            sys.exit(f"{args.model} is not in the answer task's chain, or has no API key.")
        llm = ResilientLLM("answer", chosen)
    else:
        llm = llm.only_first()
    route = llm.chain[0]
    raw_dir = ensure_corpora(settings)
    name = args.run or f"{datetime.now(UTC).date().isoformat()}-{route.name}"
    path = RUNS_DIR / f"{name}.jsonl"
    records = read_run(path)
    if not records:
        RUNS_DIR.mkdir(exist_ok=True)
        append(
            path,
            {
                "type": "run",
                "model": route.model,
                "model_name": route.name,
                "corpora_version": corpora_version(raw_dir),
                "commit": git_commit(),
                "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
            },
        )
    elif records[0]["model"] != route.model:
        sys.exit(f"{path.name} was run with {records[0]['model']}, not {route.model}.")
    done: dict[tuple[str, int], int] = defaultdict(int)
    for record in records[1:]:
        if record["type"] == "reply" and "error" not in record:
            done[(record["case"], record["version"])] += 1

    only = set(args.only.split(",")) if args.only else None
    pacer = TokenPacer(args.tokens_per_minute)
    versions = [int(v) for v in args.versions.split(",")]
    for version in versions:
        prompt = load_prompt("answer", version, settings.prompts_dir)
        for case in cases:
            if only is not None and case.id not in only:
                continue
            for _ in range(args.repeat - done[(case.id, version)]):
                await asyncio.sleep(pacer.wait())
                try:
                    record = await ask_case(llm, prompt, case, raw_dir, settings.llm_max_tokens)
                except LLMError as error:
                    print(f"Stopped: {error} Run the same command later to resume.")
                    return 2
                tokens = (record.get("input_tokens") or 0) + (record.get("output_tokens") or 0)
                pacer.record(tokens or None)
                append(path, record)
                status = "error" if "error" in record else "ok"
                print(f"v{version} {case.id}: {status}")
    print(f"Saved to {path}")
    return 0


# Scoring


@dataclass(frozen=True)
class Scored:
    case: Case
    version: int
    checked: Checked | None  # None: the call failed
    reply: str


def score(cases: Sequence[Case], records: Sequence[Record]) -> list[Scored]:
    by_id = {c.id: c for c in cases}
    scored = []
    for record in records:
        if record["type"] != "reply" or record["case"] not in by_id:
            continue
        case = by_id[record["case"]]
        if "error" in record:
            scored.append(Scored(case, record["version"], None, record["error"]))
        else:
            scored.append(
                Scored(case, record["version"], check(case, record["reply"]), record["reply"])
            )
    return scored


def _rate(items: Sequence[Scored]) -> str:
    """Passing replies of those that came back: a failed call says nothing about the prompt."""
    replies = [s.checked for s in items if s.checked is not None]
    if not replies:
        return "—"
    return f"{sum(1 for c in replies if c.ok)}/{len(replies)}"


def report(name: str, header: Record, scored: Sequence[Scored], cases: Sequence[Case]) -> str:
    versions = sorted({s.version for s in scored})
    categories = list(dict.fromkeys(c.category for c in cases))
    lines = [
        "# Prompt style suite",
        "",
        f"Run `{name}`: model `{header['model']}`, corpora `{header.get('corpora_version')}`, "
        f"commit `{header['commit']}`. Cases: `eval/prompts/answer_style.yaml`. "
        f"Raw replies: `eval/prompt_runs/{name}.jsonl`.",
        "",
        "A case passes when every one of its checks passes. Cells count passing replies.",
        "",
        "| Category | " + " | ".join(f"answer-{v}" for v in versions) + " |",
        "|---|" + "---|" * len(versions),
    ]
    for category in [*categories, "all"]:
        cells = [
            _rate([s for s in scored if s.version == v and category in (s.case.category, "all")])
            for v in versions
        ]
        label = "**all**" if category == "all" else category
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    failed_calls = [
        sum(1 for s in scored if s.version == v and s.checked is None) for v in versions
    ]
    if any(failed_calls):
        lines.append("| *calls failed, not counted* | " + " | ".join(map(str, failed_calls)) + " |")

    lines += ["", "## Failed checks", ""]
    for version in versions:
        counts: dict[str, int] = defaultdict(int)
        for s in scored:
            if s.version != version:
                continue
            if s.checked is None:
                counts["call failed"] += 1
                continue
            for name_ in s.checked.failed:
                key = re.sub(r" /.*/| \[.*\]", " …", name_)
                counts[key] += 1
        summary = ", ".join(f"{k} x{n}" for k, n in sorted(counts.items(), key=lambda i: -i[1]))
        lines.append(f"- **answer-{version}:** {summary or 'none'}")

    lines += ["", "## Replies that failed", ""]
    for s in scored:
        if s.checked is not None and s.checked.ok:
            continue
        failed = "call failed" if s.checked is None else ", ".join(s.checked.failed)
        reply = s.reply.replace("\n", " ").replace("|", "\\|")
        lines.append(f"- answer-{s.version} `{s.case.id}` ({failed}): {reply}")
    return "\n".join(lines) + "\n"


def latest_run() -> str | None:
    runs = sorted(RUNS_DIR.glob("*.jsonl"), key=lambda p: p.stat().st_mtime)
    return runs[-1].stem if runs else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=["ask", "score"])
    parser.add_argument("--versions", default="1,2", help="Comma-separated answer prompt versions.")
    parser.add_argument("--model", help="A model name from conf/models.yaml.")
    parser.add_argument(
        "--run", help="Run name. Default: today and the model for ask, latest for score."
    )
    parser.add_argument("--only", help="Comma-separated case ids.")
    parser.add_argument("--repeat", type=int, default=1, help="Replies per case and version.")
    parser.add_argument("--tokens-per-minute", type=int, default=DEFAULT_TOKENS_PER_MINUTE)
    args = parser.parse_args()

    settings = Settings()
    cases = load_suite()
    if args.command == "ask":
        sys.exit(asyncio.run(ask(settings, args, cases)))
    name = args.run or latest_run()
    if name is None:
        sys.exit("No runs yet. Run `ask` first.")
    records = read_run(RUNS_DIR / f"{name}.jsonl")
    REPORT.write_text(report(name, records[0], score(cases, records), cases), encoding="utf-8")
    print(f"Wrote {REPORT}")


if __name__ == "__main__":
    main()
