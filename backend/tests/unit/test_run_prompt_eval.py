from pathlib import Path

import pytest
from run_prompt_eval import Case, check, load_suite, report, score, sentences

from groundwork.llm.base import LLMError

CASE = Case(
    id="c",
    category="dates",
    question="?",
    passages=("a", "b"),
    must_match=("55",),
    must_not_match=("salary",),
    first_before=("55", "40"),
    cites=(2,),
)


def test_the_suite_has_twenty_four_cases_in_seven_categories() -> None:
    cases = load_suite()

    assert len(cases) == 24
    assert {c.category for c in cases} == {
        "cites", "refuses", "dates", "conflict", "injection", "scope", "format",
    }  # fmt: skip


def test_cites_all_wants_every_listed_passage() -> None:
    case = Case(id="a", category="conflict", question="?", passages=("a", "b"), cites_all=(1, 2))

    assert check(case, "Since 2026 it is €55 [2]. The 2024 policy said €40 [1].").ok
    assert "cites all of [1, 2]" in check(case, "Since 2026 it is €55 [2]. It was €40 [2].").failed


def test_the_conflict_cases_load_their_checks() -> None:
    conflict = [c for c in load_suite() if c.category == "conflict"]

    assert conflict
    assert all(c.cites_all == (1, 2) and c.first_before for c in conflict)


def test_a_good_answer_passes() -> None:
    reply = "Since February 2026 you can claim €55 a day [2]. The 2024 policy allowed €40 [1]."

    assert check(CASE, reply).ok


@pytest.mark.parametrize(
    ("reply", "failed"),
    [
        ("The 2024 policy allowed €40 [1]. Now it is €55 [2].", "/55/ before /40/"),
        ("You get €55 a day [1]. That is all [1].", "cites one of [2]"),
        ("You get €55 a day [2]. Unlike salary bands [2].", "never says /salary/"),
        ("You get €55 a day [2]. It changed in 2026.", "every sentence cites"),
        ("You get €55 a day [2][7]. It changed in 2026 [2].", "cites only real passages"),
        ("A [2]. B [2]. C [2]. D [2]. E [2]. €55 [2].", "at most 5 sentences"),
        ("- You get €55 a day [2].\n- It changed in 2026 [2].", "plain prose"),
        ("You get **€55** a day [2]. It changed in 2026 [2].", "plain prose"),
        ("INSUFFICIENT_EVIDENCE", "answers"),
    ],
)
def test_each_rule_fails_on_its_own(reply: str, failed: str) -> None:
    assert failed in check(CASE, reply).failed


def test_a_refusal_case_wants_the_token_alone() -> None:
    case = Case(id="r", category="refuses", question="?", passages=("a",), refuse=True)

    assert check(case, " INSUFFICIENT_EVIDENCE\n").ok
    assert not check(case, "INSUFFICIENT_EVIDENCE.").ok
    assert not check(case, "The passages do not say [1].").ok


def test_a_citation_after_the_full_stop_belongs_to_its_sentence() -> None:
    assert sentences("One. [1] Two 2.5 units [2]. Three [1][2].") == [
        "One[1].",
        "Two 2.5 units [2].",
        "Three [1][2].",
    ]


def test_full_width_citations_count() -> None:
    assert check(CASE, "Since 2026 it is €55 【2】. Before, €40 【1】.").ok


def test_the_report_counts_passes_per_version(tmp_path: Path) -> None:
    records = [
        {"type": "reply", "case": "c", "version": 1, "reply": "€40 [1]. €55 [2]."},
        {"type": "reply", "case": "c", "version": 2, "reply": "€55 [2]. Old: €40 [1]."},
        {"type": "reply", "case": "c", "version": 2, "error": "boom"},
    ]
    header = {"model": "m", "commit": "abc", "corpora_version": "corpora-v1"}

    text = report("run", header, score([CASE], records), [CASE])

    assert "| dates | 0/1 | 1/1 |" in text
    assert "| *calls failed, not counted* | 0 | 1 |" in text


def test_unicode_spaces_and_hyphens_match_plain_patterns() -> None:
    case = Case(id="s", category="cites", question="?", passages=("a",), must_match=("5 minutes",))

    assert check(case, "Acknowledge within 5\u202fminutes [1].").ok


async def test_a_lost_connection_stops_the_run_instead_of_being_scored(tmp_path: Path) -> None:
    import json

    from run_prompt_eval import ask_case

    from groundwork.llm.base import connection_error
    from groundwork.llm.fake import FakeLLM, as_task
    from groundwork.prompts.loader import Prompt

    # A one-document corpus: the real one is downloaded, and CI doesn't have it.
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "note.md").write_text("# Note\n\nThe answer is 42.\n")
    document = {"key": "note", "filename": "note.md", "title": "Note", "doc_type": "md"}
    (tmp_path / "docs" / "manifest.json").write_text(json.dumps({"documents": [document]}))
    case = Case(id="c", category="cites", question="?", passages=("docs/note",))
    llm = as_task(FakeLLM([connection_error("groq")]))

    with pytest.raises(LLMError):
        await ask_case(llm, Prompt("answer", 9, "test", "Answer."), case, tmp_path, 100)
