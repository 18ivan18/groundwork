"""Versioned prompt files and their lock."""

from pathlib import Path

import pytest

from groundwork.prompts.loader import (
    PromptError,
    load_prompt,
    lock_problems,
    read_prompt,
    update_lock,
)
from groundwork.qa.prompt import INSUFFICIENT_EVIDENCE

PROMPTS = Path("prompts")


def test_every_prompt_matches_its_lock() -> None:
    """A locked version never changes: a change is a new file with the next version."""
    assert lock_problems(PROMPTS) == []


def test_every_answer_prompt_asks_for_the_refusal_token() -> None:
    for path in (PROMPTS / "answer").glob("v*.md"):
        assert INSUFFICIENT_EVIDENCE in read_prompt(path).text, path.name


def test_the_newest_version_is_the_default() -> None:
    newest = max(int(p.stem[1:]) for p in (PROMPTS / "answer").glob("v*.md"))

    assert load_prompt("answer", directory=PROMPTS).version == newest


def write(directory: Path, name: str, version: int, text: str) -> Path:
    path = directory / name / f"v{version}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"---\nname: {name}\nversion: {version}\ndescription: test\n---\n{text}\n",
        encoding="utf-8",
    )
    return path


def test_a_changed_locked_version_fails(tmp_path: Path) -> None:
    path = write(tmp_path, "answer", 1, "Be brief.")
    assert update_lock(tmp_path) == ["answer-1"]

    write(tmp_path, "answer", 1, "Be very brief.")

    (problem,) = lock_problems(tmp_path)
    assert "answer-1 changed after it was locked" in problem
    assert "v2.md" in problem
    # Locking again never rewrites a locked version.
    assert update_lock(tmp_path) == []
    assert lock_problems(tmp_path) != []
    assert path.exists()


def test_a_new_version_must_be_locked(tmp_path: Path) -> None:
    write(tmp_path, "answer", 1, "Be brief.")
    update_lock(tmp_path)
    write(tmp_path, "answer", 2, "Be briefer.")

    (problem,) = lock_problems(tmp_path)
    assert "answer-2 is not in versions.lock" in problem
    assert update_lock(tmp_path) == ["answer-2"]
    assert lock_problems(tmp_path) == []


def test_a_description_change_is_not_a_text_change(tmp_path: Path) -> None:
    path = write(tmp_path, "answer", 1, "Be brief.")
    update_lock(tmp_path)

    path.write_text(path.read_text().replace("description: test", "description: other"))

    assert lock_problems(tmp_path) == []


def test_front_matter_must_match_the_path(tmp_path: Path) -> None:
    path = write(tmp_path, "answer", 1, "x")
    path.rename(path.with_name("v3.md"))

    with pytest.raises(PromptError, match="front matter says answer-1"):
        read_prompt(tmp_path / "answer" / "v3.md")
