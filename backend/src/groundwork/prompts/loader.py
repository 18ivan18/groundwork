"""Prompts as versioned files: `prompts/<name>/v<version>.md`, with front matter.

Every version stays in the repo, so any can be measured again, and `prompts/versions.lock` holds
the sha256 of each one's text. A locked version never changes: a change is a new file with the
next version, which the app then uses. The test suite fails when a file and the lock disagree.

    uv run python -m groundwork.prompts.loader --lock    # adds new versions to the lock
"""

import argparse
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_DIR = Path("./prompts")
LOCK_FILE = "versions.lock"

_FILE = re.compile(r"^v(\d+)\.md$")
_FRONT_MATTER = re.compile(r"\A---\n(.*?)\n---\n(.*)\Z", re.DOTALL)


class PromptError(ValueError):
    pass


@dataclass(frozen=True)
class Prompt:
    name: str
    version: int
    description: str
    text: str

    @property
    def label(self) -> str:
        """What answers, traces and eval records carry: "answer-2"."""
        return f"{self.name}-{self.version}"

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


def read_prompt(path: Path) -> Prompt:
    match = _FRONT_MATTER.match(path.read_text(encoding="utf-8"))
    if match is None:
        raise PromptError(f"{path}: no front matter between --- lines")
    meta = yaml.safe_load(match[1]) or {}
    file_match = _FILE.match(path.name)
    if file_match is None:
        raise PromptError(f"{path}: prompt files are named v<version>.md")
    prompt = Prompt(
        name=str(meta.get("name", "")),
        version=int(meta.get("version", -1)),
        description=str(meta.get("description", "")),
        # The final newline is the file's, not the prompt's.
        text=match[2].rstrip("\n"),
    )
    if prompt.name != path.parent.name or prompt.version != int(file_match[1]):
        raise PromptError(
            f"{path}: front matter says {prompt.label}, the path says "
            f"{path.parent.name}-{file_match[1]}"
        )
    if not prompt.description:
        raise PromptError(f"{path}: no description")
    return prompt


def all_prompts(directory: Path = DEFAULT_DIR) -> list[Prompt]:
    return [
        read_prompt(path) for path in sorted(directory.glob("*/v*.md")) if _FILE.match(path.name)
    ]


def load_prompt(name: str, version: int | None = None, directory: Path = DEFAULT_DIR) -> Prompt:
    """The given version, or the newest."""
    versions = {p.version: p for p in all_prompts(directory) if p.name == name}
    if not versions:
        raise PromptError(f"No prompt named {name} in {directory}")
    chosen = max(versions) if version is None else version
    if chosen not in versions:
        raise PromptError(f"No version {chosen} of prompt {name}")
    return versions[chosen]


def read_lock(directory: Path = DEFAULT_DIR) -> dict[str, dict[str, str]]:
    path = directory / LOCK_FILE
    if not path.exists():
        return {}
    lock: dict[str, dict[str, str]] = json.loads(path.read_text(encoding="utf-8"))
    return lock


def lock_problems(directory: Path = DEFAULT_DIR) -> list[str]:
    """How the files and the lock disagree; empty when they agree."""
    lock = read_lock(directory)
    problems = []
    seen: set[tuple[str, str]] = set()
    for prompt in all_prompts(directory):
        key = (prompt.name, str(prompt.version))
        seen.add(key)
        locked = lock.get(prompt.name, {}).get(str(prompt.version))
        if locked is None:
            problems.append(
                f"{prompt.label} is not in {LOCK_FILE}: run "
                "`uv run python -m groundwork.prompts.loader --lock`"
            )
        elif locked != prompt.sha256:
            problems.append(
                f"{prompt.label} changed after it was locked: restore it, and put the change in "
                f"v{prompt.version + 1}.md instead"
            )
    for name, versions in lock.items():
        for version in versions:
            if (name, version) not in seen:
                problems.append(f"{name}-{version} is locked but its file is gone")
    return problems


def update_lock(directory: Path = DEFAULT_DIR) -> list[str]:
    """Adds versions the lock lacks. Never rewrites a locked one; returns what it added."""
    lock = read_lock(directory)
    added = []
    for prompt in all_prompts(directory):
        versions = lock.setdefault(prompt.name, {})
        if str(prompt.version) not in versions:
            versions[str(prompt.version)] = prompt.sha256
            added.append(prompt.label)
    ordered = {
        name: dict(sorted(versions.items(), key=lambda item: int(item[0])))
        for name, versions in sorted(lock.items())
    }
    (directory / LOCK_FILE).write_text(json.dumps(ordered, indent=2) + "\n", encoding="utf-8")
    return added


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", action="store_true", help="add new versions to the lock")
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    args = parser.parse_args()
    if args.lock:
        added = update_lock(args.dir)
        print("Locked: " + (", ".join(added) if added else "nothing new"))
    problems = lock_problems(args.dir)
    for problem in problems:
        print(problem)
    raise SystemExit(1 if problems else 0)


if __name__ == "__main__":
    main()
