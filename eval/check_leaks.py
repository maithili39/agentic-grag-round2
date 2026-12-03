"""Wording the system code shares with the question sets: there should be none that matters.

    python eval/check_leaks.py

The brief rules out question-specific rules, and the judges read the code. This lists
every run of N or more words that a file the agent uses (code, prompts, comments)
shares with a public or hidden question, or with a public reference answer. Ordinary
phrases show up too ("at the 2028 summer olympics"), so the list is read, not enforced.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "hackathon_dataset_round2" / "hackathon-resources-round2"
N = 4


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def grams(words: list[str]) -> set[tuple[str, ...]]:
    return {tuple(words[i:i + N]) for i in range(len(words) - N + 1)}


def main() -> int:
    sources: dict[tuple[str, ...], str] = {}
    for name in ("questions_public", "questions_hidden"):
        for line in (DATA / f"{name}.jsonl").open(encoding="utf-8"):
            q = json.loads(line)
            for text in (q["question"], str(q.get("answer") or ""), str(q.get("note") or "")):
                for g in grams(tokens(text)):
                    sources.setdefault(g, q["qid"])
    files = [p for p in (ROOT / "agentic").rglob("*") if p.suffix in (".py", ".gsql") and "eval" not in p.parts]
    for path in sorted([*files, ROOT / "ask.py"]):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            hits = sorted({(" ".join(g), sources[g]) for g in grams(tokens(line)) if g in sources})
            if hits:
                print(f"{path.relative_to(ROOT).as_posix()}:{number}: " + "; ".join(f"'{t}' ({q})" for t, q in hits))
    return 0


if __name__ == "__main__":
    sys.exit(main())
