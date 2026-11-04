"""Measure retrieval quality: for each question we know which document holds the answer."""

import json
from pathlib import Path

from .retrieval import Retriever


def evaluate(retriever: Retriever, questions: list[dict], k: int = 3) -> dict:
    if not questions:
        raise ValueError("no questions to evaluate")
    hit1 = hitk = 0
    rr_total = 0.0
    misses = []
    for item in questions:
        ranked_sources = []
        for chunk, _ in retriever.search(item["question"], k=10):
            if chunk.source not in ranked_sources:
                ranked_sources.append(chunk.source)
        want = item["source"]
        rank = ranked_sources.index(want) + 1 if want in ranked_sources else None
        hit1 += rank == 1
        hitk += rank is not None and rank <= k
        rr_total += 1.0 / rank if rank else 0.0
        if rank != 1:
            misses.append({"question": item["question"], "expected": want, "got": ranked_sources[:3]})
    n = len(questions)
    return {"questions": n, "hit@1": hit1 / n, f"hit@{k}": hitk / n, "mrr": rr_total / n, "misses": misses}


def load_questions(path: str | Path) -> list[dict]:
    """Load [{"question": ..., "source": "file.md"}, ...] and check its shape."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from None
    ok = isinstance(data, list) and all(
        isinstance(q, dict) and isinstance(q.get("question"), str) and isinstance(q.get("source"), str) for q in data
    )
    if not ok:
        raise ValueError(f'{path} must be a list of {{"question": "...", "source": "file.md"}} objects')
    return data
