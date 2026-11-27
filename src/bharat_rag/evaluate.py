"""Retrieval evaluation: hit@k and MRR against a JSONL file of questions.

Each line of the eval file looks like::

    {"id": "q01", "question": "...", "lang": "en", "expected_sources": ["pm_kisan_en.md"]}

A question counts as a hit@k if any of the top-k chunks comes from one of the
``expected_sources`` (a source may exist in both Hindi and English versions).
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bharat_rag.retrieval import HybridRetriever

DEFAULT_KS = (1, 3, 5)


@dataclass
class EvalCase:
    id: str
    question: str
    lang: str
    expected_sources: list[str]


@dataclass
class EvalReport:
    ks: tuple[int, ...]
    n: int
    hits: dict[int, float]
    mrr: float
    by_lang: dict[str, dict[str, float]] = field(default_factory=dict)
    misses: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "hit_at_k": {str(k): round(v, 4) for k, v in self.hits.items()},
            "mrr": round(self.mrr, 4),
            "by_lang": self.by_lang,
            "misses": self.misses,
        }

    def to_markdown(self) -> str:
        cols = [f"hit@{k}" for k in self.ks] + ["MRR"]
        lines = [
            "| subset | n | " + " | ".join(cols) + " |",
            "|---|---|" + "---|" * len(cols),
        ]

        def row(name: str, n: int, hits: dict[int, float], mrr: float) -> str:
            vals = [f"{hits[k]:.2f}" for k in self.ks] + [f"{mrr:.2f}"]
            return f"| {name} | {n} | " + " | ".join(vals) + " |"

        lines.append(row("all", self.n, self.hits, self.mrr))
        for lang, stats in sorted(self.by_lang.items()):
            lines.append(
                row(lang, int(stats["n"]), {k: stats[f"hit@{k}"] for k in self.ks}, stats["mrr"])
            )
        return "\n".join(lines)


def load_cases(path: Path) -> list[EvalCase]:
    cases = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            data = json.loads(line)
            cases.append(
                EvalCase(
                    id=str(data["id"]),
                    question=data["question"],
                    lang=data.get("lang", "?"),
                    expected_sources=list(data["expected_sources"]),
                )
            )
        except (KeyError, json.JSONDecodeError) as exc:
            raise ValueError(f"{path}:{line_no}: invalid eval case ({exc})") from exc
    return cases


def evaluate(
    retriever: HybridRetriever, cases: list[EvalCase], ks: tuple[int, ...] = DEFAULT_KS
) -> EvalReport:
    max_k = max(ks)
    hit_counts: dict[int, int] = dict.fromkeys(ks, 0)
    rr_total = 0.0
    lang_stats: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    misses: list[dict[str, Any]] = []

    for case in cases:
        results = retriever.search(case.question, k=max_k)
        sources = [r.chunk.source for r in results]
        expected = set(case.expected_sources)
        first = next((i for i, s in enumerate(sources, start=1) if s in expected), None)
        rr = 1.0 / first if first else 0.0
        rr_total += rr
        stats = lang_stats[case.lang]
        stats["n"] += 1
        stats["mrr"] += rr
        for k in ks:
            hit = first is not None and first <= k
            hit_counts[k] += hit
            stats[f"hit@{k}"] += hit
        if first is None or first > 1:
            misses.append(
                {"id": case.id, "question": case.question, "rank": first, "top": sources[:3]}
            )

    n = len(cases) or 1
    by_lang: dict[str, dict[str, float]] = {}
    for lang, stats in lang_stats.items():
        count = stats["n"]
        by_lang[lang] = {"n": count, "mrr": round(stats["mrr"] / count, 4)}
        for k in ks:
            by_lang[lang][f"hit@{k}"] = round(stats[f"hit@{k}"] / count, 4)
    return EvalReport(
        ks=ks,
        n=len(cases),
        hits={k: hit_counts[k] / n for k in ks},
        mrr=rr_total / n,
        by_lang=by_lang,
        misses=misses,
    )
