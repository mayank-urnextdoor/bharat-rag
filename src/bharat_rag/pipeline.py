"""Retrieve → prompt → answer, with citation checking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from bharat_rag.llm import LLMProvider
from bharat_rag.prompt import NOT_FOUND, build_prompt, extract_citations, is_not_found
from bharat_rag.query import Language, detect_language
from bharat_rag.retrieval import HybridRetriever, SearchResult


@dataclass
class Answer:
    question: str
    language: Language
    answer: str | None
    results: list[SearchResult]
    citations: list[tuple[str, int]] = field(default_factory=list)
    unknown_citations: list[tuple[str, int]] = field(default_factory=list)
    found: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "language": self.language,
            "answer": self.answer,
            "found": self.found,
            "citations": [f"[{s}:{p}]" for s, p in self.citations],
            "unknown_citations": [f"[{s}:{p}]" for s, p in self.unknown_citations],
            "chunks": [r.to_dict() for r in self.results],
        }


class RAGPipeline:
    def __init__(self, retriever: HybridRetriever, llm: LLMProvider | None = None) -> None:
        self.retriever = retriever
        self.llm = llm

    def retrieve(self, question: str, k: int = 5) -> list[SearchResult]:
        return self.retriever.search(question, k=k)

    def ask(self, question: str, k: int = 5, *, retrieve_only: bool = False) -> Answer:
        language = detect_language(question)
        results = self.retrieve(question, k=k)
        if retrieve_only:
            return Answer(question, language, None, results, found=bool(results))
        if not results:
            # Nothing matched lexically (or semantically): don't spend an LLM call.
            return Answer(question, language, NOT_FOUND[language], results, found=False)
        if self.llm is None:
            raise RuntimeError("No LLM provider configured; use retrieve_only=True.")

        prompt = build_prompt(question, [r.chunk for r in results], language)
        text = self.llm.complete(prompt.system, prompt.user)
        cited = extract_citations(text)
        known = {(r.chunk.source, r.chunk.page) for r in results}
        return Answer(
            question=question,
            language=language,
            answer=text,
            results=results,
            citations=[c for c in cited if c in known],
            unknown_citations=[c for c in cited if c not in known],
            found=not is_not_found(text),
        )
