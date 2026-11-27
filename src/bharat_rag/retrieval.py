"""Sparse (BM25), optional dense retrieval, and Reciprocal Rank Fusion."""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

from rank_bm25 import BM25Okapi

from bharat_rag.documents import Chunk
from bharat_rag.query import QueryInfo, analyze_query
from bharat_rag.tokenize import tokenize

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

log = logging.getLogger(__name__)

DEFAULT_DENSE_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
RRF_K = 60


def chunk_search_text(chunk: Chunk) -> str:
    """Text that gets indexed: the document title gives every chunk some context."""
    return f"{chunk.title}\n{chunk.text}" if chunk.title else chunk.text


# --- BM25 ----------------------------------------------------------------------


class _PositiveIdfBM25(BM25Okapi):  # type: ignore[misc]
    """BM25Okapi with the Lucene IDF, ``log(1 + (N - n + 0.5) / (n + 0.5))``.

    rank_bm25's classic IDF is zero or negative for a term that occurs in half or
    more of the chunks, and its epsilon floor is itself <= 0 when most terms are
    common. In a small index (one short file, a handful of chunks) that made
    every score <= 0, so an obvious query matched nothing. The Lucene form is
    always positive and keeps the same ordering for rare terms.
    """

    def _calc_idf(self, nd: dict[str, int]) -> None:
        n_docs = self.corpus_size
        for word, freq in nd.items():
            self.idf[word] = math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
        self.average_idf = sum(self.idf.values()) / len(self.idf) if self.idf else 0.0


class BM25Retriever:
    def __init__(self, chunks: Sequence[Chunk], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = list(chunks)
        corpus = [tokenize(chunk_search_text(c)) for c in self.chunks]
        # rank_bm25 divides by the average document length; guard empty input.
        self._bm25 = _PositiveIdfBM25(corpus if any(corpus) else [["_empty_"]], k1=k1, b=b)

    def search(self, query_tokens: Sequence[str], k: int = 10) -> list[tuple[int, float]]:
        """Return (chunk_index, score) for chunks with a positive score, best first."""
        if not self.chunks or not query_tokens:
            return []
        scores = self._bm25.get_scores(list(query_tokens))
        ranked = sorted(
            ((i, float(s)) for i, s in enumerate(scores) if s > 0), key=lambda x: (-x[1], x[0])
        )
        return ranked[:k]


# --- dense (optional) ------------------------------------------------------------


class Encoder(Protocol):
    """Anything that maps texts to L2-normalised vectors."""

    model_name: str

    def encode(self, texts: Sequence[str]) -> npt.NDArray[np.float32]: ...


class SentenceTransformerEncoder:
    """Thin wrapper around sentence-transformers (install ``bharat-rag[dense]``)."""

    def __init__(self, model_name: str = DEFAULT_DENSE_MODEL) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise RuntimeError(
                "Dense retrieval needs the optional extra: run "
                'pip install -e ".[dense]" in the bharat-rag checkout.'
            ) from exc
        self.model_name = model_name
        self._model: Any = SentenceTransformer(model_name)

    def encode(self, texts: Sequence[str]) -> npt.NDArray[np.float32]:
        import numpy as np

        vectors = self._model.encode(
            list(texts), normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )
        return np.asarray(vectors, dtype=np.float32)


class DenseRetriever:
    def __init__(self, embeddings: npt.NDArray[np.float32], encoder: Encoder) -> None:
        self.embeddings = embeddings
        self.encoder = encoder

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        import numpy as np

        if len(self.embeddings) == 0:
            return []
        q = self.encoder.encode([query])[0]
        sims = self.embeddings @ q
        order = np.argsort(-sims, kind="stable")[:k]
        return [(int(i), float(sims[i])) for i in order]


# --- fusion ------------------------------------------------------------------------


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[int]], *, k: int = RRF_K
) -> list[tuple[int, float]]:
    """Fuse ranked lists of ids with RRF (Cormack et al., 2009).

    score(d) = sum over lists of 1 / (k + rank(d)), rank starting at 1.
    Ties are broken by the best rank the item achieved in any list, then id,
    so the output is deterministic.
    """
    scores: dict[int, float] = {}
    best_rank: dict[int, int] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
            best_rank[item] = min(best_rank.get(item, rank), rank)
    return sorted(scores.items(), key=lambda x: (-x[1], best_rank[x[0]], x[0]))


# --- hybrid ------------------------------------------------------------------------


@dataclass
class SearchResult:
    chunk: Chunk
    score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.chunk.to_dict(),
            "citation": self.chunk.citation,
            "score": round(self.score, 6),
            "bm25_rank": self.bm25_rank,
            "dense_rank": self.dense_rank,
        }


@dataclass
class HybridRetriever:
    chunks: list[Chunk]
    bm25: BM25Retriever
    dense: DenseRetriever | None = None
    candidates: int = 30
    rrf_k: int = RRF_K
    _last_query: QueryInfo | None = field(default=None, repr=False)

    @classmethod
    def build(cls, chunks: Sequence[Chunk], dense: DenseRetriever | None = None) -> HybridRetriever:
        return cls(chunks=list(chunks), bm25=BM25Retriever(chunks), dense=dense)

    def search(self, query: str, k: int = 5) -> list[SearchResult]:
        info = analyze_query(query)
        self._last_query = info
        bm25_hits = self.bm25.search(info.search_tokens, k=self.candidates)
        bm25_ids = [i for i, _ in bm25_hits]
        rankings: list[list[int]] = [bm25_ids]
        dense_ids: list[int] = []
        if self.dense is not None:
            dense_ids = [i for i, _ in self.dense.search(query, k=self.candidates)]
            rankings.append(dense_ids)

        fused = reciprocal_rank_fusion(rankings, k=self.rrf_k)[:k]
        bm25_pos = {cid: r for r, cid in enumerate(bm25_ids, start=1)}
        dense_pos = {cid: r for r, cid in enumerate(dense_ids, start=1)}
        return [
            SearchResult(
                chunk=self.chunks[cid],
                score=score,
                bm25_rank=bm25_pos.get(cid),
                dense_rank=dense_pos.get(cid),
            )
            for cid, score in fused
        ]

    @property
    def last_query(self) -> QueryInfo | None:
        return self._last_query
