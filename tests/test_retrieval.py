import numpy as np
import pytest

from bharat_rag.retrieval import (
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    chunk_search_text,
    reciprocal_rank_fusion,
)
from bharat_rag.tokenize import tokenize


def test_bm25_ranks_matching_devanagari_chunk_first(small_chunks):
    bm25 = BM25Retriever(small_chunks)
    hits = bm25.search(tokenize("छात्रवृत्ति की अंतिम तिथि"))
    assert hits
    assert small_chunks[hits[0][0]].source == "scholarship_hi.txt"


def test_bm25_returns_only_positive_scores(small_chunks):
    bm25 = BM25Retriever(small_chunks)
    assert bm25.search(tokenize("quantum chromodynamics")) == []
    assert bm25.search([]) == []


def test_bm25_empty_corpus():
    assert BM25Retriever([]).search(["x"]) == []


def test_rrf_basic_math():
    fused = dict(reciprocal_rank_fusion([[1, 2, 3], [3, 1]], k=60))
    assert fused[1] == pytest.approx(1 / 61 + 1 / 62)
    assert fused[3] == pytest.approx(1 / 63 + 1 / 61)
    assert fused[2] == pytest.approx(1 / 62)


def test_rrf_order_and_deterministic_ties():
    # 1 and 3 appear in both lists; 2 only in one.
    order = [i for i, _ in reciprocal_rank_fusion([[1, 2, 3], [3, 1]])]
    assert order == [1, 3, 2]
    # Exact tie: 5 and 7 are each first in one list -> broken by id.
    assert [i for i, _ in reciprocal_rank_fusion([[7], [5]])] == [5, 7]


def test_rrf_single_list_preserves_order():
    assert [i for i, _ in reciprocal_rank_fusion([[4, 2, 9]])] == [4, 2, 9]


def test_rrf_empty():
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []


class FakeEncoder:
    """Deterministic bag-of-keywords encoder, so tests never download a model."""

    model_name = "fake"
    concepts = (("farmer", "किसान"), ("water", "h2o"), ("scholarship", "छात्रवृत्ति"))

    def encode(self, texts):
        rows = []
        for t in texts:
            v = np.array(
                [float(any(w in t.lower() for w in words)) for words in self.concepts],
                dtype=np.float32,
            )
            n = np.linalg.norm(v)
            rows.append(v / n if n else v)
        return np.stack(rows)


def test_hybrid_fuses_dense_and_bm25(small_chunks):
    enc = FakeEncoder()
    emb = enc.encode([chunk_search_text(c) for c in small_chunks])
    retriever = HybridRetriever.build(small_chunks, dense=DenseRetriever(emb, enc))
    results = retriever.search("monthly user charge water", k=2)
    assert results[0].chunk.source == "water.pdf"
    assert results[0].bm25_rank == 1
    assert results[0].dense_rank == 1


def test_dense_can_rescue_a_query_bm25_misses(small_chunks):
    enc = FakeEncoder()
    emb = enc.encode([chunk_search_text(c) for c in small_chunks])
    retriever = HybridRetriever.build(small_chunks, dense=DenseRetriever(emb, enc))
    # "H2O" shares no token with any chunk, so BM25 returns nothing;
    # the (fake) semantic encoder still links it to the water chunk.
    assert retriever.bm25.search(["h2o"]) == []
    results = retriever.search("H2O", k=1)
    assert results[0].chunk.source == "water.pdf"
    assert results[0].bm25_rank is None
    assert results[0].dense_rank == 1


def test_hybrid_bm25_only_hinglish_query_finds_hindi_and_english(small_chunks):
    retriever = HybridRetriever.build(small_chunks)
    results = retriever.search("PM Kisan ke liye kitna paisa milta hai?", k=2)
    assert {r.chunk.source for r in results} == {"kisan_hi.md", "kisan_en.md"}
    assert all(r.dense_rank is None for r in results)
    assert retriever.last_query is not None
    assert retriever.last_query.language == "hinglish"


def test_bm25_matches_in_a_one_chunk_index():
    # Regression: rank_bm25's classic IDF is <= 0 for terms in half or more of the
    # chunks, so a single-file index answered every query with "No matching chunks".
    from bharat_rag.documents import Chunk

    only = Chunk(
        id="bus#p1#c0", source="bus.txt", page=1, text="Students can apply for a bus pass."
    )
    bm25 = BM25Retriever([only])
    assert [i for i, _ in bm25.search(tokenize("bus pass"))] == [0]
    assert bm25.search(tokenize("quantum chromodynamics")) == []


def test_bm25_term_in_half_of_the_chunks_still_scores():
    # With two chunks, a term in one of them has classic IDF log(1.5 / 1.5) == 0.
    from bharat_rag.documents import Chunk

    chunks = [
        Chunk(id="a#p1#c0", source="a.txt", page=1, text="Apply for a bus pass at school."),
        Chunk(id="b#p1#c0", source="b.txt", page=1, text="The water tax is paid monthly."),
    ]
    hits = BM25Retriever(chunks).search(tokenize("water tax"))
    assert [i for i, _ in hits] == [1]
    assert hits[0][1] > 0
