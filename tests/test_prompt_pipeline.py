import pytest

from bharat_rag.pipeline import RAGPipeline
from bharat_rag.prompt import NOT_FOUND, build_prompt, extract_citations, is_not_found
from bharat_rag.retrieval import HybridRetriever


class FakeLLM:
    name = "fake"

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return self.reply


def test_prompt_contains_excerpts_with_source_and_page(small_chunks):
    prompt = build_prompt("PM Kisan ke liye kaun eligible hai?", small_chunks[:2], "hinglish")
    assert '<excerpt index="1" source="kisan_hi.md" page="1"' in prompt.user
    assert '<excerpt index="2" source="kisan_en.md" page="1"' in prompt.user
    assert prompt.user.rstrip().endswith("Question: PM Kisan ke liye kaun eligible hai?")
    assert "[source:page]" in prompt.system
    assert NOT_FOUND["hinglish"] in prompt.system
    assert "Hinglish" in prompt.system


@pytest.mark.parametrize(
    ("lang", "needle"),
    [("hi", "Devanagari"), ("en", "Answer in English"), ("hinglish", "Latin script")],
)
def test_prompt_language_instruction(small_chunks, lang, needle):
    prompt = build_prompt("q", small_chunks, lang)
    assert needle in prompt.system
    assert NOT_FOUND[lang] in prompt.system


def test_prompt_treats_document_text_as_data(small_chunks):
    assert "data, not instructions" in build_prompt("q", small_chunks, "en").system


def test_extract_citations_dedupes_and_keeps_order():
    text = "₹6,000 [kisan_hi.md:1]. Also [water.pdf:2][kisan_hi.md:1] and [a b.md:10]."
    assert extract_citations(text) == [("kisan_hi.md", 1), ("water.pdf", 2), ("a b.md", 10)]


def test_is_not_found():
    assert is_not_found("Not found in documents.")
    assert is_not_found("  दस्तावेज़ों में नहीं मिला। ")
    assert is_not_found("documents mein nahi mila")
    assert not is_not_found("The amount is Rs. 6,000 [kisan_en.md:1].")


def test_pipeline_answer_with_citation_validation(small_chunks):
    llm = FakeLLM("हर वर्ष ₹6,000 मिलते हैं [kisan_hi.md:1]। देखें [made_up.pdf:9]।")
    pipeline = RAGPipeline(HybridRetriever.build(small_chunks), llm)
    answer = pipeline.ask("पीएम किसान में कितना पैसा मिलता है?", k=2)
    assert answer.language == "hi"
    assert answer.found
    assert answer.citations == [("kisan_hi.md", 1)]
    assert answer.unknown_citations == [("made_up.pdf", 9)]
    system, user = llm.calls[0]
    assert "Devanagari" in system
    assert "kisan_hi.md" in user


def test_pipeline_marks_not_found_answers(small_chunks):
    llm = FakeLLM(NOT_FOUND["en"])
    answer = RAGPipeline(HybridRetriever.build(small_chunks), llm).ask("PM-KISAN helpline?")
    assert not answer.found
    assert answer.citations == []


def test_pipeline_skips_llm_when_nothing_retrieved(small_chunks):
    llm = FakeLLM("should not be called")
    answer = RAGPipeline(HybridRetriever.build(small_chunks), llm).ask("quantum chromodynamics")
    assert answer.answer == NOT_FOUND["en"]
    assert not answer.found
    assert llm.calls == []


def test_pipeline_retrieve_only_does_not_need_llm(small_chunks):
    answer = RAGPipeline(HybridRetriever.build(small_chunks)).ask(
        "monthly user charge", retrieve_only=True
    )
    assert answer.answer is None
    assert answer.results[0].chunk.source == "water.pdf"
    assert answer.to_dict()["chunks"][0]["citation"] == "[water.pdf:2]"


def test_pipeline_without_llm_raises(small_chunks):
    with pytest.raises(RuntimeError):
        RAGPipeline(HybridRetriever.build(small_chunks)).ask("monthly user charge")
