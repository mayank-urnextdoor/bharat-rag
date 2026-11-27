from __future__ import annotations

from pathlib import Path

import pytest

from bharat_rag.documents import Chunk

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_DOCS = ROOT / "examples" / "docs"


@pytest.fixture(autouse=True)
def _no_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests never talk to a real LLM."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)


@pytest.fixture
def example_docs() -> Path:
    return EXAMPLE_DOCS


@pytest.fixture
def small_chunks() -> list[Chunk]:
    return [
        Chunk(
            id="kisan_hi#p1#c0",
            source="kisan_hi.md",
            page=1,
            text="पीएम-किसान योजना में किसानों को हर वर्ष ₹6,000 तीन किस्तों में मिलते हैं।",
            title="पीएम-किसान",
            lang="hi",
        ),
        Chunk(
            id="kisan_en#p1#c0",
            source="kisan_en.md",
            page=1,
            text="Under PM-KISAN, eligible farmer families receive Rs. 6,000 per year.",
            title="PM-KISAN",
            lang="en",
        ),
        Chunk(
            id="water#p2#c0",
            source="water.pdf",
            page=2,
            text="Each household pays a monthly user charge of Rs. 50 for maintenance.",
            title="Water scheme",
            lang="en",
        ),
        Chunk(
            id="scholarship#p1#c0",
            source="scholarship_hi.txt",
            page=1,
            text="छात्रवृत्ति के लिए आवेदन की अंतिम तिथि 31 दिसंबर 2026 है।",
            title="छात्रवृत्ति परिपत्र",
            lang="hi",
        ),
    ]
