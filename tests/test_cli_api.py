import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from bharat_rag.cli import main
from bharat_rag.evaluate import evaluate, load_cases
from bharat_rag.index import Index, build_index
from bharat_rag.llm import AnthropicProvider, LLMError

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def index_dir(tmp_path: Path, example_docs: Path) -> Path:
    out = tmp_path / "idx"
    assert main(["ingest", str(example_docs), "--index-dir", str(out)]) == 0
    return out


def test_ingest_writes_index(index_dir: Path, capsys):
    data = json.loads((index_dir / "index.json").read_text(encoding="utf-8"))
    assert data["num_sources"] == 7
    assert data["dense_model"] is None
    assert not (index_dir / "embeddings.npz").exists()
    sources = {c["source"] for c in data["chunks"]}
    assert "synthetic_gram_jal_circular_en.pdf" in sources


def test_index_roundtrip(index_dir: Path):
    index = Index.load(index_dir)
    assert index.chunks
    retriever = index.retriever()
    assert retriever.dense is None
    assert retriever.search("user charge for operation and maintenance", k=1)[0].chunk.page == 2


def test_cli_ask_retrieve_only_hinglish(index_dir: Path, capsys):
    code = main(
        [
            "ask",
            "PM Kisan ke liye kaun eligible hai?",
            "--index-dir",
            str(index_dir),
            "--retrieve-only",
            "-k",
            "3",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "[language: hinglish]" in out
    assert "pm_kisan_" in out.split("\n")[2]  # first result line


def test_cli_ask_without_key_falls_back_to_retrieve_only(index_dir: Path, capsys):
    code = main(["ask", "पीएम किसान की किस्त कितनी है?", "--index-dir", str(index_dir), "--json"])
    captured = capsys.readouterr()
    assert code == 0
    assert "ANTHROPIC_API_KEY is not set" in captured.err
    data = json.loads(captured.out)
    assert data["language"] == "hi"
    assert data["answer"] is None
    assert data["chunks"][0]["source"].startswith("pm_kisan_")


def test_cli_missing_index(tmp_path: Path, capsys):
    assert main(["ask", "x", "--index-dir", str(tmp_path / "nope")]) == 2
    assert "bharat-rag ingest" in capsys.readouterr().err


def test_cli_eval(index_dir: Path, capsys):
    assert main(["eval", str(ROOT / "evals" / "qa.jsonl"), "--index-dir", str(index_dir)]) == 0
    out = capsys.readouterr().out
    assert "| all | 30 |" in out


def test_evaluate_metrics(example_docs: Path):
    retriever = build_index(example_docs).retriever()
    report = evaluate(retriever, load_cases(ROOT / "evals" / "qa.jsonl"))
    assert report.n == 30
    assert 0 <= report.hits[1] <= report.hits[3] <= report.hits[5] <= 1
    assert report.hits[1] <= report.mrr <= 1
    assert set(report.by_lang) == {"en", "hi", "hinglish"}


def test_load_cases_rejects_bad_lines(tmp_path: Path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id": "x"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"bad.jsonl:1"):
        load_cases(bad)


# --- Anthropic provider (SDK client mocked) -------------------------------------


class _FakeMessages:
    def __init__(self, response):
        self.response = response
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return self.response


def _fake_client(response):
    messages = _FakeMessages(response)
    return SimpleNamespace(messages=messages, beta=SimpleNamespace(messages=messages)), messages


def _response(text: str, stop_reason: str = "end_turn"):
    return SimpleNamespace(
        stop_reason=stop_reason,
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text=text),
        ],
    )


def test_anthropic_provider_builds_request_and_reads_text():
    client, messages = _fake_client(_response("₹6,000 [pm_kisan_hi.md:1]"))
    provider = AnthropicProvider(client=client)
    assert provider.complete("SYS", "USER") == "₹6,000 [pm_kisan_hi.md:1]"
    kw = messages.kwargs
    assert kw["model"] == "claude-sonnet-5-5"
    assert kw["system"] == "SYS"
    assert kw["messages"] == [{"role": "user", "content": "USER"}]
    assert kw["fallbacks"] == "default"
    assert kw["output_config"] == {"effort": "low"}


def test_anthropic_provider_without_fallbacks_uses_plain_endpoint():
    client, messages = _fake_client(_response("ok"))
    AnthropicProvider(client=client, fallbacks=False).complete("s", "u")
    assert "fallbacks" not in messages.kwargs
    assert "betas" not in messages.kwargs


def test_anthropic_provider_refusal_raises():
    client, _ = _fake_client(_response("", stop_reason="refusal"))
    with pytest.raises(LLMError, match="declined"):
        AnthropicProvider(client=client).complete("s", "u")


# --- FastAPI ----------------------------------------------------------------------


def test_api_ask_retrieve_only_and_503_without_llm(index_dir: Path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from bharat_rag.api import create_app

    client = TestClient(create_app(index_dir, llm_factory=lambda: None))
    assert client.get("/health").json()["llm"] is False
    r = client.post("/ask", json={"question": "Ration card fee?", "retrieve_only": True, "k": 2})
    assert r.status_code == 200
    body = r.json()
    assert body["language"] == "en"
    assert body["chunks"][0]["source"] == "synthetic_ration_card_faq_en.md"
    assert client.post("/ask", json={"question": "Ration card fee?"}).status_code == 503
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_api_ask_with_mocked_llm(index_dir: Path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from bharat_rag.api import create_app

    class Echo:
        name = "echo"

        def complete(self, system: str, user: str) -> str:
            return "No fee [synthetic_ration_card_faq_en.md:1]."

    client = TestClient(create_app(index_dir, llm_factory=Echo))
    body = client.post("/ask", json={"question": "Is there a fee for a ration card?"}).json()
    assert body["answer"].startswith("No fee")
    assert body["citations"] == ["[synthetic_ration_card_faq_en.md:1]"]
    assert body["found"] is True
