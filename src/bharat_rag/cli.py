"""Command-line interface: ``bharat-rag ingest | ask | eval | serve``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import textwrap
from collections.abc import Callable, Sequence
from pathlib import Path

from bharat_rag import __version__
from bharat_rag.documents import iter_files
from bharat_rag.index import (
    DEFAULT_INDEX_DIR,
    INDEX_FILE,
    Index,
    IndexNotFoundError,
    build_index,
)
from bharat_rag.llm import DEFAULT_MODEL, AnthropicProvider, LLMError, has_anthropic_credentials
from bharat_rag.pipeline import Answer, RAGPipeline
from bharat_rag.retrieval import DEFAULT_DENSE_MODEL


def _utf8_stdio() -> None:
    # Windows consoles default to a legacy code page that cannot print Devanagari.
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


def _int_at_least(minimum: int) -> Callable[[str], int]:
    def parse(value: str) -> int:
        try:
            number = int(value)
        except ValueError:
            raise argparse.ArgumentTypeError(f"invalid integer: {value!r}") from None
        if number < minimum:
            raise argparse.ArgumentTypeError(f"must be >= {minimum}, got {number}")
        return number

    return parse


_positive_int = _int_at_least(1)
_non_negative_int = _int_at_least(0)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bharat-rag",
        description="Bilingual (Hindi/English/Hinglish) RAG over Indian public documents.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_index_dir(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--index-dir",
            type=Path,
            default=DEFAULT_INDEX_DIR,
            help=f"index location (default: {DEFAULT_INDEX_DIR})",
        )

    p_ingest = sub.add_parser(
        "ingest",
        help="load, chunk and index a folder of documents (replaces any existing index)",
    )
    p_ingest.add_argument("docs", type=Path, help="folder (or single file) of PDF/TXT/MD")
    add_index_dir(p_ingest)
    p_ingest.add_argument(
        "--chunk-chars", type=_positive_int, default=700, help="max characters per chunk"
    )
    p_ingest.add_argument(
        "--overlap", type=_non_negative_int, default=1, help="sentences of overlap"
    )
    p_ingest.add_argument(
        "--dense", action="store_true", help="also compute embeddings (needs bharat-rag[dense])"
    )
    p_ingest.add_argument("--dense-model", default=DEFAULT_DENSE_MODEL)

    p_ask = sub.add_parser("ask", help="ask a question")
    p_ask.add_argument("question")
    add_index_dir(p_ask)
    p_ask.add_argument("-k", "--top-k", type=_positive_int, default=5)
    p_ask.add_argument(
        "--retrieve-only", action="store_true", help="print top chunks, do not call an LLM"
    )
    p_ask.add_argument("--model", default=DEFAULT_MODEL)
    p_ask.add_argument("--no-dense", action="store_true", help="ignore stored embeddings")
    p_ask.add_argument("--json", action="store_true", help="machine-readable output")

    p_eval = sub.add_parser("eval", help="measure retrieval hit@k on a JSONL eval set")
    p_eval.add_argument("qa_file", type=Path)
    add_index_dir(p_eval)
    p_eval.add_argument("--no-dense", action="store_true")
    p_eval.add_argument("--json", action="store_true")

    p_serve = sub.add_parser("serve", help="run the FastAPI server (needs bharat-rag[api])")
    add_index_dir(p_serve)
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    return parser


def _print_chunks(answer: Answer) -> None:
    if not answer.results:
        print("No matching chunks.")
        return
    for i, r in enumerate(answer.results, start=1):
        ranks = f"bm25={r.bm25_rank or '-'}"
        if r.dense_rank is not None or r.bm25_rank is None:
            ranks += f" dense={r.dense_rank or '-'}"
        print(f"{i}. {r.chunk.citation}  rrf={r.score:.4f}  ({ranks})")
        body = textwrap.shorten(r.chunk.text, width=300, placeholder=" …")
        print(textwrap.indent(textwrap.fill(body, width=96), "   "))
        print()


def _cmd_ingest(args: argparse.Namespace) -> int:
    if not args.docs.exists():
        print(f"error: {args.docs} does not exist", file=sys.stderr)
        return 2
    try:
        index = build_index(
            args.docs,
            max_chars=args.chunk_chars,
            overlap_sentences=args.overlap,
            dense=args.dense,
            dense_model=args.dense_model,
        )
    except RuntimeError as exc:  # e.g. --dense without the optional extra
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if not index.chunks:
        print(f"error: no text extracted from {args.docs}", file=sys.stderr)
        return 1
    replaced = (args.index_dir / INDEX_FILE).exists()
    index.save(args.index_dir)
    m = index.meta
    dense = f", dense={m['dense_model']}" if m["dense_model"] else ""
    print(
        f"Indexed {m['num_sources']} files, {m['num_pages']} pages, "
        f"{m['num_chunks']} chunks -> {args.index_dir}{dense}"
    )
    skipped = sum(1 for _ in iter_files(args.docs)) - m["num_sources"]
    if skipped:
        print(f"note: skipped {skipped} file(s): empty, unreadable or no text (see warnings).")
    if replaced:
        print(
            "note: replaced the previous index in this directory. `ingest` always rebuilds "
            "from scratch; to index more documents, put them all in one folder or use "
            "--index-dir."
        )
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    if not args.question.strip():
        print("error: the question is empty", file=sys.stderr)
        return 2
    index = Index.load(args.index_dir)
    retrieve_only = args.retrieve_only
    if not retrieve_only and not has_anthropic_credentials():
        print(
            "note: ANTHROPIC_API_KEY is not set; showing retrieved chunks only (--retrieve-only).",
            file=sys.stderr,
        )
        retrieve_only = True
    llm = None if retrieve_only else AnthropicProvider(model=args.model)
    pipeline = RAGPipeline(index.retriever(use_dense=not args.no_dense), llm)
    try:
        answer = pipeline.ask(args.question, k=args.top_k, retrieve_only=retrieve_only)
    except LLMError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(answer.to_dict(), ensure_ascii=False, indent=2))
        return 0
    print(f"[language: {answer.language}]\n")
    if answer.answer is not None:
        print(answer.answer)
        if answer.unknown_citations:
            bad = ", ".join(f"[{s}:{p}]" for s, p in answer.unknown_citations)
            print(f"\nwarning: answer cites sources that were not retrieved: {bad}")
        print("\nSources:")
        for r in answer.results:
            mark = "*" if (r.chunk.source, r.chunk.page) in answer.citations else " "
            print(f" {mark} {r.chunk.citation} {r.chunk.title}")
    else:
        _print_chunks(answer)
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    from bharat_rag.evaluate import evaluate, load_cases

    if not args.qa_file.is_file():
        print(f"error: eval file {args.qa_file} does not exist", file=sys.stderr)
        return 2
    try:
        cases = load_cases(args.qa_file)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    index = Index.load(args.index_dir)
    retriever = index.retriever(use_dense=not args.no_dense)
    report = evaluate(retriever, cases)
    if args.json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        return 0
    mode = "BM25 + dense (RRF)" if retriever.dense is not None else "BM25 only"
    print(f"Retrieval eval: {args.qa_file} ({report.n} questions, {mode})\n")
    print(report.to_markdown())
    if report.misses:
        print("\nNot ranked first:")
        for m in report.misses:
            print(f"  {m['id']} rank={m['rank']} {m['question']}  top={m['top']}")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn
    except ImportError:
        print(
            'error: the API extra is not installed: run pip install -e ".[api]" '
            "in the bharat-rag checkout",
            file=sys.stderr,
        )
        return 1
    from bharat_rag.api import create_app

    uvicorn.run(create_app(args.index_dir), host=args.host, port=args.port)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    _utf8_stdio()
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    handlers = {"ingest": _cmd_ingest, "ask": _cmd_ask, "eval": _cmd_eval, "serve": _cmd_serve}
    try:
        return handlers[args.command](args)
    except IndexNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
